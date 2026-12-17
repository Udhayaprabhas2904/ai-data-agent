import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import agent.runner as runner
from main import app
from memory.store import session_store
from services.dataset_service import read_dataframe
from services.ml_advisor import advise
from tests.fake_llm import ScriptedChatModel, call
from utils.errors import AppError

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
client = TestClient(app)


@pytest.fixture
def sales():
    return read_dataframe((ROOT / "data/sample_sales.csv").read_bytes(), "s.csv")


@pytest.fixture
def customers():
    return read_dataframe((ROOT / "data/sample_customers.csv").read_bytes(), "c.csv")


def test_classification_with_benchmark(customers):
    r = advise(customers, "churn")
    assert r["task"] == "classification"
    assert {d["column"] for d in r["dropped_columns"]} == {"customer_id"}      # ID removed
    b = r["benchmark"]
    assert b["results_ranked"][0]["f1_macro"] >= b["baseline_dummy_model"]["f1_macro"]
    assert "roc_auc" in b["results_ranked"][0]                                    # binary target
    assert r["recommendations"][0]["cv_scores"] is not None


def test_regression_beats_baseline(sales):
    r = advise(sales, "revenue")
    assert r["task"] == "regression"
    dropped = {d["column"] for d in r["dropped_columns"]}
    assert {"order_id", "order_date"} <= dropped
    assert r["benchmark"]["results_ranked"][0]["r2"] > 0.5


def test_no_target_suggests_candidates(customers):
    r = advise(customers)
    assert r["needs_target"] and r["task"] == "clustering"
    assert r["target_candidates"][0]["column"] == "churn"
    assert 2 <= r["benchmark"]["best_k"] <= 6


def test_forecasting_and_rule_based_only(sales):
    f = advise(sales, "revenue", task="forecasting")
    assert f["task"] == "forecasting" and "benchmark" not in f
    nb = advise(sales, "revenue", run_benchmark=False)
    assert "benchmark" not in nb and nb["recommendations"]


def test_errors(sales):
    with pytest.raises(AppError):
        advise(sales, "revnue")                       # typo -> helpful error
    with pytest.raises(AppError):
        advise(sales, "region", task="regression")    # text target for regression


def test_api_endpoint_and_agent_tool(customers, monkeypatch):
    up = client.post("/dataset/upload", files={"file": ("c.csv", (ROOT / "data/sample_customers.csv").read_bytes(), "text/csv")})
    sid = up.json()["session_id"]
    r = client.post("/dataset/recommend-algorithm", json={"session_id": sid, "target_column": "churn"})
    assert r.status_code == 200 and r.json()["task"] == "classification"
    monkeypatch.setattr(runner, "get_llm", lambda: ScriptedChatModel(script=[
        call("algorithm_recommendation_tool", target_column="churn", run_benchmark=False),
        AIMessage(content="Try logistic regression first.")]))
    a = client.post("/agent/analyze", json={"session_id": sid, "question": "Which algorithm predicts churn?"}).json()
    assert a["tool_calls"][0]["tool"] == "algorithm_recommendation_tool" and a["tool_calls"][0]["status"] == "success"


# ---------------------------------------------------------------- automatic (no user input) mode
def _upload(name):
    r = client.post("/dataset/upload", files={"file": (name, (ROOT / "data" / name).read_bytes(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def test_upload_automatically_suggests_algorithm_for_classification():
    sug = _upload("sample_customers.csv")["algorithm_suggestion"]
    assert sug["detected_target"] == "churn" and sug["target_confidence"] == "high"
    assert sug["primary"]["task"] == "classification" and sug["primary"]["benchmark"]
    assert sug["unsupervised_option"]["best_k"]
    assert "Auto-detected 'churn'" in sug["message"]


def test_upload_automatically_suggests_regression_target():
    sug = _upload("sample_sales.csv")["algorithm_suggestion"]
    assert sug["detected_target"] == "revenue" and sug["primary"]["task"] == "regression"


def test_suggestion_persists_and_endpoint_without_target_is_automatic():
    body = _upload("sample_customers.csv")
    sid = body["session_id"]
    assert client.get(f"/dataset/suggestion/{sid}").json()["algorithm_suggestion"]["detected_target"] == "churn"
    session_store._sessions.clear()                     # simulate server restart
    assert client.get(f"/dataset/suggestion/{sid}").json()["algorithm_suggestion"]["detected_target"] == "churn"
    r = client.post("/dataset/recommend-algorithm", json={"session_id": sid, "run_benchmark": False})
    assert r.json()["detected_target"] == "churn"


def test_no_target_like_column_falls_back_to_unsupervised():
    csv = b"id,a,b\n" + b"\n".join(f"{i},{i*2.5 % 7},{(i*3.1) % 11}".encode() for i in range(60))
    sug = client.post("/dataset/upload", files={"file": ("x.csv", csv, "text/csv")}).json()["algorithm_suggestion"]
    assert sug["unsupervised_option"]["algorithms"]


def test_upload_never_fails_if_advisor_crashes(monkeypatch):
    import services.dataset_service as ds
    monkeypatch.setattr(ds, "auto_advise", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    body = _upload("sample_customers.csv")
    assert body["algorithm_suggestion"] is None and body["profile"]["rows"] == 500


def test_agent_sees_upload_suggestion_in_prompt():
    sid = _upload("sample_customers.csv")["session_id"]
    from agent.prompts import build_system_prompt
    prompt = build_system_prompt(session_store.get(sid))
    assert "AUTOMATIC ML SUGGESTION" in prompt and "churn" in prompt
