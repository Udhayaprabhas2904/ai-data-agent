import pytest
from fastapi.testclient import TestClient

import agent.runner as runner
from main import app
from tests.fake_llm import ScriptedChatModel, call
from langchain_core.messages import AIMessage

client = TestClient(app)


@pytest.fixture
def sid(sample_csv_bytes):
    r = client.post("/dataset/upload", files={"file": ("sample_sales.csv", sample_csv_bytes, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def use_fake(monkeypatch, script):
    monkeypatch.setattr(runner, "get_llm", lambda: ScriptedChatModel(script=script))


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_upload_profile_and_excel():
    xlsx = open("data/sample_sales.xlsx", "rb").read()
    r = client.post("/dataset/upload", files={"file": ("s.xlsx", xlsx, "application/vnd.ms-excel")})
    assert r.status_code == 200 and r.json()["profile"]["rows"] == 310
    p = client.get(f"/dataset/profile/{r.json()['session_id']}").json()
    assert p["duplicate_rows"] == 10


def test_invalid_uploads():
    assert client.post("/dataset/upload", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/dataset/upload", files={"file": ("x.csv", b"", "text/csv")}).status_code == 422
    assert client.get("/dataset/profile/not-a-session").status_code == 422
    assert client.get("/dataset/profile/" + "a" * 32).status_code == 404


def test_clean_endpoint_preview_then_apply(sid):
    base = {"session_id": sid, "operation": "drop_duplicates"}
    assert client.post("/dataset/clean", json=base).json()["status"] == "preview"
    assert client.get(f"/dataset/profile/{sid}").json()["rows"] == 310
    done = client.post("/dataset/clean", json={**base, "confirm": True}).json()
    assert done["status"] == "applied" and done["rows_after"] == 300


def test_agent_tool_loop_and_memory(sid, monkeypatch):
    use_fake(monkeypatch, [call("plan_tool", goal="avg revenue", steps=["stats"]),
                           call("statistical_analysis_tool", columns=["revenue"], metrics=["mean"]),
                           AIMessage(content="Average revenue is about X.")])
    r = client.post("/agent/analyze", json={"session_id": sid, "question": "What is the average revenue?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"].startswith("Average revenue") and body["plan"] == ["stats"]
    assert [t["tool"] for t in body["tool_calls"]] == ["plan_tool", "statistical_analysis_tool"]
    assert all(t["status"] == "success" for t in body["tool_calls"])
    h = client.get(f"/agent/history/{sid}").json()
    assert [m["role"] for m in h["messages"]] == ["user", "assistant"]


def test_agent_recovers_from_bad_column(sid, monkeypatch):
    use_fake(monkeypatch, [call("statistical_analysis_tool", columns=["revenu"]),
                           call("statistical_analysis_tool", columns=["revenue"]), AIMessage(content="done")])
    body = client.post("/agent/analyze", json={"session_id": sid, "question": "avg"}).json()
    assert [t["status"] for t in body["tool_calls"]] == ["error", "success"]


def test_agent_chart_and_download(sid, monkeypatch):
    use_fake(monkeypatch, [call("data_visualization_tool", chart_type="bar", x="region", y="revenue"),
                           AIMessage(content="chart ready")])
    body = client.post("/agent/analyze", json={"session_id": sid, "question": "bar chart"}).json()
    img = client.get(body["charts"][0])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"/charts/{sid}/..%2F..%2Fx.png").status_code in (404, 422)


def test_agent_cleaning_needs_user_confirmation(sid, monkeypatch):
    # Turn 1: the model tries to preview AND confirm in the same turn -> second call must be blocked.
    use_fake(monkeypatch, [call("data_cleaning_tool", operation="drop_duplicates"),
                           call("data_cleaning_tool", operation="drop_duplicates", confirm=True),
                           AIMessage(content="Please confirm removal of 10 duplicates.")])
    b1 = client.post("/agent/analyze", json={"session_id": sid, "question": "remove duplicates"}).json()
    assert [t["status"] for t in b1["tool_calls"]] == ["success", "error"]
    assert client.get(f"/dataset/profile/{sid}").json()["rows"] == 310
    # Turn 2: user says yes -> now it is allowed.
    use_fake(monkeypatch, [call("data_cleaning_tool", operation="drop_duplicates", confirm=True),
                           AIMessage(content="Removed.")])
    b2 = client.post("/agent/analyze", json={"session_id": sid, "question": "yes, go ahead"}).json()
    assert b2["tool_calls"][0]["status"] == "success"
    assert client.get(f"/dataset/profile/{sid}").json()["rows"] == 300


def test_missing_api_key_gives_503(sid, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from config.settings import get_settings
    get_settings.cache_clear()
    monkeypatch.setattr(get_settings(), "groq_api_key", "")
    r = client.post("/agent/analyze", json={"session_id": sid, "question": "hi"})
    assert r.status_code == 503
