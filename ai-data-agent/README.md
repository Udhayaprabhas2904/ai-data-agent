# AI Data Analysis Agent

A **single-agent** (LangGraph + Groq) system that analyzes an uploaded CSV/Excel file. You ask in plain
English; the agent **decides which tool to call, runs it, reads the result, and explains it** - looping until
it has what it needs. It never executes LLM-written code.

## 1. What makes this an *agent* (and not a script)?

A script always runs the same steps. An agent **chooses** its steps:

```
question ─► LLM reasons ─► "I need statistical_analysis_tool(revenue, group_by=region)"
               ▲                                   │
               │                                   ▼
        reads the result  ◄──────────  tool runs on the real DataFrame
               │
               └─► needs another tool? loop again.  Done? ─► writes the final answer
```
This loop is a LangGraph graph (`agent/graph.py`): `agent` node (LLM) ⇄ `tools` node, repeated until the LLM
stops requesting tools.

## 2. Architecture

```
Client ─► FastAPI (main.py, api/*) ─► Session store (memory/) ─► Agent runner (agent/runner.py)
        ─► LangGraph loop (agent/graph.py) ─► Groq LLM (agent/llm.py)
        ─► Tool registry (tools/registry.py) ─► 11 tools ─► pandas DataFrame
        ─► observation (JSON, status success/error) back to the LLM ─► final insight
```

## 3. Folder structure & responsibilities

| Path | Responsibility |
|---|---|
| `main.py` | Creates the FastAPI app, registers routers, converts `AppError` to JSON errors |
| `api/routes_health.py` | `GET /health` |
| `api/routes_dataset.py` | `POST /dataset/upload`, `GET /dataset/profile/{id}`, `POST /dataset/clean` |
| `api/routes_agent.py` | `POST /agent/analyze`, `GET /agent/history/{id}`, `GET /charts/{id}/{file}` |
| `config/settings.py` | All settings from `.env` (API key, model, limits, storage paths) |
| `schemas/dataset.py`, `schemas/agent.py` | Pydantic request/response models |
| `memory/session.py` | `Session`: original df, working df, chat history, analysis log, pending cleaning |
| `memory/store.py` | Keeps sessions in memory **and** on disk (survive restarts) |
| `memory/conversation.py` | Builds the message list sent to the LLM (system prompt + recent history + question) |
| `services/profiler.py` | Column types, missing/duplicate counts, date detection |
| `services/dataset_service.py` | Validates + reads CSV/XLSX, creates sessions |
| `services/cleaning_service.py` | Cleaning logic with the preview → confirm safety flow |
| `agent/prompts.py` | System prompt (the agent's rules) + dataset overview + session memory |
| `agent/llm.py` | Builds the `ChatGroq` model |
| `agent/graph.py` | The LangGraph agent ⇄ tools loop |
| `agent/runner.py` | Runs one question, handles limits/errors, returns plan + tool trace + charts |
| `tools/base.py` | `ToolContext` handed to every tool |
| `tools/registry.py` | Wraps tool functions as LangChain tools + error handling + tracing |
| `tools/dataset_info.py` … `tools/python_analysis.py` | One file per tool (table below) |
| `utils/errors.py`, `validators.py`, `serialization.py` | Exceptions, input checks (columns, paths, session ids), JSON conversion |
| `scripts/generate_samples.py` | Regenerates the sample CSV/Excel |
| `data/sample_sales.csv`, `.xlsx` | 310 rows; 58 missing cells and 10 duplicate rows on purpose; rising revenue trend |
| `services/ml_advisor.py` | **ML algorithm advisor**: task detection, data profiling, recommendations, cross-validated benchmark |
| `data/sample_customers.csv` | 500-row churn dataset (target `churn`) for classification demos |
| `tests/` | 37 tests (tools, API, ML advisor, and the agent loop using a scripted fake LLM) |

### Tools

| Tool | What it does |
|---|---|
| `plan_tool` | Records an execution plan before complex multi-step work |
| `dataset_info_tool` | Shape, columns, types, numeric/categorical/datetime split, sample rows |
| `missing_value_tool` | Missing count/% per column |
| `duplicate_detection_tool` | Duplicate rows (whole row or subset) |
| `data_cleaning_tool` | drop_duplicates, fill_missing, drop_missing_rows, drop_columns, reset_to_original (preview → confirm) |
| `statistical_analysis_tool` | mean/median/mode/std/var/min/max/sum/count, optionally grouped |
| `correlation_analysis_tool` | Correlation matrix + strongest pairs (pearson/spearman/kendall) |
| `data_visualization_tool` | histogram, bar, pie, scatter, box, heatmap (+ the numbers behind the chart) |
| `dataset_filter_tool` | Structured row filters (`region == North AND revenue > 500`) |
| `python_analysis_tool` | Vetted pandas operations: value_counts, group_aggregate, compare_groups, top_n, pivot, time_trend |
| `algorithm_recommendation_tool` | Suggests suitable ML algorithms and why; optional cross-validated benchmark vs a baseline |

## 4. Safety design

* **No arbitrary code execution.** `python_analysis_tool` is a fixed menu of pandas operations; the LLM only fills in parameters.
* **Parameters are validated** (Pydantic + column checks with "did you mean…?" hints). Errors are returned to the LLM so it can self-correct; they never crash the server.
* **Original data is immutable.** Cleaning changes only `working_df`; `reset_to_original` undoes everything.
* **Destructive changes need confirmation, enforced in code** (not just in the prompt): the agent can only apply a change if (1) a matching preview exists and (2) the user's confirmation arrives in a *later* message. A test proves the model cannot preview and apply in the same turn.
* **File access is confined** to `storage/`: session ids must be 32 hex chars, chart names match a strict pattern, and paths are resolved and checked.
* **No invented results:** the prompt forbids numbers not returned by a tool, and the tool outputs include the real values the agent must quote.

## 5. Setup & run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then put your GROQ_API_KEY in .env
uvicorn main:app --reload
```
Interactive docs: <http://127.0.0.1:8000/docs>

Run the tests (no API key needed - they use a scripted fake LLM): `python -m pytest -q`

## 6. API walkthrough (curl)

```bash
# 1. health
curl localhost:8000/health
# {"status":"ok","llm_configured":true,"model":"llama-3.3-70b-versatile"}

# 2. upload  (returns session_id + profile)
curl -F "file=@data/sample_sales.csv" localhost:8000/dataset/upload
# {"session_id":"6a7d...","message":"Dataset uploaded successfully.","profile":{"rows":310,"columns":10,
#   "numeric_columns":[...],"categorical_columns":["region","category"],"datetime_columns":["order_date"],
#   "total_missing_cells":58,"duplicate_rows":10,"sample":[...]}}

SID=<paste session_id>

# 3. profile
curl localhost:8000/dataset/profile/$SID

# 4. ask the agent
curl -X POST localhost:8000/agent/analyze -H 'content-type: application/json' \
  -d "{\"session_id\":\"$SID\",\"question\":\"What is the average revenue per region?\"}"
# {"session_id":"...","question":"...","answer":"<plain-language answer built from tool results>",
#  "plan":[], "tool_calls":[{"tool":"statistical_analysis_tool","arguments":{...},"status":"success","summary":"..."}],
#  "charts":[]}

# 5. history
curl localhost:8000/agent/history/$SID

# 6. direct cleaning (preview, then apply)
curl -X POST localhost:8000/dataset/clean -H 'content-type: application/json' \
  -d "{\"session_id\":\"$SID\",\"operation\":\"drop_duplicates\"}"
# {"status":"preview","requires_confirmation":true,"rows_before":310,"rows_after":300,
#  "details":{"duplicates_removed":10},...}
curl -X POST localhost:8000/dataset/clean -H 'content-type: application/json' \
  -d "{\"session_id\":\"$SID\",\"operation\":\"drop_duplicates\",\"confirm\":true}"
# {"status":"applied",...,"rows_after":300}
```
The agent's wording differs on every run (it's an LLM), but the numbers always come from tool results.
Charts are returned as URLs such as `/charts/<session_id>/bar_1a2b3c4d.png` - open them in a browser.

## 7. Manual test script (the 9 required scenarios)

Send these to `POST /agent/analyze` **in order, with the same session_id**:

1. Upload `data/sample_sales.csv` (or `.xlsx`).
2. `Give me an overview of this dataset.` → expect `dataset_info_tool`.
3. `Which columns have missing values?` → expect `missing_value_tool` (discount 12, customer_age 18, rating 25).
4. `Remove the duplicate records.` → agent previews (10 rows) and **asks for confirmation**; then send `Yes, go ahead.` → rows 310 → 300.
5. `What is the average revenue and median rating?` → `statistical_analysis_tool`.
6. `Compare average revenue across regions and categories.` → `statistical_analysis_tool` / `python_analysis_tool`.
7. `Show a bar chart of total revenue by category and a correlation heatmap.` → `data_visualization_tool` ×2, `charts` has 2 URLs.
8. `Is monthly revenue trending up or down?` → `python_analysis_tool(time_trend)` → "increasing".
9. `Which of those regions was highest, and show only its orders above 500.` → follow-up using memory + `dataset_filter_tool`.

Also try errors: ask about a column that doesn't exist ("average of profit"), upload a `.txt`, or use a fake session id.

## 8. ML algorithm recommendation

### Automatic: you upload, the agent suggests (no algorithm or target column needed)
`POST /dataset/upload` now also returns `algorithm_suggestion`:
```json
{"detected_target": "churn", "target_confidence": "high",
 "message": "Auto-detected 'churn' as the most likely column to predict. Task: classification. Logistic Regression scored best (f1_macro=0.7349) vs a do-nothing baseline of 0.435.",
 "primary": {"task": "classification", "recommendations": [...], "benchmark": {...}, "warnings": []},
 "other_possible_targets": [{"column": "age", ...}],
 "unsupervised_option": {"algorithms": ["K-Means", "DBSCAN"], "best_k": 2}}
```
* The target column is **guessed** from column names/types (heuristic). `target_confidence` is `high` when the name is a clear outcome word (churn, revenue, label...), otherwise `low` (a guess) - the user can name a different column any time.
* Files up to 3,000 rows also get the cross-validated benchmark at upload (about 1-2 s); bigger files get the quick rule-based suggestion and can request the benchmark later.
* If the advisor ever fails, the upload still succeeds (`algorithm_suggestion` is `null`).
* The suggestion is saved in the session (`GET /dataset/suggestion/{session_id}`), and it is placed in the agent's prompt, so on the user's **first question** the agent adds a short note about which algorithm suits the data.

### On demand

Ask the agent *"Which algorithm should I use to predict churn?"* or call the endpoint directly:

```bash
curl -X POST localhost:8000/dataset/recommend-algorithm -H 'content-type: application/json' \
  -d '{"session_id":"<SID>","target_column":"churn"}'
```
Request fields: `target_column` (omit it to get target candidates + clustering advice), `task`
(`auto`/`classification`/`regression`/`clustering`/`forecasting`), `run_benchmark` (default `true`).

How it decides:
1. **Task detection** - text or few-valued target → classification; continuous numeric → regression; no target → clustering and a list of likely target columns; date column + `task=forecasting` → time-series advice.
2. **Data profiling** - drops ID, constant, date and very-high-cardinality columns (and says so); flags class imbalance, skewed targets, small datasets, heavy missing data and possible leakage.
3. **Recommendations** - ranked algorithms, each with *why it fits*, strengths and watch-outs.
4. **Benchmark** - fixed scikit-learn models, default settings, cross-validation on up to 5,000 rows, compared with a do-nothing baseline. Real example on `sample_customers.csv`:
   `Logistic Regression f1_macro 0.735 (accuracy 0.834, ROC-AUC 0.853)`, Random Forest 0.674, HistGB 0.669, baseline 0.435.
   If the best model is barely above baseline, the advisor says the columns may not predict the target.

Limits: it recommends and screens only (no tuning, no saved models); forecasting is advice-only because random
cross-validation would leak future data.

## 9. Known limitations / next steps

* **PostgreSQL is not implemented.** Sessions are persisted as files under `storage/sessions/`. `memory/store.py` is the only place to change to move to PostgreSQL.
* `.xls` (old Excel) is not supported - save as `.xlsx` or `.csv`.
* The agent runs synchronously per question (one at a time per session); there is no streaming.
* The live Groq integration needs your key; the automated tests use a scripted fake LLM, so LLM *quality* (tool choice, wording) should be checked with the manual script above. If your Groq model is retired, change `GROQ_MODEL`.
* The whole dataset lives in memory, so very large files (hundreds of MB) are not a target.
