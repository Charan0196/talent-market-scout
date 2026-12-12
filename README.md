# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Pydantic**, and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown) for Customer Success Managers (CSMs).
Live Demo : https://talent-market-scout-six.vercel.app/
---

## Features

- **Explicit LangGraph `StateGraph`** with typed `ScoutState` schema, checkpointer (`MemorySaver`), and conditional routing edges:
  - **Clarify or Skip (`route_after_intake`)**: Ambiguous requests (e.g., `"Engineer, Texas"`) pause via `interrupt()` with 1–3 targeted clarifying questions and resume via `Command(resume=...)` on the same `thread_id`. Clear requests (e.g., `"Data Analyst, Bangalore"`) go straight through.
  - **Optional Plan Approval (`route_after_plan`)**: Second HITL `interrupt()` gate allowing the user to review or edit the drafted `SearchPlan` before querying the jobs API.
  - **Tool-Calling Fetch Loop (`fetch_agent` ↔ `jobs_tool_node`)**: Live Adzuna Jobs API exposed as a LangChain `@tool(response_format="content_and_artifact")` bound to the chat model via `bind_tools()`.
  - **Bounded Broadening Retries (`route_after_dedupe` → `broaden_search`)**: When fewer than `SCOUT_MIN_POSTINGS` unique postings are found, automatically broadens date window, title variants, and geography up to **2 retries**, then continues with available postings and documents the limitation.
  - **Parallel Map-Reduce Batch Analysis (`Send` API)**: Splits large posting sets (including `> 200` postings) into bounded batches via LangGraph `Send("analyse_batch", ...)`, aggregates via `operator.add`, and merges deterministic compensation/recency/skill metrics with LLM synthesis.
- **Resilience & Edge-Case Handling**:
  - Automatic retry + fallback model (`gemini-3.5-flash-lite` → `gemini-3.5-flash`) plus deterministic fallbacks if both LLMs return malformed output or encounter outages.
  - Adzuna HTTP retry/backoff on `429` rate limits, `5xx` errors, and network timeouts.
  - Separates **employer-disclosed pay** (`salary_is_predicted=False`) from **Adzuna ML predicted estimates**, annualizes hourly/monthly/LPA figures, converts across currencies into one output currency, and guards against `NaN`/`Infinity` and zero-division.
  - Counts each canonicalized skill **at most once per posting** (e.g., `"Postgres"` + `"PostgreSQL"` → `"PostgreSQL"`) and attaches posting-level traceability (`source_postings` with IDs, employers, dates, pay status, and Adzuna URLs).
  - Handles vague answers to clarifying questions without infinite loops by recording explicit assumptions.
- **Long-Term Memory (`LangGraph Store`)**:
  - Uses `InMemoryStore` keyed by `user_id` to remember preferred reporting currency across separate runs/threads.
- **Minimal FastAPI Web UI & CLI**:
  - Single-page web UI handling `interrupt()` pauses (clarification questions and plan edits), preset scenarios, Store preference indicators, and JSON/Markdown downloads.

---

## Architecture & State Schema

```mermaid
graph TD
    START --> intake_request
    intake_request -->|ambiguous| clarify_request["clarify_request (interrupt)"]
    intake_request -->|clear| plan_search
    clarify_request --> plan_search
    plan_search -->|require_plan_approval=true| approve_plan["approve_plan (interrupt)"]
    plan_search -->|default| fetch_agent
    approve_plan --> fetch_agent
    fetch_agent -->|tool_calls| jobs_tool_node["jobs_tool_node (@tool search_adzuna_jobs)"]
    jobs_tool_node --> fetch_agent
    fetch_agent -->|done| dedupe_postings
    dedupe_postings -->|"too few & retries < 2"| broaden_search
    broaden_search --> fetch_agent
    dedupe_postings -->|"enough or retries == 2"| prepare_analysis
    prepare_analysis -->|"Send() batches"| analyse_batch
    prepare_analysis -->|0 postings| merge_analyses
    analyse_batch --> merge_analyses
    merge_analyses --> write_brief --> END
```

### `ScoutState` Fields (`src/talent_scout/schemas.py`)

| Field | Type | Purpose |
| --- | --- | --- |
| `role`, `location`, `seniority`, `work_mode`, `currency` | `str` / optional literals | Core hiring request parameters |
| `country_code` | `str` | 2-letter Adzuna market code (`us`, `in`, `gb`, etc.) |
| `user_id` | `str` | Namespace key for LangGraph `Store` long-term memory |
| `require_plan_approval`, `plan_approved` | `bool` | Controls optional Step 3b `approve_plan` interrupt gate |
| `is_clear`, `clarifying_questions`, `clarification_reason`, `clarification_qa`, `clarification_done` | `bool`, `list[str]`, `list[ClarificationQA]` | Step 2 ambiguity detection, HITL Q&A audit trail, and single-pass loop guard |
| `search_plan`, `retry_count`, `broadening_history` | `SearchPlan`, `int`, `list[str]` | Drafted Adzuna search parameters and bounded (≤2) retry log |
| `fetch_messages`, `tool_turn_count` | `Annotated[list[AnyMessage], add_messages]`, `int` | Scoped message thread for model tool-calling (`Overwrite([])` on retry) |
| `raw_posting_count`, `postings`, `total_api_count`, `fetch_warnings` | `int`, `list[JobPosting]`, `list[str]` | Deduplicated postings, API totals, and resilient error warnings |
| `batch_analyses` | `Annotated[list[BatchAnalysis], operator.add]` | Parallel map-reduce outputs collected from `Send("analyse_batch", ...)` |
| `merged_metrics` | `MergedMarketMetrics` | Deterministic demand, recency, employer, compensation, and skill counts |
| `assumptions`, `brief`, `brief_markdown`, `model_used` | `list[str]`, `MarketBrief`, `str` | Final client-ready brief (JSON + Markdown) and transparency metadata |

### Confidence Tag Thresholds

- **Demand insights**: `High` ≥ 30 relevant postings; `Medium` 10–29 relevant postings; `Low` < 10 relevant postings.
- **Skills insights**: `High` ≥ 30 postings with extracted skills (`postings_with_skills`); `Medium` 10–29; `Low` < 10.
- **Compensation insights**: `High` ≥ 15 employer-disclosed salaries; `Medium` 5–14 disclosed salaries; `Low` < 5 disclosed salaries (or when stats rely solely on Adzuna ML estimates).

---

## Setup & Installation

### Prerequisites

- Python `3.11+`
- Gemini API key ([Google AI Studio](https://aistudio.google.com/))
- Adzuna API credentials ([Adzuna Developer Portal](https://developer.adzuna.com/))

### Install

```bash
git clone https://github.com/Charan0196/talent-market-scout.git
cd talent-market-scout

# Using uv (recommended)
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or using standard pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Configure Environment

```bash
cp .env.example .env
# Edit .env with GEMINI_API_KEY, ADZUNA_APP_ID, and ADZUNA_APP_KEY
```

Never commit `.env` or API keys to git.

---

## How to Run

### 1. CLI Mode

Clear request (skips pause and writes outputs):

```bash
scout run --role "Data Analyst" --location "Bangalore" --out-dir samples --prefix clear_data_analyst_bangalore
```

Ambiguous request (triggers interactive HITL clarifying pause):

```bash
scout run --role "Engineer" --location "Texas"
```

With optional Search Plan Approval pause (HITL Gate 2):

```bash
scout run --role "Data Analyst" --location "Bangalore" --approve-plan
```

### 2. Minimal Web UI

```bash
scout web --port 8000
# Open http://127.0.0.1:8000 in your browser
```

### 3. Run Tests & Linter

```bash
pytest --cov=talent_scout --cov-report=term-missing tests/
ruff check src tests
```

---

## Sample Runs

See `samples/` for two real end-to-end runs (JSON brief, Markdown brief, and run/question transcript):
- `samples/clear_data_analyst_bangalore.*` — Clear request (`"Data Analyst, Bangalore"`) that skips clarification.
- `samples/ambiguous_engineer_texas.*` — Ambiguous request (`"Engineer, Texas"`) that pauses with clarifying questions and resumes with answers.

See `docs/writeup.md` for the 1-page architectural write-up.

---

## Known Limitations

- **Adzuna description snippets**: Adzuna's public search endpoint returns ~500-character description snippets rather than full job descriptions, so niche skills listed only near the bottom of an ad may be undercounted.
- **Static FX conversion table**: Cross-currency normalization (e.g., recalling a stored `USD` preference on an Indian market query) uses static reference exchange rates documented in `RunNotes.assumptions` rather than live FX rates.
- **In-memory persistence**: Default `MemorySaver` checkpointer and `InMemoryStore` persist across threads/resumes within a running process, not across server restarts (swappable for `SqliteSaver` / `PostgresStore` in production).
- **Seniority mixing in Adzuna search**: Adzuna `what` matches keywords broadly, so compensation percentiles can mix junior and senior bands unless seniority is specified in the query.
