# Talent Market Scout Agent — Design Write-Up

## 1. Architecture: Graph & State Design

The agent is built as an explicit LangGraph `StateGraph` (`src/talent_scout/graph.py`) backed by a typed `ScoutState` schema (`src/talent_scout/schemas.py`). I split control flow into small, single-responsibility nodes connected by explicit conditional edges rather than a monolithic ReAct loop so every routing decision—ambiguity gating, optional plan approval, bounded retry broadening, and batch fan-out—is inspectable, deterministic, and independently testable.

- **Graph flow**: `intake_request` → *(conditional `route_after_intake`)* → [`clarify_request` (HITL)] → `plan_search` → *(conditional `route_after_plan`)* → [`approve_plan` (HITL)] → `fetch_agent` ↔ `jobs_tool_node` → `dedupe_postings` → *(conditional `route_after_dedupe`)* → [`broaden_search` (≤ 2 retries)] or `prepare_analysis` → *(LangGraph `Send()` fan-out)* → parallel `analyse_batch` nodes → `merge_analyses` → `write_brief`.
- **State design**: `ScoutState` groups request inputs, clarification state (`is_clear`, `clarification_qa`, `clarification_done`), bounded search state (`search_plan`, `retry_count`, `fetch_messages` using `add_messages` and `Overwrite([])` on retries), deduplicated `postings`, `batch_analyses` (`Annotated[list[BatchAnalysis], operator.add]`), deterministic `merged_metrics`, and the Pydantic-validated `MarketBrief`.
- **Hybrid LLM + deterministic analysis**: Rather than asking an LLM to compute medians or percentiles across batches, `analyse_batch` extracts per-posting structured signals (`is_relevant`, canonicalized `skills`, and description salary mentions), and `compute_merged_metrics` / `build_evidence_postings` (`src/talent_scout/normalization.py`) compute exact Q1/median/Q3 pay, employer-disclosed vs. predicted pay shares, recency buckets, once-per-posting skill counts, and a traceable `source_postings` evidence table (IDs, employers, dates, pay status, and Adzuna URLs).
- **Resilience & Long-Term Memory**: The `@tool search_adzuna_jobs` uses `response_format="content_and_artifact"` so full job payloads travel in `ToolMessage.artifact` without bloating the tool-calling LLM prompt. `ResilientLLMClient` pairs retry logic with automatic failover (`gemini-3.5-flash-lite` ↔ `gemini-3.5-flash`) and deterministic fallbacks. `InMemoryStore` persists user currency preferences across runs keyed by `user_id`.

## 2. Human-in-the-Loop (HITL) Design

The graph implements two explicit `interrupt()` gates compiled with a `MemorySaver` checkpointer:
1. **Ambiguity clarification (`clarify_request`)**: When `intake_request` flags a generic role or broad geography (e.g., `"Engineer, Texas"`), execution pauses with 1–3 targeted questions. Clear requests (e.g., `"Data Analyst, Bangalore"`) bypass the gate entirely. Resuming on the same `thread_id` via `Command(resume=...)` resolves the reply into updated state and sets `clarification_done = True`—so even vague replies (e.g., `"idk anywhere"`) log explicit assumptions and proceed without infinite loops.
2. **Optional search-plan approval (`approve_plan`)**: Controlled by `require_plan_approval`, this second `interrupt()` surfaces the drafted `SearchPlan` (titles, location, country code, recency window, target volume) so a user can approve or override fields before any Adzuna API quota is spent.

## 3. Honest Failure Modes

- **500-character snippet truncation skews skill prevalence**: Adzuna's search API returns ~500-character description snippets rather than full job descriptions. In our live Bangalore `"Data Analyst"` run (49 postings) and Austin `"Backend Software Engineer"` run (18 postings), employer boilerplate filled the top of many snippets, causing core skills like SQL or Python to extract at lower percentages than exist on the full posting pages. Our `postings_with_skills` confidence guard honestly caps skill insights at `Low` when extracted skill coverage is `< 10` postings, rather than overclaiming.
- **Noisy seniority/title matching in Adzuna keyword search**: Searching `"Data Analyst"` returns a mix of junior, mid, and lead postings, widening the compensation IQR when a request omits seniority.
- **Cross-currency static FX rates & single-location heuristics**: Cross-market currency overrides (e.g., recalling a stored `USD` preference on an Indian role) rely on a static reference FX table rather than live rates, and `infer_country_code` covers major Adzuna markets via keyword lookup rather than full geocoding.
- **API availability spikes**: During live testing, `gemini-3.5-flash` returned `503 UNAVAILABLE` / `504 DEADLINE_EXCEEDED`, which prompted configuring fast `503/504` failover to `gemini-3.5-flash-lite`.

## 4. What I Would Build Next

- **Full-description enrichment**: Fetch full posting bodies (via publisher feeds or Joveo's internal job feed) for a sampled subset to eliminate 500-character snippet skill undercounting.
- **Persistent checkpointing & Store**: Replace `MemorySaver` and `InMemoryStore` with `PostgresSaver`/`SqliteSaver` and `PostgresStore` so paused HITL threads and CSM preferences survive process restarts.
- **Seniority normalization & live FX**: Partition compensation bands by extracted seniority tier (`Junior` / `Mid` / `Senior`) and plug in a daily ECB/FX rate cache.
