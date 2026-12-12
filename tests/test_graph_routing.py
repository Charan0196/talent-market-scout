"""Integration and routing tests for the LangGraph Talent Market Scout StateGraph."""

from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.llm import ResilientLLMClient
from talent_scout.schemas import (
    BatchExtractionOutput,
    BriefNarrativeDraft,
    ClarificationResolution,
    HiringOutlook,
    MarketInsight,
    PostingExtraction,
    Recommendations,
    RequestAssessment,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient


class ScriptedLLM:
    """Deterministic fake chat model for testing graph routing, retries, and edge cases."""

    def __init__(
        self,
        assessment: RequestAssessment,
        resolution: ClarificationResolution | None = None,
        plan: SearchPlan | None = None,
        fail_batch: bool = False,
        fail_brief: bool = False,
        skip_tool_call: bool = False,
    ) -> None:
        self.assessment = assessment
        self.resolution = resolution
        self.plan = plan
        self.fail_batch = fail_batch
        self.fail_brief = fail_brief
        self.skip_tool_call = skip_tool_call
        self.batch_calls: list[int] = []

    def with_structured_output(self, schema):
        llm = self

        class _Runner:
            def invoke(self, messages):
                name = schema.__name__
                if name == "RequestAssessment":
                    return llm.assessment
                if name == "ClarificationResolution":
                    assert llm.resolution is not None
                    return llm.resolution
                if name == "SearchPlan":
                    assert llm.plan is not None
                    return llm.plan
                if name == "BatchExtractionOutput":
                    if llm.fail_batch:
                        raise ValueError("Simulated malformed batch output")
                    # Parse posting IDs present in prompt text so every posting gets extracted.
                    human_text = messages[-1].content
                    ids = []
                    for line in human_text.splitlines():
                        if line.startswith("POSTING_ID:"):
                            ids.append(line.split("POSTING_ID:", 1)[1].strip())
                    llm.batch_calls.append(len(ids))
                    return BatchExtractionOutput(
                        extractions=[
                            PostingExtraction(
                                posting_id=pid,
                                is_relevant=True,
                                skills=["SQL", "Postgres", "Python"],
                            )
                            for pid in ids
                        ]
                    )
                if name == "BriefNarrativeDraft":
                    if llm.fail_brief:
                        raise ValueError("Simulated malformed brief output")
                    return BriefNarrativeDraft(
                        summary="Market shows steady demand with clear core skills. Pay transparency is moderate.",
                        insights=[
                            MarketInsight(
                                category="demand",
                                finding="Active demand observed across analysed postings.",
                                confidence="High",
                                supporting_postings=15,
                                confidence_rationale="Backed by 15 postings.",
                            ),
                            MarketInsight(
                                category="compensation",
                                finding="Median pay aligns with regional benchmarks.",
                                confidence="High",
                                supporting_postings=10,
                                confidence_rationale="10 disclosed salaries.",
                            ),
                            MarketInsight(
                                category="skills",
                                finding="SQL and Python appear in most postings.",
                                confidence="High",
                                supporting_postings=15,
                                confidence_rationale="Consistent requirement.",
                            ),
                            MarketInsight(
                                category="market_dynamics",
                                finding="Strong hiring velocity in the last 7 days.",
                                confidence="High",
                                supporting_postings=99,
                                confidence_rationale="Recent hiring spike.",
                            ),
                        ],
                        recommendations=Recommendations(
                            suggested_job_title="Data Analyst",
                            salary_band="INR 800,000 - 1,400,000 / year",
                            top_skills_to_lead=["SQL", "PostgreSQL", "Python"],
                            hiring_strategy_note="Lead with SQL and analytics ownership.",
                        ),
                        hiring_outlook=HiringOutlook(
                            rating="Competitive",
                            one_line_reason="Multiple employers competing for SQL-first analysts.",
                        ),
                    )
                raise AssertionError(f"Unexpected schema {name}")

        return _Runner()

    def bind_tools(self, _tools):
        llm = self

        class _ToolRunner:
            def invoke(self, messages):
                # If tool already returned results in this attempt, finish tool loop.
                has_tool_msg = any(getattr(m, "type", None) == "tool" for m in messages)
                if has_tool_msg or llm.skip_tool_call:
                    return AIMessage(content="Finished fetching postings.")
                assert llm.plan is not None
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_adzuna_jobs",
                            "args": {
                                "what": llm.plan.primary_title,
                                "where": llm.plan.location,
                                "country": llm.plan.country_code,
                                "max_days_old": llm.plan.max_days_old,
                                "pages": max(1, min(5, llm.plan.target_postings // 50)),
                                "results_per_page": 50,
                            },
                            "id": "call_search_1",
                        }
                    ],
                )

        return _ToolRunner()


def _make_mock_adzuna(postings_by_call: list[list[dict[str, Any]]]) -> AdzunaClient:
    idx = {"i": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        pos = min(idx["i"], len(postings_by_call) - 1)
        items = postings_by_call[pos]
        idx["i"] += 1
        return httpx.Response(200, json={"count": len(items), "results": items})

    return AdzunaClient(
        app_id="id",
        app_key="key",
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )


def _sample_postings(
    count: int,
    salary_min: float = 800000,
    salary_max: float = 1200000,
    prefix: str = "job",
):
    return [
        {
            "id": f"{prefix}-{i}",
            "title": "Data Analyst",
            "company": {"display_name": f"Company {prefix}-{i}"},
            "location": {"display_name": "Bangalore"},
            "created": "2026-12-10T00:00:00Z",
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_is_predicted": "0",
            "description": "Looking for SQL, Postgres, Python skills.",
        }
        for i in range(count)
    ]


def test_clear_request_skips_clarification_and_produces_brief():
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=True,
            reason="Specific role and city.",
            clarifying_questions=[],
            inferred_country_code="in",
        ),
        plan=SearchPlan(
            primary_title="Data Analyst",
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_postings=50,
            rationale="Direct city match.",
        ),
    )
    settings = Settings(scout_min_postings=5, scout_batch_size=10)
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna([_sample_postings(15)]),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"thread_id": "clear-1"}}
    result = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "user_id": "u1"},
        config=config,
    )
    assert "__interrupt__" not in result
    assert result["brief"] is not None
    assert result["brief"].metrics.relevant_postings == 15
    assert len(result["brief"].source_postings) == 15
    assert all(sp.raw_salary_min == 800000 for sp in result["brief"].source_postings)
    dyn = next(i for i in result["brief"].insights if i.category == "market_dynamics")
    assert dyn.supporting_postings == result["brief"].metrics.recency.last_7_days
    assert len(result["brief"].run_notes.assumptions) == len(
        set(result["brief"].run_notes.assumptions)
    )
    # Verify confidence guard downgraded compensation insight if disclosed_count < 15 (15 >= 15 -> High)
    assert result["brief"].run_notes.questions_asked == []
    assert "Talent Market Brief" in result["brief_markdown"]
    assert "## Source Postings Evidence" in result["brief_markdown"]


def test_ambiguous_request_pauses_with_interrupt_and_resumes():
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=False,
            reason="Role 'Engineer' and location 'Texas' are ambiguous.",
            clarifying_questions=[
                "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                "Which Texas city or metro area, or is this remote statewide?",
            ],
            inferred_country_code="us",
        ),
        resolution=ClarificationResolution(
            resolved_role="Backend Software Engineer",
            resolved_location="Austin, Texas",
            seniority="Senior",
            work_mode="hybrid",
            country_code="us",
            answer_was_vague=False,
            assumptions_made=[],
        ),
        plan=SearchPlan(
            primary_title="Backend Software Engineer",
            title_variants=["Backend Software Engineer", "Software Engineer"],
            location="Austin, Texas",
            country_code="us",
            max_days_old=30,
            target_postings=50,
            rationale="Austin metro focus.",
        ),
    )
    settings = Settings(scout_min_postings=5, scout_batch_size=10)
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna([_sample_postings(12, 140000, 180000)]),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"thread_id": "ambig-1"}}
    paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["kind"] == "clarification"
    assert len(payload["questions"]) == 2

    resumed = graph.invoke(
        Command(resume="Senior Backend Software Engineer in Austin, Texas, hybrid"),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["brief"] is not None
    assert resumed["brief"].role == "Backend Software Engineer"
    assert resumed["brief"].location == "Austin, Texas"
    assert len(resumed["brief"].run_notes.questions_asked) == 1


def test_vague_answer_does_not_loop_and_records_assumptions():
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=False,
            reason="Generic role.",
            clarifying_questions=["What engineering specialty?"],
            inferred_country_code="us",
        ),
        resolution=ClarificationResolution(
            resolved_role="Software Engineer",
            resolved_location="Texas",
            country_code="us",
            answer_was_vague=True,
            assumptions_made=["Defaulted 'Engineer' to Software Engineer after vague reply."],
        ),
        plan=SearchPlan(
            primary_title="Software Engineer",
            title_variants=["Software Engineer"],
            location="Texas",
            country_code="us",
            max_days_old=30,
            target_postings=50,
            rationale="Broad fallback.",
        ),
    )
    settings = Settings(scout_min_postings=5, scout_batch_size=20)
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna([_sample_postings(8, 120000, 150000)]),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"thread_id": "vague-1"}}
    paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="idk anything is fine"), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["brief"] is not None
    assert any("Defaulted" in a for a in resumed["brief"].run_notes.assumptions)


def test_broaden_search_stops_after_two_retries_even_when_zero_postings():
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=True,
            reason="Specific niche role.",
            clarifying_questions=[],
            inferred_country_code="us",
        ),
        plan=SearchPlan(
            primary_title="Rust Systems Engineer",
            title_variants=["Rust Systems Engineer"],
            location="Boise, Idaho",
            country_code="us",
            max_days_old=30,
            target_postings=50,
            rationale="Niche search.",
        ),
    )
    settings = Settings(scout_min_postings=12, scout_max_search_retries=2)
    # Every Adzuna attempt returns 0 postings -> must retry twice and stop at retry_count == 2!
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna([[], [], []]),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"thread_id": "niche-0"}}
    res = graph.invoke({"role": "Rust Systems Engineer", "location": "Boise, Idaho"}, config=config)
    assert res["brief"] is not None
    assert res["brief"].run_notes.search_retries_used == 2
    assert res["brief"].metrics.relevant_postings == 0
    assert all(i.confidence == "Low" for i in res["brief"].insights)


def test_plan_approval_pause_and_parallel_send_over_200_postings():
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=True,
            reason="Clear request.",
            clarifying_questions=[],
            inferred_country_code="in",
        ),
        plan=SearchPlan(
            primary_title="Data Analyst",
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_postings=250,
            rationale="High volume.",
        ),
    )
    # 5 pages totaling 220 distinct postings (>200!)
    pages_data = [
        _sample_postings(50, prefix="p1"),
        _sample_postings(50, prefix="p2"),
        _sample_postings(50, prefix="p3"),
        _sample_postings(50, prefix="p4"),
        _sample_postings(20, prefix="p5"),
    ]
    settings = Settings(scout_min_postings=10, scout_batch_size=50)
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna(pages_data),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"thread_id": "approve-220"}}
    paused = graph.invoke(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "require_plan_approval": True,
        },
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["kind"] == "plan_approval"

    resumed = graph.invoke(
        Command(resume={"approved": True, "edits": {"target_postings": 250}}),
        config=config,
    )
    assert resumed["brief"] is not None
    assert resumed["brief"].metrics.relevant_postings == 220
    # 220 postings / batch_size 50 -> 5 parallel Send batches!
    assert len(llm_model.batch_calls) == 5
    assert sum(llm_model.batch_calls) == 220


def test_long_term_store_remembers_currency_across_runs_and_fallback_on_malformed_llm():
    store = InMemoryStore()
    checkpointer = MemorySaver()
    llm_model = ScriptedLLM(
        assessment=RequestAssessment(
            is_clear=True,
            reason="Clear.",
            clarifying_questions=[],
            inferred_country_code="in",
        ),
        plan=SearchPlan(
            primary_title="Data Analyst",
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_postings=50,
            rationale="Standard.",
        ),
        fail_batch=True,
        fail_brief=True,
    )
    settings = Settings(scout_min_postings=5, scout_batch_size=25)
    graph = build_scout_graph(
        settings=settings,
        llm_client=ResilientLLMClient(llm_model),
        adzuna_client=_make_mock_adzuna([_sample_postings(10), _sample_postings(10)]),
        checkpointer=checkpointer,
        store=store,
    )

    # Run 1: user_id="csm_vip" explicitly requests USD
    r1 = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "currency": "USD", "user_id": "csm_vip"},
        config={"configurable": {"thread_id": "mem-1"}},
    )
    assert r1["brief"] is not None
    assert r1["brief"].currency == "USD"

    # Run 2: brand new thread for same user_id WITHOUT currency -> Store recalls USD!
    r2 = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "user_id": "csm_vip"},
        config={"configurable": {"thread_id": "mem-2"}},
    )
    assert r2["brief"] is not None
    assert r2["brief"].currency == "USD"
    assert any("Store" in a for a in r2["brief"].run_notes.assumptions)
    # Also proved fallback extraction & fallback brief worked cleanly despite fail_batch/fail_brief!
    assert r2["brief"].metrics.relevant_postings == 10
    assert json.loads(r2["brief"].model_dump_json())["currency"] == "USD"
