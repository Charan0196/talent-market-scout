"""Tests for the FastAPI Web UI backend and HITL resume endpoints."""

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from talent_scout.config import Settings
from talent_scout.llm import ResilientLLMClient
from talent_scout.runner import ScoutRunner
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
from talent_scout.web.app import create_app


class _WebStubLLM:
    def __init__(self, clear: bool) -> None:
        self.clear = clear

    def with_structured_output(self, schema):
        clear = self.clear

        class _Runner:
            def invoke(self, messages):
                name = schema.__name__
                if name == "RequestAssessment":
                    return RequestAssessment(
                        is_clear=clear,
                        reason="Clear" if clear else "Role and state are ambiguous.",
                        clarifying_questions=[] if clear else ["Which discipline?", "Which city?"],
                        inferred_country_code="in" if clear else "us",
                    )
                if name == "ClarificationResolution":
                    return ClarificationResolution(
                        resolved_role="Backend Software Engineer",
                        resolved_location="Austin, Texas",
                        country_code="us",
                        answer_was_vague=False,
                        assumptions_made=[],
                    )
                if name == "SearchPlan":
                    return SearchPlan(
                        primary_title="Data Analyst" if clear else "Backend Software Engineer",
                        title_variants=["Data Analyst"] if clear else ["Backend Software Engineer"],
                        location="Bangalore" if clear else "Austin, Texas",
                        country_code="in" if clear else "us",
                        max_days_old=30,
                        target_postings=50,
                        rationale="Standard search.",
                    )
                if name == "BatchExtractionOutput":
                    ids = [
                        line.split("POSTING_ID:", 1)[1].strip()
                        for line in messages[-1].content.splitlines()
                        if line.startswith("POSTING_ID:")
                    ]
                    return BatchExtractionOutput(
                        extractions=[
                            PostingExtraction(posting_id=pid, is_relevant=True, skills=["SQL", "Python"])
                            for pid in ids
                        ]
                    )
                return BriefNarrativeDraft(
                    summary="Market summary grounded in 10 postings.",
                    insights=[
                        MarketInsight(
                            category="demand",
                            finding="10 postings found.",
                            confidence="Medium",
                            supporting_postings=10,
                            confidence_rationale="10 postings.",
                        ),
                        MarketInsight(
                            category="compensation",
                            finding="Pay disclosed across 10 postings.",
                            confidence="Medium",
                            supporting_postings=10,
                            confidence_rationale="10 postings.",
                        ),
                        MarketInsight(
                            category="skills",
                            finding="SQL and Python lead.",
                            confidence="Medium",
                            supporting_postings=10,
                            confidence_rationale="10 postings.",
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_job_title="Data Analyst",
                        salary_band="USD 100,000 - 130,000 / year",
                        top_skills_to_lead=["SQL", "Python"],
                        hiring_strategy_note="Lead with SQL.",
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        one_line_reason="Healthy employer demand.",
                    ),
                )

        return _Runner()

    def bind_tools(self, _tools):
        clear = self.clear

        class _ToolRunner:
            def invoke(self, messages):
                if any(getattr(m, "type", None) == "tool" for m in messages):
                    return AIMessage(content="Done")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_adzuna_jobs",
                            "args": {
                                "what": "Data Analyst" if clear else "Backend Software Engineer",
                                "where": "Bangalore" if clear else "Austin, Texas",
                                "country": "in" if clear else "us",
                                "pages": 1,
                            },
                            "id": "call_1",
                        }
                    ],
                )

        return _ToolRunner()


def _make_test_runner(clear: bool = True) -> ScoutRunner:
    def handler(_request: httpx.Request) -> httpx.Response:
        items = [
            {
                "id": f"web-{i}",
                "title": "Data Analyst",
                "company": {"display_name": f"WebCo {i}"},
                "location": {"display_name": "Bangalore"},
                "created": "2026-12-10T00:00:00Z",
                "salary_min": 800000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
                "description": "SQL and Python",
            }
            for i in range(10)
        ]
        return httpx.Response(200, json={"count": len(items), "results": items})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    return ScoutRunner(
        settings=Settings(scout_min_postings=5, scout_batch_size=10),
        llm_client=ResilientLLMClient(_WebStubLLM(clear=clear)),
        adzuna_client=adzuna,
    )


def test_web_app_serves_ui_and_handles_clear_run():
    app = create_app(runner=_make_test_runner(clear=True))
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Talent Market Scout" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/api/runs",
        json={"role": "Data Analyst", "location": "Bangalore", "currency": "USD", "user_id": "u_web"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["brief"]["currency"] == "USD"
    assert len(data["brief"]["source_postings"]) == 10
    assert "Talent Market Brief" in data["brief_markdown"]
    assert "## Source Postings Evidence" in data["brief_markdown"]

    prefs = client.get("/api/preferences/u_web")
    assert prefs.status_code == 200
    assert prefs.json()["preferences"]["currency"] == "USD"


def test_web_app_pauses_for_clarification_and_resumes():
    app = create_app(runner=_make_test_runner(clear=False))
    client = TestClient(app)

    start = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"})
    assert start.status_code == 200
    start_data = start.json()
    assert start_data["status"] == "interrupted"
    assert start_data["interrupt_payload"]["kind"] == "clarification"
    tid = start_data["thread_id"]

    resumed = client.post(
        f"/api/runs/{tid}/resume",
        json={"resume_value": "Backend Software Engineer in Austin, Texas"},
    )
    assert resumed.status_code == 200
    res_data = resumed.json()
    assert res_data["status"] == "completed"
    assert res_data["brief"]["role"] == "Backend Software Engineer"
    assert len(res_data["brief"]["source_postings"]) == 10
    assert "demand-side" in res_data["brief"]["hiring_outlook"]["methodology_note"].lower()

    missing = client.post("/api/runs/does-not-exist/resume", json={"resume_value": "hi"})
    assert missing.status_code == 404
