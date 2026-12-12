"""Tests for resilient LLM structured/tool invocation and MarketBrief formatting."""

import json

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from talent_scout.formatting import render_brief_json, render_brief_markdown
from talent_scout.llm import ResilientLLMClient
from talent_scout.schemas import (
    ClarificationQA,
    CompensationStats,
    EmployerCount,
    EvidencePosting,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MergedMarketMetrics,
    RecencyBreakdown,
    Recommendations,
    RunNotes,
    SkillCount,
)


class _DummySchema(BaseModel):
    answer: str


class _FailingRunnable:
    def invoke(self, _messages):
        raise ValueError("Malformed JSON from primary model")


class _SuccessRunnable:
    def __init__(self, result):
        self.result = result

    def invoke(self, _messages):
        return self.result


class _FakeChatModel:
    def __init__(self, model_name: str, should_fail: bool = False, structured_val=None, ai_msg=None):
        self.model_name = model_name
        self.should_fail = should_fail
        self.structured_val = structured_val
        self.ai_msg = ai_msg

    def with_structured_output(self, _schema):
        if self.should_fail:
            return _FailingRunnable()
        return _SuccessRunnable(self.structured_val)

    def bind_tools(self, _tools):
        if self.should_fail:
            return _FailingRunnable()
        return _SuccessRunnable(self.ai_msg)


def test_resilient_llm_client_falls_back_on_malformed_primary_output():
    primary = _FakeChatModel("primary-model", should_fail=True)
    fallback = _FakeChatModel(
        "fallback-model",
        should_fail=False,
        structured_val=_DummySchema(answer="ok"),
    )
    client = ResilientLLMClient(
        primary_model=primary,
        fallback_model=fallback,
        primary_name="primary-model",
        fallback_name="fallback-model",
    )

    result, used_model, used_fallback = client.invoke_structured(
        _DummySchema,
        system_prompt="sys",
        human_prompt="usr",
    )
    assert result.answer == "ok"
    assert used_model == "fallback-model"
    assert used_fallback is True


def test_resilient_llm_client_tool_call_falls_back():
    primary = _FakeChatModel("primary-model", should_fail=True)
    msg = AIMessage(
        content="",
        tool_calls=[{"name": "search_adzuna_jobs", "args": {"what": "Data Analyst"}, "id": "1"}],
    )
    fallback = _FakeChatModel("fallback-model", should_fail=False, ai_msg=msg)
    client = ResilientLLMClient(
        primary_model=primary,
        fallback_model=fallback,
        primary_name="primary-model",
        fallback_name="fallback-model",
    )
    out, used_model, used_fallback = client.invoke_with_tools([], [])
    assert out.tool_calls[0]["name"] == "search_adzuna_jobs"
    assert used_model == "fallback-model"
    assert used_fallback is True


def test_render_brief_json_and_markdown_contains_all_sections():
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        currency="INR",
        summary="Demand for Data Analysts in Bangalore is active across 45 postings. SQL and Power BI dominate requirements.",
        insights=[
            MarketInsight(
                category="demand",
                finding="45 relevant postings found, with 28 posted in the last 14 days.",
                confidence="High",
                supporting_postings=45,
                confidence_rationale=">= 30 relevant postings.",
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000 - 1,400,000 / year",
            top_skills_to_lead=["SQL", "Python", "Power BI"],
            hiring_strategy_note="Highlight SQL and BI dashboard ownership.",
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            one_line_reason="Healthy posting volume from multiple tech employers makes pay transparency key.",
        ),
        metrics=MergedMarketMetrics(
            total_fetched_deduped=48,
            relevant_postings=45,
            filtered_irrelevant=3,
            recency=RecencyBreakdown(last_7_days=15, days_8_to_14=13, days_15_to_30=17),
            top_employers=[EmployerCount(company="Acme Analytics", postings=4)],
            compensation=CompensationStats(
                currency="INR",
                total_relevant_postings=45,
                disclosed_count=18,
                disclosed_share_pct=40.0,
                predicted_only_count=0,
                missing_count=27,
                min_annual=600000,
                q1_25th_annual=800000,
                median_annual=1100000,
                q3_75th_annual=1400000,
                max_annual=2000000,
            ),
            top_skills=[SkillCount(skill="SQL", postings=38, share_pct=84.4)],
        ),
        run_notes=RunNotes(
            questions_asked=[ClarificationQA(questions=[], answer="", assumptions=[])],
            postings_fetched_raw=50,
            postings_deduplicated=48,
            postings_analysed=45,
            search_retries_used=0,
            broadening_steps=[],
            assumptions=["Defaulted reporting currency to INR."],
            warnings=[],
            confidence_thresholds={"demand": "High >= 30"},
            model_used="gemini-3.5-flash",
        ),
        source_postings=[
            EvidencePosting(
                posting_id="job-101",
                title="Data Analyst",
                employer="Acme Analytics",
                location="Bangalore",
                posted_at="2026-12-10T00:00:00Z",
                salary_display="INR 800,000 - 1,200,000 / year (disclosed)",
                salary_status="disclosed",
                redirect_url="https://example.com/101",
                extracted_skills=["SQL"],
            )
        ],
    )

    as_json = render_brief_json(brief)
    parsed = json.loads(as_json)
    assert parsed["role"] == "Data Analyst"
    assert parsed["hiring_outlook"]["rating"] == "Competitive"
    assert parsed["source_postings"][0]["posting_id"] == "job-101"

    md = render_brief_markdown(brief)
    assert "# Talent Market Brief: Data Analyst" in md
    assert "Competitive" in md
    assert "[High | 45 postings]" in md
    assert "INR 1,100,000" in md
    assert "SQL" in md
    assert "## Source Postings Evidence" in md
    assert "https://example.com/101" in md
    assert "demand-side" in md.lower()
    assert "## Run Notes" in md
