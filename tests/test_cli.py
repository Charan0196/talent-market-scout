"""Tests for CLI parsing, execution, and sample file generation."""

import json
from types import SimpleNamespace

from talent_scout import cli
from talent_scout.runner import RunResult
from talent_scout.schemas import (
    ClarificationQA,
    CompensationStats,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MergedMarketMetrics,
    RecencyBreakdown,
    Recommendations,
    RunNotes,
)


def _dummy_brief() -> MarketBrief:
    return MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        currency="INR",
        summary="Test summary.",
        insights=[
            MarketInsight(
                category="demand",
                finding="10 postings found.",
                confidence="Medium",
                supporting_postings=10,
                confidence_rationale="10 postings.",
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000 - 1,200,000 / year",
            top_skills_to_lead=["SQL"],
            hiring_strategy_note="Highlight SQL.",
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", one_line_reason="Steady demand."),
        metrics=MergedMarketMetrics(
            total_fetched_deduped=10,
            relevant_postings=10,
            filtered_irrelevant=0,
            recency=RecencyBreakdown(last_7_days=10),
            top_employers=[],
            compensation=CompensationStats(
                currency="INR",
                total_relevant_postings=10,
                disclosed_count=5,
                disclosed_share_pct=50.0,
                predicted_only_count=0,
                missing_count=5,
                median_annual=1000000,
            ),
            top_skills=[],
        ),
        run_notes=RunNotes(
            questions_asked=[ClarificationQA(questions=["Q?"], answer="A")],
            postings_fetched_raw=10,
            postings_deduplicated=10,
            postings_analysed=10,
        ),
    )


def test_cli_parser_and_run_writes_sample_files(tmp_path, monkeypatch):
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "run",
            "--role",
            "Engineer",
            "--location",
            "Texas",
            "--answer",
            "Backend Software Engineer in Austin, TX",
            "--out-dir",
            str(tmp_path),
            "--prefix",
            "sample_test",
        ]
    )
    assert parsed.command == "run"
    assert parsed.role == "Engineer"

    brief = _dummy_brief()

    class _FakeRunner:
        def start_run(self, _req):
            return RunResult(
                thread_id="t-cli-1",
                status="interrupted",
                interrupt_payload={"kind": "clarification", "reason": "Ambiguous", "questions": ["Q?"]},
            )

        def resume_run(self, _tid, _ans):
            return RunResult(
                thread_id="t-cli-1",
                status="completed",
                brief=brief,
                brief_markdown="# Market Brief\n\nTest",
            )

    monkeypatch.setattr(cli, "ScoutRunner", _FakeRunner)
    rc = cli.run_cli(parsed)
    assert rc == 0

    json_file = tmp_path / "sample_test.json"
    md_file = tmp_path / "sample_test.md"
    run_file = tmp_path / "sample_test_run.json"
    assert json_file.exists()
    assert md_file.exists()
    assert run_file.exists()

    run_meta = json.loads(run_file.read_text(encoding="utf-8"))
    assert run_meta["interrupts_and_answers"][0]["resume_value"] == "Backend Software Engineer in Austin, TX"


def test_cli_handles_plan_approval_interrupt(monkeypatch):
    brief = _dummy_brief()

    class _FakeRunner:
        def start_run(self, _req):
            return RunResult(
                thread_id="t-cli-2",
                status="interrupted",
                interrupt_payload={"kind": "plan_approval", "search_plan": {"primary_title": "Data Analyst"}},
            )

        def resume_run(self, _tid, ans):
            assert ans == {"approved": True}
            return RunResult(thread_id="t-cli-2", status="completed", brief=brief, brief_markdown="# OK")

    monkeypatch.setattr(cli, "ScoutRunner", _FakeRunner)
    args = SimpleNamespace(
        role="Data Analyst",
        location="Bangalore",
        seniority=None,
        work_mode=None,
        currency=None,
        user_id="u1",
        approve_plan=True,
        answer="",
        out_dir=None,
        prefix=None,
    )
    assert cli.run_cli(args) == 0
