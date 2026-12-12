"""Command-line interface for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from talent_scout.formatting import render_brief_json
from talent_scout.runner import RunResult, ScoutRunner
from talent_scout.schemas import HiringRequestInput


def _prompt_for_interrupt(console: Console, payload: dict[str, Any], scripted_answer: str | None) -> Any:
    kind = payload.get("kind", "clarification")
    if kind == "plan_approval":
        plan = payload.get("search_plan", {})
        console.print(
            Panel(
                json.dumps(plan, indent=2),
                title="Search Plan Approval (HITL Gate 2)",
                border_style="cyan",
            )
        )
        if scripted_answer is not None:
            return {"approved": True}
        raw = console.input(
            "[bold cyan]Press Enter to approve, or enter JSON overrides (e.g. {\"target_postings\": 150}):[/bold cyan] "
        ).strip()
        if not raw:
            return {"approved": True}
        try:
            edits = json.loads(raw)
            return {"approved": True, "edits": edits} if isinstance(edits, dict) else {"approved": True}
        except json.JSONDecodeError:
            return {"approved": True}

    reason = payload.get("reason", "")
    questions = payload.get("questions", [])
    q_lines = "\n".join(f"{idx}. {q}" for idx, q in enumerate(questions, start=1))
    console.print(
        Panel(
            f"[bold]Reason:[/bold] {reason}\n\n{q_lines}",
            title="Clarifying Questions Required (HITL Gate 1)",
            border_style="yellow",
        )
    )
    if scripted_answer is not None:
        console.print(f"[dim]Using scripted answer:[/dim] {scripted_answer}")
        return scripted_answer
    return console.input("[bold yellow]Your answer:[/bold yellow] ").strip()


def _save_run_outputs(
    out_dir: Path,
    prefix: str,
    request: HiringRequestInput,
    result: RunResult,
    transcript: list[dict[str, Any]],
) -> None:
    assert result.brief is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}.json"
    md_path = out_dir / f"{prefix}.md"
    run_log_path = out_dir / f"{prefix}_run.json"

    json_path.write_text(render_brief_json(result.brief), encoding="utf-8")
    md_path.write_text(result.brief_markdown, encoding="utf-8")
    run_log = {
        "input": request.model_dump(),
        "thread_id": result.thread_id,
        "interrupts_and_answers": transcript,
        "output_files": {
            "json": str(json_path),
            "markdown": str(md_path),
        },
    }
    run_log_path.write_text(json.dumps(run_log, indent=2), encoding="utf-8")


def run_cli(args: argparse.Namespace) -> int:
    console = Console()
    runner = ScoutRunner()
    request = HiringRequestInput(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        user_id=args.user_id,
        require_plan_approval=args.approve_plan,
    )

    result = runner.start_run(request)
    transcript: list[dict[str, Any]] = []

    while result.status == "interrupted" and result.interrupt_payload is not None:
        payload = result.interrupt_payload
        answer = _prompt_for_interrupt(console, payload, args.answer)
        transcript.append({"interrupt": payload, "resume_value": answer})
        result = runner.resume_run(result.thread_id, answer)

    if result.brief is None:
        console.print("[red]Run finished without generating a brief.[/red]")
        return 1

    console.print(Markdown(result.brief_markdown))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        prefix = args.prefix or "market_brief"
        _save_run_outputs(out_dir, prefix, request, result, transcript)
        console.print(f"[green]Saved outputs to {out_dir / prefix}.{{json,md}}[/green]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scout",
        description="Talent Market Scout Agent (LangGraph + LangChain + Adzuna)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the Talent Market Scout agent for a hiring request")
    run_p.add_argument("--role", required=True, help="Target job title or role")
    run_p.add_argument("--location", default="", help="Target city, state, country, or remote")
    run_p.add_argument("--seniority", default=None, help="Optional seniority level")
    run_p.add_argument(
        "--work-mode",
        choices=["remote", "hybrid", "onsite", "any"],
        default=None,
        help="Optional work mode",
    )
    run_p.add_argument("--currency", default=None, help="Optional output currency (e.g. USD, INR)")
    run_p.add_argument("--user-id", default="default_csm", help="User ID for LangGraph Store memory")
    run_p.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable second HITL pause to review/edit the search plan before fetching",
    )
    run_p.add_argument("--answer", default=None, help="Non-interactive clarification answer")
    run_p.add_argument("--out-dir", default=None, help="Optional directory to save JSON/MD outputs")
    run_p.add_argument("--prefix", default=None, help="Output filename prefix when --out-dir is set")

    web_p = sub.add_parser("web", help="Start the minimal FastAPI web UI")
    web_p.add_argument("--host", default="127.0.0.1", help="Bind host")
    web_p.add_argument("--port", type=int, default=8000, help="Port number")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "web":
        uvicorn.run("talent_scout.web.app:app", host=args.host, port=args.port, reload=False)
    else:
        raise SystemExit(run_cli(args))


if __name__ == "__main__":
    main()
