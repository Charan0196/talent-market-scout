"""FastAPI backend serving the minimal HITL Web UI and run endpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from talent_scout.runner import RunResult, ScoutRunner
from talent_scout.schemas import HiringRequestInput, MarketBrief

STATIC_DIR = Path(__file__).parent / "static"


class ResumeRunRequest(BaseModel):
    """Payload to resume a paused LangGraph thread via Command(resume=...)."""

    resume_value: Any = Field(..., description="Answer text or plan approval/edits dict")


class RunResponse(BaseModel):
    """API response envelope representing an interrupted or completed run."""

    thread_id: str
    status: str
    interrupt_payload: dict[str, Any] | None = None
    brief: MarketBrief | None = None
    brief_markdown: str = ""
    stored_preferences: dict[str, Any] | None = None


def create_app(runner: ScoutRunner | None = None) -> FastAPI:
    """Create the FastAPI application wired to a ScoutRunner instance."""
    app = FastAPI(
        title="Talent Market Scout Agent",
        version="0.1.0",
        description="Human-in-the-loop LangGraph agent turning hiring requests into market briefs.",
    )
    active_runner = runner or ScoutRunner()

    def _serialize(result: RunResult, user_id: str | None = None) -> RunResponse:
        prefs = active_runner.get_user_preferences(user_id) if user_id else None
        return RunResponse(
            thread_id=result.thread_id,
            status=result.status,
            interrupt_payload=result.interrupt_payload,
            brief=result.brief,
            brief_markdown=result.brief_markdown,
            stored_preferences=prefs,
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/graph")
    def graph_diagram() -> dict[str, str]:
        return {"mermaid": active_runner.get_mermaid_diagram()}

    @app.get("/api/preferences/{user_id}")
    def get_preferences(user_id: str) -> dict[str, Any]:
        return {
            "user_id": user_id,
            "preferences": active_runner.get_user_preferences(user_id) or {},
        }

    @app.post("/api/runs", response_model=RunResponse)
    def start_run(request: HiringRequestInput) -> RunResponse:
        result = active_runner.start_run(request)
        return _serialize(result, user_id=request.user_id)

    @app.post("/api/runs/{thread_id}/resume", response_model=RunResponse)
    def resume_run(thread_id: str, payload: ResumeRunRequest) -> RunResponse:
        state_info = active_runner.get_thread_state(thread_id)
        if not state_info["values"]:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        if not state_info["next"]:
            raise HTTPException(status_code=400, detail=f"Thread '{thread_id}' is not paused.")

        result = active_runner.resume_run(thread_id, payload.resume_value)
        user_id = state_info["values"].get("user_id")
        return _serialize(result, user_id=user_id)

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str) -> dict[str, Any]:
        state_info = active_runner.get_thread_state(thread_id)
        if not state_info["values"]:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        brief = state_info["values"].get("brief")
        return {
            "thread_id": thread_id,
            "next": state_info["next"],
            "interrupt_payload": state_info["interrupt_payload"],
            "brief": brief.model_dump() if brief else None,
            "brief_markdown": state_info["values"].get("brief_markdown", ""),
        }

    return app


app = create_app()
