"""High-level orchestration runner wrapping LangGraph thread lifecycle and interrupts."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.config import Settings, get_settings
from talent_scout.graph import build_scout_graph, create_memory_checkpointer
from talent_scout.llm import ResilientLLMClient
from talent_scout.schemas import HiringRequestInput, MarketBrief
from talent_scout.tools.adzuna import AdzunaClient


@dataclass
class RunResult:
    """Normalized outcome of starting or resuming a Talent Market Scout thread."""

    thread_id: str
    status: str  # "interrupted" | "completed"
    interrupt_payload: dict[str, Any] | None = None
    brief: MarketBrief | None = None
    brief_markdown: str = ""


class ScoutRunner:
    """Manages compiled LangGraph checkpointer + long-term Store across threads."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: ResilientLLMClient | None = None,
        adzuna_client: AdzunaClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.checkpointer = create_memory_checkpointer()
        self.store = InMemoryStore()
        self.graph = build_scout_graph(
            settings=self.settings,
            llm_client=llm_client,
            adzuna_client=adzuna_client,
            checkpointer=self.checkpointer,
            store=self.store,
        )

    def start_run(self, request: HiringRequestInput, thread_id: str | None = None) -> RunResult:
        """Start a new hiring market brief run and return either an interrupt or completed brief."""
        tid = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": tid}}
        output = self.graph.invoke(request.model_dump(), config=config)
        return self._to_run_result(tid, output)

    def resume_run(self, thread_id: str, resume_value: Any) -> RunResult:
        """Resume a paused run on the same thread using Command(resume=...)."""
        config = {"configurable": {"thread_id": thread_id}}
        output = self.graph.invoke(Command(resume=resume_value), config=config)
        return self._to_run_result(thread_id, output)

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """Inspect current checkpointed graph state for a thread."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        interrupts = [
            intr.value
            for task in getattr(snapshot, "tasks", ())
            for intr in getattr(task, "interrupts", ())
        ]
        return {
            "thread_id": thread_id,
            "next": list(snapshot.next),
            "interrupt_payload": interrupts[0] if interrupts else None,
            "values": snapshot.values,
        }

    def get_user_preferences(self, user_id: str) -> dict[str, Any] | None:
        """Read stored long-term preferences from LangGraph Store."""
        item = self.store.get(("user_preferences", user_id), "preferences")
        return dict(item.value) if item and isinstance(item.value, dict) else None

    def get_mermaid_diagram(self) -> str:
        """Return a Mermaid representation of the compiled LangGraph StateGraph."""
        return self.graph.get_graph().draw_mermaid()

    @staticmethod
    def _to_run_result(thread_id: str, output: dict[str, Any]) -> RunResult:
        if output.get("__interrupt__"):
            payload = output["__interrupt__"][0].value
            return RunResult(
                thread_id=thread_id,
                status="interrupted",
                interrupt_payload=payload if isinstance(payload, dict) else {"value": payload},
            )
        return RunResult(
            thread_id=thread_id,
            status="completed",
            brief=output.get("brief"),
            brief_markdown=output.get("brief_markdown", ""),
        )
