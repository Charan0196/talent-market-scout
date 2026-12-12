"""Resilient LangChain LLM wrapper with retries and fallback model support."""

from __future__ import annotations

import logging
import time
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from talent_scout.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def build_gemini_chat_model(
    model_name: str,
    api_key: str,
    timeout_seconds: float = 30.0,
) -> ChatGoogleGenerativeAI:
    """Construct a ChatGoogleGenerativeAI model configured for fast, clean output."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
        "timeout": timeout_seconds,
        "max_retries": 1,
    }
    if "gemini-3" in model_name or "gemini-4" in model_name:
        kwargs["thinking_level"] = "low"
    else:
        kwargs["temperature"] = 0.0
    return ChatGoogleGenerativeAI(**kwargs)


class ResilientLLMClient:
    """Executes structured-output and tool-bound calls with retry and model fallback."""

    def __init__(
        self,
        primary_model: BaseChatModel | Any,
        fallback_model: BaseChatModel | Any | None = None,
        primary_name: str = "primary",
        fallback_name: str = "fallback",
        retries_per_model: int = 2,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.retries_per_model = max(1, retries_per_model)

    @classmethod
    def from_settings(cls, settings: Settings) -> ResilientLLMClient:
        """Create a ResilientLLMClient backed by configured Gemini primary + fallback models."""
        primary = build_gemini_chat_model(
            model_name=settings.gemini_primary_model,
            api_key=settings.gemini_api_key,
        )
        fallback = build_gemini_chat_model(
            model_name=settings.gemini_fallback_model,
            api_key=settings.gemini_api_key,
        )
        return cls(
            primary_model=primary,
            fallback_model=fallback,
            primary_name=settings.gemini_primary_model,
            fallback_name=settings.gemini_fallback_model,
        )

    def invoke_structured(
        self,
        schema: type[T],
        system_prompt: str,
        human_prompt: str,
    ) -> tuple[T, str, bool]:
        """Invoke structured output with retries on primary and automatic fallback model."""
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
        models: list[tuple[Any, str, bool]] = [(self.primary_model, self.primary_name, False)]
        if self.fallback_model is not None:
            models.append((self.fallback_model, self.fallback_name, True))

        last_exc: Exception | None = None
        for model, name, is_fallback in models:
            structured = model.with_structured_output(schema)
            for attempt in range(self.retries_per_model):
                try:
                    result = structured.invoke(messages)
                    if result is None:
                        raise ValueError(f"Model '{name}' returned None for {schema.__name__}.")
                    if not isinstance(result, schema):
                        result = schema.model_validate(result)
                    return result, name, is_fallback
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning(
                        "Structured call failed on model=%s attempt=%d schema=%s: %s",
                        name,
                        attempt + 1,
                        schema.__name__,
                        exc,
                    )
                    if attempt + 1 < self.retries_per_model:
                        err_text = str(exc)
                        if "503" in err_text or "504" in err_text or "DEADLINE_EXCEEDED" in err_text:
                            break
                        time.sleep(0.3)

        assert last_exc is not None
        raise last_exc

    def invoke_with_tools(
        self,
        tools: list[BaseTool],
        messages: list[BaseMessage],
    ) -> tuple[AIMessage, str, bool]:
        """Invoke a tool-bound model with retry and automatic fallback model."""
        models: list[tuple[Any, str, bool]] = [(self.primary_model, self.primary_name, False)]
        if self.fallback_model is not None:
            models.append((self.fallback_model, self.fallback_name, True))

        last_exc: Exception | None = None
        for model, name, is_fallback in models:
            bound = model.bind_tools(tools)
            for attempt in range(self.retries_per_model):
                try:
                    result = bound.invoke(messages)
                    if not isinstance(result, AIMessage):
                        raise TypeError(f"Model '{name}' did not return an AIMessage.")
                    return result, name, is_fallback
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning(
                        "Tool-bound call failed on model=%s attempt=%d: %s",
                        name,
                        attempt + 1,
                        exc,
                    )
                    if attempt + 1 < self.retries_per_model:
                        err_text = str(exc)
                        if "503" in err_text or "504" in err_text or "DEADLINE_EXCEEDED" in err_text:
                            break
                        time.sleep(0.3)

        assert last_exc is not None
        raise last_exc
