"""Explicit LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Overwrite, Send, interrupt

from talent_scout.config import Settings, get_settings
from talent_scout.formatting import format_money, render_brief_markdown
from talent_scout.llm import ResilientLLMClient
from talent_scout.normalization import (
    CONFIDENCE_THRESHOLDS_DESCRIPTION,
    build_evidence_postings,
    compute_confidence_level,
    compute_merged_metrics,
    deduplicate_postings,
    enforce_confidence_level,
    fallback_extract_batch,
    infer_country_code,
    resolve_target_currency,
)
from talent_scout.prompts import (
    ASSESS_REQUEST_SYSTEM,
    BATCH_EXTRACT_SYSTEM,
    FETCH_AGENT_SYSTEM,
    PLAN_SEARCH_SYSTEM,
    RESOLVE_CLARIFICATION_SYSTEM,
    SYNTHESIZE_BRIEF_SYSTEM,
)
from talent_scout.schemas import (
    BatchAnalysis,
    BatchExtractionOutput,
    BatchTaskState,
    BriefNarrativeDraft,
    ClarificationQA,
    ClarificationResolution,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MergedMarketMetrics,
    Recommendations,
    RequestAssessment,
    RunNotes,
    ScoutState,
    SearchPlan,
)
from talent_scout.tools.adzuna import (
    SUPPORTED_ADZUNA_COUNTRIES,
    AdzunaClient,
    build_search_adzuna_tool,
)

logger = logging.getLogger(__name__)

_GENERIC_ROLES = frozenset(
    {
        "engineer",
        "developer",
        "analyst",
        "manager",
        "consultant",
        "specialist",
        "designer",
        "lead",
        "intern",
        "associate",
        "architect",
        "coordinator",
    }
)

_BROAD_LOCATIONS = frozenset(
    {
        "",
        "texas",
        "california",
        "florida",
        "new york",
        "india",
        "usa",
        "us",
        "u.s.",
        "united states",
        "uk",
        "united kingdom",
        "canada",
        "australia",
        "germany",
        "europe",
        "anywhere",
        "tbd",
    }
)

_SENIORITY_PREFIXES = ("senior ", "sr ", "sr. ", "junior ", "jr ", "jr. ", "lead ", "staff ", "principal ")


def _store_get_currency(store: BaseStore | None, user_id: str) -> str | None:
    if store is None:
        return None
    item = store.get(("user_preferences", user_id), "preferences")
    if item and isinstance(item.value, dict):
        cur = item.value.get("currency")
        return str(cur).strip().upper() if cur else None
    return None


def _store_save_currency(store: BaseStore | None, user_id: str, currency: str | None) -> None:
    if store is None or not currency or not currency.strip():
        return
    store.put(("user_preferences", user_id), "preferences", {"currency": currency.strip().upper()})


def _fallback_assess_request(
    role: str,
    location: str,
    work_mode: str | None,
    default_country: str,
) -> RequestAssessment:
    norm_role = (role or "").strip().lower()
    norm_loc = (location or "").strip().lower()
    role_ambiguous = not norm_role or norm_role in _GENERIC_ROLES
    loc_ambiguous = norm_loc in _BROAD_LOCATIONS and work_mode != "remote"

    questions: list[str] = []
    if role_ambiguous:
        questions.append(
            f"What specific discipline or specialization do you need for '{role or 'this role'}'?"
        )
    if loc_ambiguous:
        questions.append(
            f"Which specific city/metro in '{location or 'your region'}' should we target, or is this remote?"
        )
    country = infer_country_code(location, default=default_country)
    return RequestAssessment(
        is_clear=not (role_ambiguous or loc_ambiguous),
        reason="Deterministic fallback assessment applied.",
        clarifying_questions=questions[:3],
        inferred_country_code=country,
    )


def _fallback_resolve_clarification(
    state: ScoutState,
    answer_str: str,
    default_country: str,
) -> ClarificationResolution:
    cleaned = answer_str.strip()
    vague_tokens = {"", "idk", "any", "anything", "skip", "whatever", "none", "n/a"}
    is_vague = cleaned.lower() in vague_tokens or len(cleaned) < 3

    role = state["role"].strip() or "Software Engineer"
    location = state["location"].strip()
    assumptions: list[str] = []

    if is_vague:
        if role.lower() in _GENERIC_ROLES or not role:
            role = "Software Engineer"
            assumptions.append("Defaulted generic role to 'Software Engineer' after vague clarification.")
        if not location:
            location = "United States"
            assumptions.append("Defaulted missing location to 'United States' after vague clarification.")
        else:
            assumptions.append(f"Retained broad location '{location}' after vague clarification.")
    else:
        assumptions.append(f"Interpreted clarification text directly: '{cleaned[:120]}'.")
        if role.lower() in _GENERIC_ROLES:
            role = f"{cleaned} {role}".strip()

    return ClarificationResolution(
        resolved_role=role,
        resolved_location=location,
        seniority=state.get("seniority"),
        work_mode=state.get("work_mode"),
        currency=None,
        country_code=infer_country_code(location, default=default_country),
        answer_was_vague=is_vague,
        assumptions_made=assumptions,
    )


def _strip_seniority(title: str) -> str:
    lowered = title.lower()
    for prefix in _SENIORITY_PREFIXES:
        if lowered.startswith(prefix):
            return title[len(prefix) :].strip()
    return title


def _widen_location_once(location: str) -> str:
    loc = (location or "").strip()
    if "," in loc:
        parts = [p.strip() for p in loc.split(",") if p.strip()]
        if len(parts) >= 2:
            return parts[-1]
    return ""


def _build_fallback_brief_draft(
    role: str,
    location: str,
    metrics: MergedMarketMetrics,
) -> BriefNarrativeDraft:
    comp = metrics.compensation
    rel = metrics.relevant_postings
    skills_list = [s.skill for s in metrics.top_skills[:6]] or ["Core domain expertise"]

    if rel == 0:
        summary = (
            f"No active postings matched '{role}' in '{location}' even after broadening the search. "
            "Treat this brief as directional only and consider widening role titles or remote eligibility."
        )
        outlook = HiringOutlook(
            rating="Hard to fill",
            one_line_reason="Zero matching postings found across initial and broadened Adzuna searches.",
        )
        salary_band = f"Insufficient salary data in {comp.currency} — benchmark externally"
    else:
        med_str = format_money(comp.median_annual, comp.currency)
        summary = (
            f"Analysed {rel} relevant postings for {role} in {location}. "
            f"Employer pay disclosure sits at {comp.disclosed_share_pct:.1f}% "
            f"(median {med_str} annual {comp.currency}), with top demand for {', '.join(skills_list[:3])}."
        )
        if rel >= 30 and comp.disclosed_share_pct >= 30:
            outlook = HiringOutlook(
                rating="Competitive",
                one_line_reason=f"{rel} active postings with multiple employers competing on disclosed pay.",
            )
        elif rel < 10:
            outlook = HiringOutlook(
                rating="Hard to fill",
                one_line_reason=f"Only {rel} matching postings found, indicating scarce local volume.",
            )
        else:
            outlook = HiringOutlook(
                rating="Favourable",
                one_line_reason=f"{rel} active postings indicate healthy market depth without extreme scarcity.",
            )
        if comp.q1_25th_annual is not None and comp.q3_75th_annual is not None:
            salary_band = (
                f"{format_money(comp.q1_25th_annual, comp.currency)} – "
                f"{format_money(comp.q3_75th_annual, comp.currency)} / year"
            )
        else:
            salary_band = f"Insufficient disclosed salary data in {comp.currency}"

    insights = [
        MarketInsight(
            category="demand",
            finding=f"Identified {rel} relevant postings ({metrics.recency.last_7_days} posted in the last 7 days).",
            confidence=enforce_confidence_level("High", "demand", rel),
            supporting_postings=rel,
            confidence_rationale=CONFIDENCE_THRESHOLDS_DESCRIPTION["demand"],
        ),
        MarketInsight(
            category="compensation",
            finding=(
                f"{comp.disclosed_count} of {rel} postings ({comp.disclosed_share_pct:.1f}%) disclosed pay; "
                f"annual median is {format_money(comp.median_annual, comp.currency)}."
            ),
            confidence=enforce_confidence_level(
                "High",
                "compensation",
                comp.disclosed_count,
                includes_predicted_only=comp.includes_predicted_in_stats,
            ),
            supporting_postings=comp.disclosed_count,
            confidence_rationale=CONFIDENCE_THRESHOLDS_DESCRIPTION["compensation"],
        ),
        MarketInsight(
            category="skills",
            finding=(
                f"Most-requested skills: {', '.join(f'{s.skill} ({s.postings})' for s in metrics.top_skills[:5])}."
                if metrics.top_skills
                else "No recurring technical skills extracted due to sparse postings."
            ),
            confidence=enforce_confidence_level("High", "skills", metrics.postings_with_skills),
            supporting_postings=metrics.postings_with_skills,
            confidence_rationale=CONFIDENCE_THRESHOLDS_DESCRIPTION["skills"],
        ),
    ]

    return BriefNarrativeDraft(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            top_skills_to_lead=skills_list,
            hiring_strategy_note=(
                "Lead job ads with top verified skills and include transparent pay bands to boost conversion."
            ),
        ),
        hiring_outlook=outlook,
    )


_ALLOWED_CHECKPOINT_TYPES = [
    ("talent_scout.schemas", "ClarificationQA"),
    ("talent_scout.schemas", "SearchPlan"),
    ("talent_scout.schemas", "JobPosting"),
    ("talent_scout.schemas", "EvidencePosting"),
    ("talent_scout.schemas", "PostingExtraction"),
    ("talent_scout.schemas", "BatchAnalysis"),
    ("talent_scout.schemas", "EmployerCount"),
    ("talent_scout.schemas", "SkillCount"),
    ("talent_scout.schemas", "RecencyBreakdown"),
    ("talent_scout.schemas", "CompensationStats"),
    ("talent_scout.schemas", "MergedMarketMetrics"),
    ("talent_scout.schemas", "MarketInsight"),
    ("talent_scout.schemas", "Recommendations"),
    ("talent_scout.schemas", "HiringOutlook"),
    ("talent_scout.schemas", "RunNotes"),
    ("talent_scout.schemas", "MarketBrief"),
]


def create_memory_checkpointer() -> MemorySaver:
    """Create a MemorySaver checkpointer explicitly allowing project Pydantic schemas."""
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_CHECKPOINT_TYPES))


def build_scout_graph(
    settings: Settings | None = None,
    llm_client: ResilientLLMClient | None = None,
    adzuna_client: AdzunaClient | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the Talent Market Scout LangGraph StateGraph."""
    cfg = settings or get_settings()
    llm = llm_client or ResilientLLMClient.from_settings(cfg)
    jobs_client = adzuna_client or AdzunaClient(
        app_id=cfg.adzuna_app_id,
        app_key=cfg.adzuna_app_key,
        base_url=cfg.adzuna_base_url,
        timeout_seconds=cfg.adzuna_timeout_seconds,
        max_retries=cfg.adzuna_max_retries,
    )
    search_tool = build_search_adzuna_tool(jobs_client)

    def intake_request(
        state: ScoutState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        role = (state.get("role") or "").strip()
        location = (state.get("location") or "").strip()
        seniority = state.get("seniority")
        work_mode = state.get("work_mode")
        explicit_currency = state.get("currency")
        user_id = (state.get("user_id") or "default_csm").strip() or "default_csm"

        stored_currency = _store_get_currency(store, user_id)
        if explicit_currency and explicit_currency.strip():
            _store_save_currency(store, user_id, explicit_currency)

        prompt = (
            f"Role: {role or '(missing)'}\n"
            f"Location: {location or '(missing)'}\n"
            f"Seniority: {seniority or 'Not specified'}\n"
            f"Work mode: {work_mode or 'Not specified'}\n"
            f"Currency: {explicit_currency or 'Not specified'}\n"
        )
        model_used = ""
        try:
            assessment, model_used, _ = llm.invoke_structured(
                RequestAssessment, ASSESS_REQUEST_SYSTEM, prompt
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Intake LLM assessment failed, using fallback: %s", exc)
            assessment = _fallback_assess_request(
                role, location, work_mode, cfg.scout_default_country
            )

        country_code = infer_country_code(location, default=assessment.inferred_country_code)
        if country_code not in SUPPORTED_ADZUNA_COUNTRIES:
            country_code = cfg.scout_default_country

        questions = [q.strip() for q in assessment.clarifying_questions if q.strip()][:3]
        is_clear = assessment.is_clear
        if not is_clear and not questions:
            questions = [
                "Could you clarify the specific role specialty and target city/remote arrangement?"
            ]

        target_currency, currency_assumptions = resolve_target_currency(
            explicit_currency, stored_currency, country_code
        )

        return {
            "role": role,
            "location": location,
            "seniority": seniority,
            "work_mode": work_mode,
            "currency": target_currency,
            "country_code": country_code,
            "user_id": user_id,
            "require_plan_approval": bool(state.get("require_plan_approval", False)),
            "is_clear": is_clear,
            "clarifying_questions": questions,
            "clarification_reason": assessment.reason,
            "clarification_qa": [],
            "clarification_done": False,
            "search_plan": None,
            "plan_approved": False,
            "retry_count": 0,
            "broadening_history": [],
            "fetch_messages": Overwrite([]),
            "tool_turn_count": 0,
            "raw_posting_count": 0,
            "postings": [],
            "total_api_count": 0,
            "fetch_warnings": [],
            "batch_analyses": Overwrite([]),
            "merged_metrics": None,
            "assumptions": currency_assumptions,
            "brief": None,
            "brief_markdown": "",
            "model_used": model_used,
        }

    def route_after_intake(state: ScoutState) -> str:
        if not state["is_clear"] and not state.get("clarification_done", False):
            return "clarify_request"
        return "plan_search"

    def clarify_request(
        state: ScoutState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        questions = state.get("clarifying_questions") or [
            "Please specify the exact role specialization and target city or remote preference."
        ]
        user_reply = interrupt(
            {
                "kind": "clarification",
                "reason": state.get("clarification_reason", "Request requires clarification."),
                "questions": questions,
                "current_request": {
                    "role": state["role"],
                    "location": state["location"],
                    "seniority": state.get("seniority"),
                    "work_mode": state.get("work_mode"),
                    "currency": state.get("currency"),
                },
            }
        )
        answer_str = (
            json.dumps(user_reply)
            if isinstance(user_reply, (dict, list))
            else str(user_reply or "").strip()
        )
        prompt = (
            f"Original role: {state['role']}\n"
            f"Original location: {state['location']}\n"
            f"Original seniority: {state.get('seniority')}\n"
            f"Original work_mode: {state.get('work_mode')}\n"
            f"Questions asked:\n" + "\n".join(f"- {q}" for q in questions) + "\n"
            f"User answer:\n{answer_str or '(empty reply)'}\n"
        )
        model_used = state.get("model_used", "")
        try:
            resolution, model_used, _ = llm.invoke_structured(
                ClarificationResolution, RESOLVE_CLARIFICATION_SYSTEM, prompt
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Clarification LLM resolution failed, using fallback: %s", exc)
            resolution = _fallback_resolve_clarification(
                state, answer_str, cfg.scout_default_country
            )

        country_code = infer_country_code(
            resolution.resolved_location, default=resolution.country_code
        )
        if country_code not in SUPPORTED_ADZUNA_COUNTRIES:
            country_code = cfg.scout_default_country

        user_id = state.get("user_id", "default_csm")
        stored_currency = _store_get_currency(store, user_id)
        updated_currency = state.get("currency")
        extra_assumptions = list(resolution.assumptions_made)

        if resolution.currency and resolution.currency.strip():
            updated_currency = resolution.currency.strip().upper()
            _store_save_currency(store, user_id, updated_currency)
        elif not stored_currency:
            updated_currency, cur_notes = resolve_target_currency(None, None, country_code)
            extra_assumptions.extend(cur_notes)

        qa_entry = ClarificationQA(
            questions=questions,
            answer=answer_str or "(no response provided)",
            assumptions=list(resolution.assumptions_made),
        )
        merged_assumptions = list(
            dict.fromkeys([*state.get("assumptions", []), *extra_assumptions])
        )
        return {
            "role": resolution.resolved_role.strip() or state["role"],
            "location": resolution.resolved_location.strip(),
            "seniority": resolution.seniority or state.get("seniority"),
            "work_mode": resolution.work_mode or state.get("work_mode"),
            "currency": updated_currency,
            "country_code": country_code,
            "is_clear": True,
            "clarification_done": True,
            "clarification_qa": [*state.get("clarification_qa", []), qa_entry],
            "assumptions": merged_assumptions,
            "model_used": model_used or state.get("model_used", ""),
        }

    def plan_search(state: ScoutState) -> dict[str, Any]:
        role_with_seniority = (
            f"{state['seniority']} {state['role']}".strip()
            if state.get("seniority")
            and state["seniority"].lower() not in state["role"].lower()
            else state["role"]
        )
        prompt = (
            f"Target role: {role_with_seniority}\n"
            f"Location: {state['location'] or '(country-wide)'}\n"
            f"Country code hint: {state['country_code']}\n"
            f"Work mode: {state.get('work_mode') or 'any'}\n"
        )
        model_used = state.get("model_used", "")
        try:
            plan, model_used, _ = llm.invoke_structured(SearchPlan, PLAN_SEARCH_SYSTEM, prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Plan search LLM failed, using deterministic plan: %s", exc)
            plan = SearchPlan(
                primary_title=state["role"],
                title_variants=[state["role"]],
                location=state["location"],
                country_code=state["country_code"],
                max_days_old=30,
                target_postings=cfg.scout_default_target_postings,
                rationale="Deterministic default search plan.",
            )

        country = plan.country_code.lower().strip()
        if country not in SUPPORTED_ADZUNA_COUNTRIES:
            country = state["country_code"]
        variants = list(dict.fromkeys([plan.primary_title, *plan.title_variants]))[:4]
        validated_plan = plan.model_copy(
            update={"country_code": country, "title_variants": variants}
        )
        return {
            "search_plan": validated_plan,
            "country_code": country,
            "retry_count": 0,
            "tool_turn_count": 0,
            "fetch_messages": Overwrite([]),
            "model_used": model_used or state.get("model_used", ""),
        }

    def route_after_plan(state: ScoutState) -> str:
        if state.get("require_plan_approval") and not state.get("plan_approved", False):
            return "approve_plan"
        return "fetch_agent"

    def approve_plan(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        decision = interrupt(
            {
                "kind": "plan_approval",
                "search_plan": plan.model_dump(),
                "message": "Approve the search plan or supply edited fields.",
            }
        )
        edits: dict[str, Any] = {}
        if isinstance(decision, dict):
            raw_edits = decision.get("edits") if "edits" in decision else decision
            if isinstance(raw_edits, dict):
                allowed = {
                    "primary_title",
                    "title_variants",
                    "location",
                    "country_code",
                    "max_days_old",
                    "target_postings",
                }
                edits = {k: v for k, v in raw_edits.items() if k in allowed and v is not None}

        updated_plan = plan.model_copy(update=edits) if edits else plan
        assumptions = list(state.get("assumptions", []))
        if edits:
            assumptions.append(f"User edited search plan before fetching: {sorted(edits.keys())}.")
        return {
            "search_plan": updated_plan,
            "country_code": updated_plan.country_code,
            "plan_approved": True,
            "assumptions": assumptions,
        }

    def fetch_agent(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        turn = state.get("tool_turn_count", 0)
        if turn >= cfg.scout_max_tool_turns:
            return {
                "fetch_messages": [
                    AIMessage(content="Reached maximum tool-calling turns for this search attempt.")
                ],
                "tool_turn_count": turn + 1,
            }

        existing_msgs = list(state.get("fetch_messages") or [])
        seed_msgs = []
        if not existing_msgs:
            plan_msg = (
                f"Active SearchPlan (retry {state['retry_count']}/{cfg.scout_max_search_retries}):\n"
                f"- primary_title: {plan.primary_title}\n"
                f"- title_variants: {plan.title_variants}\n"
                f"- where: '{plan.location}'\n"
                f"- country: '{plan.country_code}'\n"
                f"- max_days_old: {plan.max_days_old}\n"
                f"- target_postings: {plan.target_postings}\n"
                f"- postings collected so far: {len(state.get('postings', []))}\n"
            )
            seed_msgs = [
                SystemMessage(content=FETCH_AGENT_SYSTEM),
                HumanMessage(content=plan_msg),
            ]

        warnings = list(state.get("fetch_warnings", []))
        model_used = state.get("model_used", "")
        try:
            ai_msg, model_used, _ = llm.invoke_with_tools(
                [search_tool], [*seed_msgs, *existing_msgs]
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Tool-calling LLM failed ({exc}); executed planned search directly.")
            ai_msg = _synthesize_fallback_tool_call(plan, turn)

        # Guarantee at least one real tool invocation if model skipped calling tools on turn 0.
        if turn == 0 and not getattr(ai_msg, "tool_calls", None):
            warnings.append(
                "Model returned no tool calls on initial fetch turn; triggered planned search tool call."
            )
            ai_msg = _synthesize_fallback_tool_call(plan, turn)

        return {
            "fetch_messages": [*seed_msgs, ai_msg],
            "tool_turn_count": turn + 1,
            "fetch_warnings": warnings,
            "model_used": model_used or state.get("model_used", ""),
        }

    def _synthesize_fallback_tool_call(plan: SearchPlan, turn: int) -> AIMessage:
        pages = max(1, min(5, (plan.target_postings + 49) // 50))
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": plan.primary_title,
                        "where": plan.location,
                        "country": plan.country_code,
                        "max_days_old": plan.max_days_old,
                        "pages": pages,
                        "results_per_page": 50,
                    },
                    "id": f"fallback_call_{turn}",
                }
            ],
        )

    def route_fetch_tools(state: ScoutState) -> str:
        msgs = state.get("fetch_messages") or []
        if not msgs:
            return "dedupe_postings"
        last_msg = msgs[-1]
        if getattr(last_msg, "tool_calls", None) and state.get("tool_turn_count", 0) <= cfg.scout_max_tool_turns:
            return "jobs_tool_node"
        return "dedupe_postings"

    jobs_tool_node = ToolNode(
        [search_tool],
        messages_key="fetch_messages",
        handle_tool_errors=True,
    )

    def dedupe_postings(state: ScoutState) -> dict[str, Any]:
        incoming: list[JobPosting] = []
        warnings = list(state.get("fetch_warnings", []))
        max_api_count = state.get("total_api_count", 0)

        for msg in state.get("fetch_messages", []):
            if isinstance(msg, ToolMessage) and isinstance(msg.artifact, dict):
                raw_list = msg.artifact.get("postings") or []
                for item in raw_list:
                    try:
                        incoming.append(JobPosting.model_validate(item))
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Skipping malformed posting artifact item: %s", exc)
                api_cnt = int(msg.artifact.get("total_api_count") or 0)
                max_api_count = max(max_api_count, api_cnt)
                for w in msg.artifact.get("warnings") or []:
                    if w not in warnings:
                        warnings.append(w)

        merged, dupes_removed = deduplicate_postings(state.get("postings", []), incoming)
        assumptions = list(state.get("assumptions", []))
        if dupes_removed > 0:
            assumptions.append(
                f"Removed {dupes_removed} duplicate postings across pages/variants (attempt {state['retry_count'] + 1})."
            )

        return {
            "raw_posting_count": state.get("raw_posting_count", 0) + len(incoming),
            "postings": merged,
            "total_api_count": max_api_count,
            "fetch_warnings": warnings,
            "assumptions": assumptions,
        }

    def route_after_dedupe(state: ScoutState) -> str:
        if (
            len(state.get("postings", [])) < cfg.scout_min_postings
            and state.get("retry_count", 0) < cfg.scout_max_search_retries
        ):
            return "broaden_search"
        return "prepare_analysis"

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        next_retry = state.get("retry_count", 0) + 1
        found_so_far = len(state.get("postings", []))

        if next_retry == 1:
            stripped_title = _strip_seniority(plan.primary_title)
            widened_loc = _widen_location_once(plan.location)
            widened_days = max(plan.max_days_old, 60)
            new_variants = list(dict.fromkeys([stripped_title, *plan.title_variants]))[:4]
            reason = (
                f"Retry 1: Only {found_so_far} postings found; expanded window to {widened_days} days"
                + (f", widened location from '{plan.location}' to '{widened_loc or 'country-wide'}'" if widened_loc != plan.location else "")
                + (f", simplified title to '{stripped_title}'." if stripped_title != plan.primary_title else ".")
            )
            updated_plan = plan.model_copy(
                update={
                    "primary_title": stripped_title,
                    "title_variants": new_variants,
                    "location": widened_loc,
                    "max_days_old": widened_days,
                }
            )
        else:
            # Retry 2 (final retry): go country-wide with 90-day window and broad base keyword.
            tokens = re.split(r"\s+", _strip_seniority(plan.primary_title))
            broad_title = " ".join(tokens[-2:]) if len(tokens) >= 2 else plan.primary_title
            updated_plan = plan.model_copy(
                update={
                    "primary_title": broad_title,
                    "title_variants": list(dict.fromkeys([broad_title, *plan.title_variants]))[:3],
                    "location": "",
                    "max_days_old": 90,
                }
            )
            reason = (
                f"Retry 2: Only {found_so_far} postings found; widened to country-wide "
                f"({plan.country_code.upper()}) over 90 days using '{broad_title}'."
            )

        return {
            "search_plan": updated_plan,
            "retry_count": next_retry,
            "broadening_history": [*state.get("broadening_history", []), reason],
            "fetch_messages": Overwrite([]),
            "tool_turn_count": 0,
        }

    def prepare_analysis(state: ScoutState) -> dict[str, Any]:
        postings = state.get("postings", [])
        assumptions = list(state.get("assumptions", []))
        if len(postings) < cfg.scout_min_postings:
            assumptions.append(
                f"Proceeded with {len(postings)} postings after {state.get('retry_count', 0)} "
                f"broadening retries (below target minimum of {cfg.scout_min_postings})."
            )
        return {"assumptions": assumptions}

    def fan_out_batches(state: ScoutState) -> str | list[Send]:
        postings = state.get("postings", [])
        if not postings:
            return "merge_analyses"

        batch_size = max(1, cfg.scout_batch_size)
        chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
        total_batches = len(chunks)
        return [
            Send(
                "analyse_batch",
                {
                    "batch_index": idx,
                    "total_batches": total_batches,
                    "postings": chunk,
                    "role": state["role"],
                    "location": state["location"],
                    "target_currency": state.get("currency") or "USD",
                    "existing_model_used": state.get("model_used", ""),
                    "extra": {},
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    def analyse_batch(batch_state: BatchTaskState) -> dict[str, Any]:
        postings = batch_state["postings"]
        lines = [
            (f"Target role: {batch_state['role']} | Location: {batch_state['location']}\n"
            f"Batch {batch_state['batch_index'] + 1} of {batch_state['total_batches']} ({len(postings)} postings)\n")
        ]
        for p in postings:
            sal_info = (
                f"API salary={p.salary_min}-{p.salary_max} (predicted={p.salary_is_predicted})"
                if (p.salary_min or p.salary_max)
                else "API salary=None"
            )
            snippet = (p.description or "")[:450].replace("\n", " ")
            lines.append(
                f"POSTING_ID: {p.id}\n"
                f"Title: {p.title} | Company: {p.company} | Location: {p.location} | {sal_info}\n"
                f"Description: {snippet}\n"
            )
        prompt = "\n".join(lines)

        fallback_used = False
        model_used = batch_state.get("existing_model_used", "")
        try:
            parsed, model_used, used_fb = llm.invoke_structured(
                BatchExtractionOutput, BATCH_EXTRACT_SYSTEM, prompt
            )
            fallback_used = used_fb
            extractions = parsed.extractions
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Batch %d LLM extraction failed, using deterministic fallback: %s",
                batch_state["batch_index"],
                exc,
            )
            extractions = fallback_extract_batch(postings)
            fallback_used = True

        # Ensure every posting in the batch has a corresponding PostingExtraction.
        seen_ids = {ext.posting_id for ext in extractions}
        missing = [p for p in postings if p.id not in seen_ids]
        if missing:
            extractions = [*extractions, *fallback_extract_batch(missing)]

        return {
            "batch_analyses": [
                BatchAnalysis(
                    batch_index=batch_state["batch_index"],
                    posting_count=len(postings),
                    extractions=extractions,
                    model_used=model_used,
                    fallback_used=fallback_used,
                )
            ]
        }

    def merge_analyses(state: ScoutState) -> dict[str, Any]:
        target_currency = state.get("currency") or "USD"
        metrics = compute_merged_metrics(
            postings=state.get("postings", []),
            batches=state.get("batch_analyses", []),
            target_currency=target_currency,
        )
        assumptions = list(state.get("assumptions", []))
        for fx_note in metrics.compensation.fx_assumptions:
            if fx_note not in assumptions:
                assumptions.append(fx_note)

        models_seen = [
            b.model_used for b in state.get("batch_analyses", []) if b.model_used
        ]
        model_used = models_seen[0] if models_seen else state.get("model_used", "")
        return {
            "merged_metrics": metrics,
            "assumptions": assumptions,
            "model_used": model_used,
        }

    def write_brief(state: ScoutState) -> dict[str, Any]:
        metrics = state["merged_metrics"]
        assert metrics is not None
        comp = metrics.compensation
        role = state["role"]
        location = state["location"] or f"National ({state['country_code'].upper()})"
        target_currency = state.get("currency") or comp.currency

        model_used = state.get("model_used", "")
        if metrics.relevant_postings == 0:
            draft = _build_fallback_brief_draft(role, location, metrics)
        else:
            brief_prompt = (
                f"Hiring request: {role} in {location}\n"
                f"Seniority: {state.get('seniority') or 'Not specified'} | "
                f"Work mode: {state.get('work_mode') or 'Any'} | Currency: {target_currency}\n"
                f"Broadening history: {state.get('broadening_history', [])}\n"
                f"Assumptions: {state.get('assumptions', [])}\n"
                f"Confidence thresholds: {json.dumps(CONFIDENCE_THRESHOLDS_DESCRIPTION)}\n\n"
                f"MergedMarketMetrics JSON:\n{metrics.model_dump_json(indent=2)}\n"
            )
            try:
                draft, used_m, _ = llm.invoke_structured(
                    BriefNarrativeDraft, SYNTHESIZE_BRIEF_SYSTEM, brief_prompt
                )
                model_used = used_m or model_used
            except Exception as exc:  # noqa: BLE001
                logger.warning("Brief synthesis LLM failed, using fallback draft: %s", exc)
                draft = _build_fallback_brief_draft(role, location, metrics)

        # Enforce objective, distinct evidence counts & confidence thresholds per category.
        validated_insights: list[MarketInsight] = []
        for ins in draft.insights:
            if ins.category == "compensation":
                support = comp.disclosed_count
            elif ins.category == "skills":
                support = metrics.postings_with_skills
            elif ins.category == "market_dynamics":
                finding_low = ins.finding.lower()
                if "7 day" in finding_low or "seven day" in finding_low or "last 7" in finding_low:
                    support = metrics.recency.last_7_days
                else:
                    support = min(
                        ins.supporting_postings or metrics.recency.last_7_days,
                        metrics.relevant_postings,
                    )
            else:
                support = metrics.relevant_postings
            exact_tier = compute_confidence_level(
                ins.category,
                support,
                includes_predicted_only=(
                    ins.category == "compensation" and comp.includes_predicted_in_stats
                ),
            )
            rationale = ins.confidence_rationale.strip()
            has_scratchpad = any(
                marker in rationale.lower()
                for marker in ("but wait", "let's check", "let us check", "correct confidence")
            )
            if exact_tier != ins.confidence or has_scratchpad or not rationale:
                threshold_key = (
                    ins.category
                    if ins.category in CONFIDENCE_THRESHOLDS_DESCRIPTION
                    else "demand"
                )
                rationale = (
                    f"{exact_tier} confidence based on {support} supporting postings "
                    f"({CONFIDENCE_THRESHOLDS_DESCRIPTION[threshold_key]})."
                )
            validated_insights.append(
                ins.model_copy(
                    update={
                        "confidence": exact_tier,
                        "supporting_postings": support,
                        "confidence_rationale": rationale,
                    }
                )
            )

        source_postings = build_evidence_postings(
            postings=state.get("postings", []),
            batches=state.get("batch_analyses", []),
            target_currency=target_currency,
        )
        all_assumptions = list(
            dict.fromkeys(
                [
                    *state.get("assumptions", []),
                    "Hiring outlook is a demand-side assessment inferred from job postings and recency; candidate supply is not directly measured.",
                ]
            )
        )

        run_notes = RunNotes(
            questions_asked=list(state.get("clarification_qa", [])),
            postings_fetched_raw=state.get("raw_posting_count", 0),
            postings_deduplicated=len(state.get("postings", [])),
            postings_analysed=metrics.relevant_postings,
            search_retries_used=state.get("retry_count", 0),
            broadening_steps=list(state.get("broadening_history", [])),
            assumptions=all_assumptions,
            warnings=list(dict.fromkeys(state.get("fetch_warnings", []))),
            confidence_thresholds=CONFIDENCE_THRESHOLDS_DESCRIPTION,
            model_used=model_used,
        )

        brief = MarketBrief(
            role=role,
            location=location,
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            currency=target_currency,
            summary=draft.summary,
            insights=validated_insights,
            recommendations=draft.recommendations,
            hiring_outlook=draft.hiring_outlook,
            metrics=metrics,
            run_notes=run_notes,
            source_postings=source_postings,
        )
        markdown = render_brief_markdown(brief)
        return {
            "brief": brief,
            "brief_markdown": markdown,
            "model_used": model_used,
        }

    builder = StateGraph(ScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_agent", fetch_agent)
    builder.add_node("jobs_tool_node", jobs_tool_node)
    builder.add_node("dedupe_postings", dedupe_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("prepare_analysis", prepare_analysis)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_analyses", merge_analyses)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"clarify_request": "clarify_request", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_request", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_agent": "fetch_agent"},
    )
    builder.add_edge("approve_plan", "fetch_agent")
    builder.add_conditional_edges(
        "fetch_agent",
        route_fetch_tools,
        {"jobs_tool_node": "jobs_tool_node", "dedupe_postings": "dedupe_postings"},
    )
    builder.add_edge("jobs_tool_node", "fetch_agent")
    builder.add_conditional_edges(
        "dedupe_postings",
        route_after_dedupe,
        {"broaden_search": "broaden_search", "prepare_analysis": "prepare_analysis"},
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_conditional_edges(
        "prepare_analysis",
        fan_out_batches,
        ["analyse_batch", "merge_analyses"],
    )
    builder.add_edge("analyse_batch", "merge_analyses")
    builder.add_edge("merge_analyses", "write_brief")
    builder.add_edge("write_brief", END)

    active_checkpointer = (
        checkpointer if checkpointer is not None else create_memory_checkpointer()
    )
    active_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=active_checkpointer, store=active_store)
