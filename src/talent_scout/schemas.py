"""Typed schemas for LangGraph state, tool outputs, analysis, and final brief."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly"]


class HiringRequestInput(BaseModel):
    """Validated user input to start a Talent Market Scout run."""

    role: str = Field(..., min_length=1, description="Target job role or title")
    location: str = Field(default="", description="Target city, state, country, or remote scope")
    seniority: str | None = Field(default=None, description="Optional seniority level")
    work_mode: WorkMode | None = Field(default=None, description="Optional work arrangement")
    currency: str | None = Field(
        default=None,
        description="Optional preferred reporting currency (e.g. USD, INR, GBP, EUR)",
    )
    user_id: str = Field(
        default="default_csm",
        description="User identifier for LangGraph Store long-term preferences",
    )
    require_plan_approval: bool = Field(
        default=False,
        description="Whether to pause for human approval/edits of the search plan before fetching",
    )


class RequestAssessment(BaseModel):
    """Structured LLM assessment of whether the hiring request needs clarification."""

    is_clear: bool = Field(
        description=(
            "True if role and location are specific enough to run an accurate job market search. "
            "False if the role is overly broad (e.g. 'Engineer') or location is ambiguous/too broad "
            "(e.g. 'Texas' without city/remote context, or missing location)."
        )
    )
    reason: str = Field(description="Concise explanation of why the request is clear or ambiguous")
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if clear",
    )
    inferred_country_code: str = Field(
        default="us",
        description="Best-matching Adzuna 2-letter country code (e.g. us, in, gb, ca, au, de)",
    )


class ClarificationResolution(BaseModel):
    """Structured interpretation of the user's answers to clarifying questions."""

    resolved_role: str = Field(description="Refined job role/title based on user answers")
    resolved_location: str = Field(description="Refined location string based on user answers")
    seniority: str | None = Field(default=None, description="Extracted or preserved seniority")
    work_mode: WorkMode | None = Field(default=None, description="Extracted or preserved work mode")
    currency: str | None = Field(default=None, description="Explicit currency if user stated one")
    country_code: str = Field(default="us", description="Adzuna 2-letter country code")
    answer_was_vague: bool = Field(
        default=False,
        description="True if the user gave an ambiguous/minimal answer requiring explicit defaults",
    )
    assumptions_made: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions adopted when resolving partial or vague answers",
    )


class ClarificationQA(BaseModel):
    """Record of clarifying questions asked and the user's answer."""

    questions: list[str]
    answer: str
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Structured search plan drafted prior to calling the jobs API."""

    primary_title: str = Field(description="Primary job search query title")
    title_variants: list[str] = Field(
        default_factory=list,
        min_length=1,
        max_length=4,
        description="1 to 4 search title variants to cover common job title phrasing",
    )
    location: str = Field(default="", description="Adzuna 'where' location filter")
    country_code: str = Field(default="us", description="Adzuna 2-letter country code")
    max_days_old: int = Field(default=30, ge=1, le=365, description="Posting recency window in days")
    target_postings: int = Field(
        default=50,
        ge=10,
        le=300,
        description="Target number of postings to fetch across tool calls",
    )
    rationale: str = Field(description="Brief justification of title variants, geography, and window")


class JobPosting(BaseModel):
    """Normalized representation of a job posting returned by Adzuna."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    category: str | None = None
    description: str = ""
    redirect_url: str | None = None
    country_code: str = "us"
    source_query: str = ""


class PostingExtraction(BaseModel):
    """Per-posting LLM extraction produced inside each parallel batch."""

    posting_id: str
    is_relevant: bool = Field(
        default=True,
        description="False only if the posting is clearly for a different occupation/domain",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical, domain, or tool skills requested in the posting",
    )
    text_salary_min: float | None = Field(
        default=None,
        description="Explicit numeric salary/rate mentioned in the description text, if any",
    )
    text_salary_max: float | None = Field(
        default=None,
        description="Upper bound of explicit salary/rate mentioned in description text, if any",
    )
    text_salary_currency: str | None = Field(
        default=None,
        description="3-letter ISO currency code for description salary (e.g. USD, INR, GBP)",
    )
    text_salary_period: SalaryPeriod | None = Field(
        default=None,
        description="Pay period of description salary (annual, monthly, weekly, daily, hourly)",
    )


class BatchExtractionOutput(BaseModel):
    """Structured LLM output for a single batch of job postings."""

    extractions: list[PostingExtraction]


class BatchAnalysis(BaseModel):
    """Stored batch analysis artifact aggregated via LangGraph reducer."""

    batch_index: int
    posting_count: int
    extractions: list[PostingExtraction]
    model_used: str = ""
    fallback_used: bool = False


class EmployerCount(BaseModel):
    """Hiring employer frequency summary."""

    company: str
    postings: int


class SkillCount(BaseModel):
    """Canonicalized skill frequency across relevant postings."""

    skill: str
    postings: int
    share_pct: float


class RecencyBreakdown(BaseModel):
    """Posting age distribution."""

    last_7_days: int = 0
    days_8_to_14: int = 0
    days_15_to_30: int = 0
    older_than_30_days: int = 0
    unknown_date: int = 0


class CompensationStats(BaseModel):
    """Normalized annual compensation statistics in one target currency."""

    currency: str
    period: Literal["annual"] = "annual"
    total_relevant_postings: int
    disclosed_count: int
    disclosed_share_pct: float
    predicted_only_count: int
    missing_count: int
    min_annual: float | None = None
    q1_25th_annual: float | None = None
    median_annual: float | None = None
    q3_75th_annual: float | None = None
    max_annual: float | None = None
    includes_predicted_in_stats: bool = False
    fx_assumptions: list[str] = Field(default_factory=list)


class MergedMarketMetrics(BaseModel):
    """Deterministic + LLM-merged market metrics computed across all batches."""

    total_fetched_deduped: int
    relevant_postings: int
    filtered_irrelevant: int
    postings_with_skills: int = 0
    recency: RecencyBreakdown
    top_employers: list[EmployerCount]
    compensation: CompensationStats
    top_skills: list[SkillCount]


class MarketInsight(BaseModel):
    """Single evidence-backed finding with confidence tag and posting count."""

    category: Literal["demand", "compensation", "skills", "market_dynamics"]
    finding: str = Field(description="Specific insight citing concrete figures from the data")
    confidence: ConfidenceLevel
    supporting_postings: int = Field(ge=0, description="Number of postings backing this insight")
    confidence_rationale: str = Field(
        description="Brief justification referencing the confidence threshold"
    )


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the CSM to share with the client."""

    suggested_job_title: str
    salary_band: str = Field(
        description="Recommended target annual salary band in the output currency, or caveat if unpriced"
    )
    top_skills_to_lead: list[str] = Field(min_length=1, max_length=8)
    hiring_strategy_note: str


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment (exactly one per brief)."""

    rating: HiringOutlookRating
    one_line_reason: str
    methodology_note: str = Field(
        default=(
            "Demand-side assessment inferred from active posting volume, recency, and employer "
            "spread; does not directly measure candidate supply or applicant pool depth."
        )
    )


class BriefNarrativeDraft(BaseModel):
    """Structured LLM output for generating the final market brief narrative."""

    summary: str = Field(
        description="2 to 3 concise, evidence-grounded sentences summarizing the market"
    )
    insights: list[MarketInsight] = Field(min_length=3, max_length=6)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


class RunNotes(BaseModel):
    """Audit trail of the agent run for transparency."""

    questions_asked: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched_raw: int = 0
    postings_deduplicated: int = 0
    postings_analysed: int = 0
    search_retries_used: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence_thresholds: dict[str, str] = Field(default_factory=dict)
    model_used: str = ""


class EvidencePosting(BaseModel):
    """Traceable source job posting backing the brief's metrics."""

    posting_id: str
    title: str
    employer: str
    location: str
    posted_at: str | None = None
    salary_display: str
    salary_status: Literal["disclosed", "predicted", "undisclosed"]
    raw_salary_min: float | None = None
    raw_salary_max: float | None = None
    raw_salary_currency: str | None = None
    normalized_annual_min: float | None = None
    normalized_annual_max: float | None = None
    normalized_currency: str = "USD"
    redirect_url: str | None = None
    extracted_skills: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete structured Talent Market Brief deliverable."""

    role: str
    location: str
    seniority: str | None = None
    work_mode: WorkMode | None = None
    currency: str
    summary: str
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MergedMarketMetrics
    run_notes: RunNotes
    source_postings: list[EvidencePosting] = Field(default_factory=list)


class ScoutState(TypedDict):
    """Typed LangGraph state schema for the Talent Market Scout Agent."""

    # Request inputs
    role: str
    location: str
    seniority: str | None
    work_mode: WorkMode | None
    currency: str | None
    country_code: str
    user_id: str
    require_plan_approval: bool

    # Step 2: Ambiguity & HITL clarification
    is_clear: bool
    clarifying_questions: list[str]
    clarification_reason: str
    clarification_qa: list[ClarificationQA]
    clarification_done: bool

    # Step 3: Search planning, tool calling & retry loop
    search_plan: SearchPlan | None
    plan_approved: bool
    retry_count: int
    broadening_history: list[str]
    fetch_messages: Annotated[list[AnyMessage], add_messages]
    tool_turn_count: int

    # Collected postings & telemetry
    raw_posting_count: int
    postings: list[JobPosting]
    total_api_count: int
    fetch_warnings: list[str]

    # Step 4: Parallel batch analysis via LangGraph Send API
    batch_analyses: Annotated[list[BatchAnalysis], operator.add]
    merged_metrics: MergedMarketMetrics | None

    # Step 5: Audit trail & structured final brief
    assumptions: list[str]
    brief: MarketBrief | None
    brief_markdown: str
    model_used: str


class BatchTaskState(TypedDict):
    """Sub-state dispatched to each parallel `analyse_batch` node via Send()."""

    batch_index: int
    total_batches: int
    postings: list[JobPosting]
    role: str
    location: str
    target_currency: str
    existing_model_used: str
    extra: dict[str, Any]
