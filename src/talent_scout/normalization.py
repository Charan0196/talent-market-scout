"""Deterministic normalization, deduplication, currency conversion, and metrics computation."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import UTC, datetime

from talent_scout.schemas import (
    BatchAnalysis,
    CompensationStats,
    ConfidenceLevel,
    EmployerCount,
    EvidencePosting,
    JobPosting,
    MergedMarketMetrics,
    PostingExtraction,
    RecencyBreakdown,
    SalaryPeriod,
    SkillCount,
)

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "es": "EUR",
    "it": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "ch": "CHF",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "mx": "MXN",
}

# Approximate reference FX rates to 1 USD for cross-market salary normalization.
# Always surfaced in RunNotes.assumptions when conversion occurs.
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CHF": 1.13,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
    "NZD": 0.59,
    "INR": 1.0 / 84.0,
    "PLN": 0.25,
    "BRL": 0.17,
    "ZAR": 0.055,
    "MXN": 0.05,
}

CONFIDENCE_THRESHOLDS_DESCRIPTION: dict[str, str] = {
    "demand": (
        "High >= 30 relevant postings; Medium 10-29 relevant postings; Low < 10 relevant postings."
    ),
    "skills": (
        "High >= 30 postings with extracted skills; Medium 10-29 postings with extracted skills; "
        "Low < 10 postings with extracted skills."
    ),
    "compensation": (
        "High >= 15 employer-disclosed salaries; Medium 5-14 employer-disclosed salaries; "
        "Low < 5 disclosed salaries or predicted-only estimates."
    ),
    "market_dynamics": (
        "High >= 30 postings supporting the cited activity slice (e.g., last 7 days); "
        "Medium 10-29 postings; Low < 10 postings."
    ),
}

_COUNTRY_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (
        (
            "bangalore",
            "bengaluru",
            "mumbai",
            "delhi",
            "ncr",
            "gurgaon",
            "gurugram",
            "noida",
            "hyderabad",
            "pune",
            "chennai",
            "kolkata",
            "india",
            "karnataka",
            "maharashtra",
        ),
        "in",
    ),
    (
        (
            "london",
            "manchester",
            "birmingham",
            "edinburgh",
            "bristol",
            "leeds",
            "glasgow",
            "uk",
            "u.k.",
            "united kingdom",
            "england",
            "scotland",
        ),
        "gb",
    ),
    (
        (
            "toronto",
            "vancouver",
            "montreal",
            "ottawa",
            "calgary",
            "canada",
            "ontario",
            "british columbia",
        ),
        "ca",
    ),
    (("sydney", "melbourne", "brisbane", "perth", "australia"), "au"),
    (("berlin", "munich", "frankfurt", "hamburg", "germany"), "de"),
    (("paris", "lyon", "france"), "fr"),
    (("amsterdam", "rotterdam", "netherlands"), "nl"),
    (("singapore",), "sg"),
    (("zurich", "geneva", "switzerland"), "ch"),
    (("auckland", "wellington", "new zealand"), "nz"),
    (
        (
            "usa",
            "u.s.",
            "united states",
            "texas",
            "austin",
            "dallas",
            "houston",
            "california",
            "san francisco",
            "new york",
            "nyc",
            "seattle",
            "chicago",
            "boston",
            "atlanta",
            "denver",
            "boise",
            "idaho",
            "florida",
            "miami",
            "washington",
            "tx",
            "ca",
            "ny",
            "wa",
        ),
        "us",
    ),
]

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "sql": "SQL",
    "t-sql": "T-SQL",
    "tsql": "T-SQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "python": "Python",
    "python3": "Python",
    "py": "Python",
    "r": "R",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "google sheets": "Google Sheets",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "nlp": "NLP",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "looker": "Looker",
    "git": "Git",
    "github": "GitHub",
    "linux": "Linux",
    "java": "Java",
    "golang": "Go",
    "go": "Go",
    "rust": "Rust",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "terraform": "Terraform",
    "etl": "ETL",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "langgraph": "LangGraph",
    "langchain": "LangChain",
}

_FALLBACK_SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SQL", re.compile(r"\bsql\b", re.IGNORECASE)),
    ("Python", re.compile(r"\bpython\b", re.IGNORECASE)),
    ("Excel", re.compile(r"\b(?:ms\s+)?excel\b", re.IGNORECASE)),
    ("Power BI", re.compile(r"\bpower\s*bi\b", re.IGNORECASE)),
    ("Tableau", re.compile(r"\btableau\b", re.IGNORECASE)),
    ("PostgreSQL", re.compile(r"\bpostgres(?:ql)?\b", re.IGNORECASE)),
    ("MySQL", re.compile(r"\bmysql\b", re.IGNORECASE)),
    ("AWS", re.compile(r"\baws\b|\bamazon web services\b", re.IGNORECASE)),
    ("Azure", re.compile(r"\bazure\b", re.IGNORECASE)),
    ("GCP", re.compile(r"\bgcp\b|\bgoogle cloud\b", re.IGNORECASE)),
    ("Snowflake", re.compile(r"\bsnowflake\b", re.IGNORECASE)),
    ("BigQuery", re.compile(r"\bbigquery\b", re.IGNORECASE)),
    ("Looker", re.compile(r"\blooker\b", re.IGNORECASE)),
    ("R", re.compile(r"\bR\b(?:\s+programming|\s+studio|,|\s*/\s*python)")),
    ("ETL", re.compile(r"\betl\b", re.IGNORECASE)),
    ("Machine Learning", re.compile(r"\bmachine learning\b", re.IGNORECASE)),
    ("Statistics", re.compile(r"\bstatistics\b|\bstatistical\b", re.IGNORECASE)),
    ("Docker", re.compile(r"\bdocker\b", re.IGNORECASE)),
    ("Kubernetes", re.compile(r"\bkubernetes\b|\bk8s\b", re.IGNORECASE)),
    ("JavaScript", re.compile(r"\bjavascript\b", re.IGNORECASE)),
    ("TypeScript", re.compile(r"\btypescript\b", re.IGNORECASE)),
    ("Java", re.compile(r"\bjava\b", re.IGNORECASE)),
    ("Go", re.compile(r"\bgolang\b", re.IGNORECASE)),
    ("Rust", re.compile(r"\brust\b", re.IGNORECASE)),
    ("React", re.compile(r"\breact(?:\.?js)?\b", re.IGNORECASE)),
    ("Git", re.compile(r"\bgit\b", re.IGNORECASE)),
]

_PERIOD_MULTIPLIER: dict[SalaryPeriod, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "weekly": 52.0,
    "daily": 260.0,
    "hourly": 2080.0,
}


def infer_country_code(location: str, default: str = "us") -> str:
    """Infer a 2-letter Adzuna country code from a free-text location."""
    text = (location or "").strip().lower()
    if not text:
        return default
    tokens = set(re.split(r"[\s,;/]+", text))
    for keywords, code in _COUNTRY_KEYWORDS:
        for kw in keywords:
            if " " in kw or "." in kw:
                if kw in text:
                    return code
            elif kw in tokens or re.search(rf"\b{re.escape(kw)}\b", text):
                return code
    return default


def resolve_target_currency(
    explicit_currency: str | None,
    stored_currency: str | None,
    country_code: str,
) -> tuple[str, list[str]]:
    """Resolve the reporting currency in priority order: explicit > stored > local market."""
    assumptions: list[str] = []
    if explicit_currency and explicit_currency.strip():
        return explicit_currency.strip().upper(), assumptions

    if stored_currency and stored_currency.strip():
        chosen = stored_currency.strip().upper()
        assumptions.append(
            f"Applied preferred currency '{chosen}' recalled from LangGraph Store memory."
        )
        return chosen, assumptions

    local_currency = COUNTRY_DEFAULT_CURRENCY.get(country_code.lower(), "USD")
    assumptions.append(
        f"Defaulted reporting currency to '{local_currency}' based on market '{country_code.lower()}'."
    )
    return local_currency, assumptions


def annualize_salary(
    amount: float | None,
    period: SalaryPeriod | None,
    currency: str,
) -> tuple[float | None, bool]:
    """Normalize a raw salary figure to an annual figure; returns (amount, period_inferred)."""
    if amount is None or not math.isfinite(amount) or amount <= 0:
        return None, False

    if period is not None:
        return round(amount * _PERIOD_MULTIPLIER[period], 2), False

    # Infer hourly rates when Adzuna/text omits period for clearly sub-300 Western wages.
    cur = currency.upper()
    if cur in {"USD", "GBP", "EUR", "CAD", "AUD", "SGD", "CHF", "NZD"} and 5.0 <= amount <= 300.0:
        return round(amount * 2080.0, 2), True

    # Guard against implausibly tiny annual figures (e.g. stray numbers like 10 or 50 in INR).
    if cur == "INR" and amount < 1000.0:
        return None, False
    if cur != "INR" and amount < 1000.0:
        return None, False

    return round(float(amount), 2), False


def convert_currency(
    amount: float | None,
    from_currency: str,
    to_currency: str,
) -> tuple[float | None, str | None]:
    """Convert an annual amount using documented static FX rates."""
    if amount is None or not math.isfinite(amount) or amount <= 0:
        return None, None

    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return round(amount, 2), None

    src_usd = USD_PER_UNIT.get(src)
    dst_usd = USD_PER_UNIT.get(dst)
    if src_usd is None or dst_usd is None:
        return None, f"Skipped conversion for unsupported currency pair {src}->{dst}."

    converted = round((amount * src_usd) / dst_usd, 2)
    rate = round(src_usd / dst_usd, 4)
    note = f"Converted {src} to {dst} using static reference rate 1 {src} = {rate} {dst}."
    return converted, note


def _normalize_text_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def deduplicate_postings(
    existing: list[JobPosting],
    incoming: list[JobPosting],
) -> tuple[list[JobPosting], int]:
    """Merge new postings into existing ones while removing ID and cross-publisher duplicates."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    result: list[JobPosting] = []
    duplicates_removed = 0

    def _register(posting: JobPosting) -> bool:
        pid = posting.id.strip()
        if pid and pid in seen_ids:
            return False

        title_k = _normalize_text_key(posting.title)
        company_k = _normalize_text_key(posting.company)
        loc_k = _normalize_text_key(posting.location)
        has_named_company = bool(company_k and company_k not in {"unknown", "confidential"})
        fingerprint = (title_k, company_k, loc_k)
        if has_named_company and fingerprint in seen_fingerprints:
            return False

        if pid:
            seen_ids.add(pid)
        if has_named_company:
            seen_fingerprints.add(fingerprint)
        return True

    for item in existing:
        if _register(item):
            result.append(item)

    for item in incoming:
        if _register(item):
            result.append(item)
        else:
            duplicates_removed += 1

    return result, duplicates_removed


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize skill spelling variants (e.g. 'Postgres' and 'PostgreSQL' -> 'PostgreSQL')."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned.title() if cleaned.islower() else cleaned


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (len(sorted_vals) - 1) * pct
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(sorted_vals[low], 2)
    frac = idx - low
    val = sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac
    return round(val, 2)


def _parse_created_datetime(created: str | None) -> datetime | None:
    if not created:
        return None
    try:
        normalized = created.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except ValueError:
        return None


def _resolve_posting_pay(
    posting: JobPosting,
    ext: PostingExtraction | None,
    target_currency: str,
) -> tuple[str, float | None, float | None, float | None, float | None, str | None, list[str]]:
    """Resolve normalized annual pay and preserve original raw salary values for auditing.

    Returns (status, low_converted, high_converted, raw_min, raw_max, raw_currency, assumptions).
    """
    notes: list[str] = []
    src_currency = COUNTRY_DEFAULT_CURRENCY.get(posting.country_code.lower(), "USD")
    api_min = posting.salary_min
    api_max = posting.salary_max
    has_api_salary = (api_min is not None and math.isfinite(api_min) and api_min > 0) or (
        api_max is not None and math.isfinite(api_max) and api_max > 0
    )

    def _convert_pair(
        low_raw: float | None,
        high_raw: float | None,
        period: SalaryPeriod | None,
        cur: str,
        hourly_note: str,
    ) -> tuple[float | None, float | None]:
        low_ann, low_inf = annualize_salary(low_raw, period, cur)
        high_ann, high_inf = annualize_salary(high_raw, period, cur)
        low_conv, fx1 = convert_currency(low_ann, cur, target_currency)
        high_conv, fx2 = convert_currency(high_ann, cur, target_currency)
        if low_inf or high_inf or period == "hourly":
            notes.append(hourly_note)
        for fx in (fx1, fx2):
            if fx:
                notes.append(fx)
        return low_conv, high_conv

    if has_api_salary and not posting.salary_is_predicted:
        low_raw = api_min if (api_min and api_min > 0) else api_max
        high_raw = api_max if (api_max and api_max > 0) else api_min
        low_conv, high_conv = _convert_pair(
            low_raw,
            high_raw,
            None,
            src_currency,
            "Annualized sub-300 salary values assuming 2,080 hours/year.",
        )
        if low_conv is not None and high_conv is not None:
            return (
                "disclosed",
                min(low_conv, high_conv),
                max(low_conv, high_conv),
                low_raw,
                high_raw,
                src_currency,
                notes,
            )

    if ext and (ext.text_salary_min or ext.text_salary_max):
        t_cur = (ext.text_salary_currency or src_currency).upper()
        low_raw = ext.text_salary_min or ext.text_salary_max
        high_raw = ext.text_salary_max or ext.text_salary_min
        low_conv, high_conv = _convert_pair(
            low_raw,
            high_raw,
            ext.text_salary_period,
            t_cur,
            "Annualized hourly/periodic text-extracted compensation to annual equivalent.",
        )
        if low_conv is not None and high_conv is not None:
            return (
                "disclosed",
                min(low_conv, high_conv),
                max(low_conv, high_conv),
                low_raw,
                high_raw,
                t_cur,
                notes,
            )

    if has_api_salary and posting.salary_is_predicted:
        low_raw = api_min if (api_min and api_min > 0) else api_max
        high_raw = api_max if (api_max and api_max > 0) else api_min
        low_conv, high_conv = _convert_pair(
            low_raw,
            high_raw,
            None,
            src_currency,
            "Annualized sub-300 salary values assuming 2,080 hours/year.",
        )
        if low_conv is not None and high_conv is not None:
            return (
                "predicted",
                min(low_conv, high_conv),
                max(low_conv, high_conv),
                low_raw,
                high_raw,
                src_currency,
                notes,
            )

    return "undisclosed", None, None, None, None, None, notes


def compute_merged_metrics(
    postings: list[JobPosting],
    batches: list[BatchAnalysis],
    target_currency: str,
    reference_now: datetime | None = None,
) -> MergedMarketMetrics:
    """Aggregate parallel batch extractions and postings into exact metrics."""
    now = reference_now or datetime.now(UTC)
    extraction_by_id: dict[str, PostingExtraction] = {}
    for batch in batches:
        for ext in batch.extractions:
            extraction_by_id[ext.posting_id] = ext

    relevant_postings: list[JobPosting] = []
    filtered_irrelevant = 0
    for posting in postings:
        ext = extraction_by_id.get(posting.id)
        if ext is not None and not ext.is_relevant:
            filtered_irrelevant += 1
        else:
            relevant_postings.append(posting)

    recency = RecencyBreakdown()
    employer_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()
    postings_with_skills = 0
    disclosed_midpoints: list[float] = []
    predicted_midpoints: list[float] = []
    disclosed_bounds: list[float] = []
    predicted_bounds: list[float] = []
    disclosed_count = 0
    predicted_only_count = 0
    missing_count = 0
    fx_assumptions_set: set[str] = set()

    for posting in relevant_postings:
        dt = _parse_created_datetime(posting.created)
        if dt is None:
            recency.unknown_date += 1
        else:
            age_days = max(0, (now - dt).days)
            if age_days <= 7:
                recency.last_7_days += 1
            elif age_days <= 14:
                recency.days_8_to_14 += 1
            elif age_days <= 30:
                recency.days_15_to_30 += 1
            else:
                recency.older_than_30_days += 1

        company = (posting.company or "").strip()
        if company and company.lower() not in {"unknown", "confidential", "n/a"}:
            employer_counter[company] += 1

        ext = extraction_by_id.get(posting.id)
        if ext and ext.skills:
            # Count each canonicalized skill AT MOST ONCE per posting.
            unique_skills = {
                canonical for s in ext.skills if (canonical := canonicalize_skill(s))
            }
            if unique_skills:
                postings_with_skills += 1
            for skill in unique_skills:
                skill_counter[skill] += 1

        pay_status, low_conv, high_conv, _, _, _, pay_notes = _resolve_posting_pay(
            posting, ext, target_currency
        )
        fx_assumptions_set.update(pay_notes)
        if pay_status == "disclosed" and low_conv is not None and high_conv is not None:
            disclosed_midpoints.append(round((low_conv + high_conv) / 2.0, 2))
            disclosed_bounds.extend([low_conv, high_conv])
            disclosed_count += 1
        elif pay_status == "predicted" and low_conv is not None and high_conv is not None:
            predicted_midpoints.append(round((low_conv + high_conv) / 2.0, 2))
            predicted_bounds.extend([low_conv, high_conv])
            predicted_only_count += 1
        else:
            missing_count += 1

    total_rel = len(relevant_postings)
    disclosed_share_pct = round((disclosed_count / total_rel) * 100.0, 1) if total_rel else 0.0

    # Compute compensation stats from disclosed salaries when available; only fall back to
    # Adzuna predicted estimates if zero disclosed salaries exist (and mark clearly).
    includes_predicted = False
    active_mids = sorted(disclosed_midpoints)
    active_bounds = sorted(disclosed_bounds)
    if not active_mids and predicted_midpoints:
        active_mids = sorted(predicted_midpoints)
        active_bounds = sorted(predicted_bounds)
        includes_predicted = True
        fx_assumptions_set.add(
            "No employer-disclosed pay found; compensation percentiles reflect Adzuna ML estimates."
        )

    compensation = CompensationStats(
        currency=target_currency.upper(),
        total_relevant_postings=total_rel,
        disclosed_count=disclosed_count,
        disclosed_share_pct=disclosed_share_pct,
        predicted_only_count=predicted_only_count,
        missing_count=missing_count,
        min_annual=round(active_bounds[0], 2) if active_bounds else None,
        q1_25th_annual=_percentile(active_mids, 0.25),
        median_annual=_percentile(active_mids, 0.50),
        q3_75th_annual=_percentile(active_mids, 0.75),
        max_annual=round(active_bounds[-1], 2) if active_bounds else None,
        includes_predicted_in_stats=includes_predicted,
        fx_assumptions=sorted(fx_assumptions_set),
    )

    top_employers = [
        EmployerCount(company=comp, postings=cnt)
        for comp, cnt in employer_counter.most_common(8)
    ]

    top_skills = [
        SkillCount(
            skill=skill,
            postings=cnt,
            share_pct=round((cnt / total_rel) * 100.0, 1) if total_rel else 0.0,
        )
        for skill, cnt in skill_counter.most_common(15)
    ]

    return MergedMarketMetrics(
        total_fetched_deduped=len(postings),
        relevant_postings=total_rel,
        filtered_irrelevant=filtered_irrelevant,
        postings_with_skills=postings_with_skills,
        recency=recency,
        top_employers=top_employers,
        compensation=compensation,
        top_skills=top_skills,
    )


def _format_evidence_salary(
    status: str,
    low: float | None,
    high: float | None,
    currency: str,
    raw_min: float | None = None,
    raw_max: float | None = None,
    raw_currency: str | None = None,
) -> str:
    if status == "undisclosed" or low is None or high is None:
        return "Not disclosed"
    cur = currency.upper()
    tag = "disclosed" if status == "disclosed" else "Adzuna predicted"
    if round(low) == round(high):
        norm_part = f"{cur} {round(low):,} / year ({tag})"
    else:
        norm_part = f"{cur} {round(low):,} – {round(high):,} / year ({tag})"
    if raw_currency and raw_currency.upper() != cur and raw_min is not None and raw_max is not None:
        r_cur = raw_currency.upper()
        if round(raw_min) == round(raw_max):
            return f"{norm_part} [orig: {r_cur} {round(raw_min):,}]"
        return f"{norm_part} [orig: {r_cur} {round(raw_min):,}–{round(raw_max):,}]"
    return norm_part


def build_evidence_postings(
    postings: list[JobPosting],
    batches: list[BatchAnalysis],
    target_currency: str,
) -> list[EvidencePosting]:
    """Build traceable posting-level evidence records for all relevant postings."""
    extraction_by_id: dict[str, PostingExtraction] = {}
    for batch in batches:
        for ext in batch.extractions:
            extraction_by_id[ext.posting_id] = ext

    evidence: list[EvidencePosting] = []
    for posting in postings:
        ext = extraction_by_id.get(posting.id)
        if ext is not None and not ext.is_relevant:
            continue

        pay_status, low_conv, high_conv, raw_min, raw_max, raw_cur, _ = _resolve_posting_pay(
            posting, ext, target_currency
        )
        skills: list[str] = []
        if ext and ext.skills:
            seen: set[str] = set()
            for raw_sk in ext.skills:
                canon = canonicalize_skill(raw_sk)
                if canon and canon not in seen:
                    seen.add(canon)
                    skills.append(canon)

        evidence.append(
            EvidencePosting(
                posting_id=posting.id,
                title=posting.title,
                employer=posting.company,
                location=posting.location,
                posted_at=posting.created,
                salary_display=_format_evidence_salary(
                    pay_status, low_conv, high_conv, target_currency, raw_min, raw_max, raw_cur
                ),
                salary_status=pay_status,
                raw_salary_min=raw_min,
                raw_salary_max=raw_max,
                raw_salary_currency=raw_cur,
                normalized_annual_min=low_conv,
                normalized_annual_max=high_conv,
                normalized_currency=target_currency.upper(),
                redirect_url=posting.redirect_url,
                extracted_skills=skills,
            )
        )
    return evidence


def compute_confidence_level(
    category: str,
    supporting_postings: int,
    includes_predicted_only: bool = False,
) -> ConfidenceLevel:
    """Determine exact confidence tier from documented evidence thresholds."""
    if category == "compensation":
        if includes_predicted_only or supporting_postings < 5:
            return "Low"
        if supporting_postings < 15:
            return "Medium"
        return "High"
    if supporting_postings < 10:
        return "Low"
    if supporting_postings < 30:
        return "Medium"
    return "High"


def enforce_confidence_level(
    proposed: ConfidenceLevel,
    category: str,
    supporting_postings: int,
    includes_predicted_only: bool = False,
) -> ConfidenceLevel:
    """Cap confidence tags against documented evidence thresholds so findings never overclaim."""
    rank = {"Low": 0, "Medium": 1, "High": 2}
    max_allowed = compute_confidence_level(category, supporting_postings, includes_predicted_only)
    return proposed if rank[proposed] <= rank[max_allowed] else max_allowed


def fallback_extract_batch(postings: list[JobPosting]) -> list[PostingExtraction]:
    """Deterministic fallback extractor if both primary and fallback LLMs fail."""
    extractions: list[PostingExtraction] = []
    for posting in postings:
        text = f"{posting.title}\n{posting.description}"
        skills = [
            skill_name
            for skill_name, pattern in _FALLBACK_SKILL_PATTERNS
            if pattern.search(text)
        ]
        extractions.append(
            PostingExtraction(
                posting_id=posting.id,
                is_relevant=True,
                skills=skills,
            )
        )
    return extractions
