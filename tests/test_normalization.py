"""Unit tests for deterministic normalization, deduplication, and metrics aggregation."""

from datetime import UTC, datetime

import pytest

from talent_scout.normalization import (
    annualize_salary,
    build_evidence_postings,
    canonicalize_skill,
    compute_merged_metrics,
    convert_currency,
    deduplicate_postings,
    enforce_confidence_level,
    fallback_extract_batch,
    infer_country_code,
    resolve_target_currency,
)
from talent_scout.schemas import BatchAnalysis, JobPosting, PostingExtraction


def test_infer_country_code_maps_cities_and_states():
    assert infer_country_code("Bangalore") == "in"
    assert infer_country_code("Bengaluru, Karnataka") == "in"
    assert infer_country_code("Austin, Texas") == "us"
    assert infer_country_code("London, UK") == "gb"
    assert infer_country_code("Toronto, Ontario") == "ca"
    assert infer_country_code("Berlin, Germany") == "de"
    assert infer_country_code("Unknown Nowhere") == "us"


def test_resolve_target_currency_prefers_explicit_then_stored_then_local():
    cur, notes = resolve_target_currency("EUR", "USD", "in")
    assert cur == "EUR"
    assert notes == []

    cur, notes = resolve_target_currency(None, "USD", "in")
    assert cur == "USD"
    assert len(notes) == 1 and "Store" in notes[0]

    cur, notes = resolve_target_currency(None, None, "in")
    assert cur == "INR"
    assert len(notes) == 1


def test_annualize_and_convert_currency_handles_hourly_monthly_and_nonfinite():
    assert annualize_salary(50.0, "hourly", "USD") == (104000.0, False)
    assert annualize_salary(10000.0, "monthly", "USD") == (120000.0, False)
    # Inferred hourly when period omitted and rate < 300 in USD
    assert annualize_salary(45.0, None, "USD") == (93600.0, True)
    # Non-finite or non-positive rejected safely
    assert annualize_salary(float("nan"), "annual", "USD") == (None, False)
    assert annualize_salary(float("inf"), "annual", "USD") == (None, False)
    assert annualize_salary(-500.0, "annual", "USD") == (None, False)

    converted, fx_note = convert_currency(840000.0, "INR", "USD")
    assert converted is not None
    assert 9000.0 <= converted <= 11000.0
    assert fx_note is not None and "INR" in fx_note and "USD" in fx_note


def test_deduplicate_postings_removes_id_and_syndication_duplicates():
    p1 = JobPosting(id="1", title="Data Analyst", company="Acme Corp", location="Bangalore")
    p2 = JobPosting(id="1", title="Data Analyst", company="Acme Corp", location="Bangalore")
    p3 = JobPosting(id="2", title="Data Analyst!", company="Acme Corp.", location="Bangalore")
    p4 = JobPosting(id="3", title="Senior Analyst", company="Unknown", location="Bangalore")
    p5 = JobPosting(id="4", title="Senior Analyst", company="Unknown", location="Bangalore")

    merged, dupes = deduplicate_postings([p1], [p2, p3, p4, p5])
    assert len(merged) == 3  # p1, p4, p5 kept; p2 (id dupe) and p3 (title+company+loc dupe) dropped
    assert dupes == 2


def test_canonicalize_skill_merges_spelling_variants():
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    assert canonicalize_skill("power bi") == "Power BI"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("k8s") == "Kubernetes"
    assert canonicalize_skill("JS") == "JavaScript"
    assert canonicalize_skill("gcp") == "GCP"


def test_compute_merged_metrics_counts_skills_once_per_posting_and_separates_predicted_pay():
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    postings = [
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Alpha Inc",
            location="Bangalore",
            created="2026-12-10T10:00:00Z",
            salary_min=800000,
            salary_max=1200000,
            salary_is_predicted=False,
            country_code="in",
        ),
        JobPosting(
            id="2",
            title="Junior Data Analyst",
            company="Alpha Inc",
            location="Bangalore",
            created="2026-12-01T10:00:00Z",
            salary_min=600000,
            salary_max=800000,
            salary_is_predicted=False,
            country_code="in",
        ),
        JobPosting(
            id="3",
            title="BI Analyst",
            company="Beta Ltd",
            location="Bangalore",
            created="2026-11-20T10:00:00Z",
            salary_min=1500000,
            salary_max=1500000,
            salary_is_predicted=True,  # Predicted only!
            country_code="in",
        ),
        JobPosting(
            id="4",
            title="Store Manager",
            company="Gamma Retail",
            location="Bangalore",
            created="2026-12-11T10:00:00Z",
            salary_min=None,
            salary_max=None,
            salary_is_predicted=False,
            country_code="in",
        ),
    ]
    batch = BatchAnalysis(
        batch_index=0,
        posting_count=4,
        extractions=[
            PostingExtraction(
                posting_id="1",
                is_relevant=True,
                skills=["Postgres", "PostgreSQL", "SQL", "PowerBI"],
            ),
            PostingExtraction(
                posting_id="2",
                is_relevant=True,
                skills=["SQL", "Power BI", "Excel"],
            ),
            PostingExtraction(
                posting_id="3",
                is_relevant=True,
                skills=["SQL", "Tableau"],
            ),
            PostingExtraction(
                posting_id="4",
                is_relevant=False,  # Filtered out as irrelevant
                skills=["Retail"],
            ),
        ],
    )

    metrics = compute_merged_metrics(
        postings=postings,
        batches=[batch],
        target_currency="INR",
        reference_now=now,
    )

    assert metrics.relevant_postings == 3
    assert metrics.filtered_irrelevant == 1
    assert metrics.postings_with_skills == 3
    assert metrics.recency.last_7_days == 1
    assert metrics.recency.days_8_to_14 == 1
    assert metrics.recency.days_15_to_30 == 1
    assert metrics.top_employers[0].company == "Alpha Inc"
    assert metrics.top_employers[0].postings == 2

    skill_map = {s.skill: s.postings for s in metrics.top_skills}
    # Postgres + PostgreSQL in posting 1 MUST count once, not twice!
    assert skill_map["PostgreSQL"] == 1
    assert skill_map["SQL"] == 3
    assert skill_map["Power BI"] == 2

    comp = metrics.compensation
    assert comp.currency == "INR"
    assert comp.disclosed_count == 2
    assert comp.predicted_only_count == 1
    assert comp.includes_predicted_in_stats is False
    # Midpoints of disclosed: 700k and 1000k -> median 850k
    assert comp.median_annual == pytest.approx(850000.0)
    assert comp.disclosed_share_pct == pytest.approx(66.7, abs=0.2)


def test_enforce_confidence_level_prevents_overclaiming():
    assert enforce_confidence_level("High", "demand", supporting_postings=4) == "Low"
    assert enforce_confidence_level("High", "demand", supporting_postings=15) == "Medium"
    assert enforce_confidence_level("High", "demand", supporting_postings=35) == "High"
    assert enforce_confidence_level("High", "compensation", supporting_postings=3) == "Low"
    assert (
        enforce_confidence_level(
            "High", "compensation", supporting_postings=20, includes_predicted_only=True
        )
        == "Low"
    )


def test_fallback_extract_batch_detects_core_skills_without_llm():
    postings = [
        JobPosting(
            id="f1",
            title="Senior Data Analyst",
            description="Requires SQL, Python, Power BI, Postgres, and AWS.",
        )
    ]
    extracted = fallback_extract_batch(postings)
    assert len(extracted) == 1
    assert {"SQL", "Python", "Power BI", "PostgreSQL", "AWS"}.issubset(set(extracted[0].skills))


def test_build_evidence_postings_traces_disclosed_predicted_and_undisclosed():
    postings = [
        JobPosting(
            id="e1",
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            created="2026-12-10T00:00:00Z",
            salary_min=800000,
            salary_max=1000000,
            salary_is_predicted=False,
            redirect_url="https://example.com/e1",
            country_code="in",
        ),
        JobPosting(
            id="e2",
            title="BI Analyst",
            company="Beta",
            location="Bangalore",
            created="2026-12-09T00:00:00Z",
            salary_min=900000,
            salary_max=900000,
            salary_is_predicted=True,
            redirect_url="https://example.com/e2",
            country_code="in",
        ),
        JobPosting(
            id="e3",
            title="Irrelevant Manager",
            company="Gamma",
            location="Bangalore",
            country_code="in",
        ),
    ]
    batch = BatchAnalysis(
        batch_index=0,
        posting_count=3,
        extractions=[
            PostingExtraction(posting_id="e1", is_relevant=True, skills=["SQL", "Postgres"]),
            PostingExtraction(posting_id="e2", is_relevant=True, skills=[]),
            PostingExtraction(posting_id="e3", is_relevant=False, skills=[]),
        ],
    )

    evidence = build_evidence_postings(postings, [batch], target_currency="USD")
    assert len(evidence) == 2
    assert evidence[0].posting_id == "e1"
    assert evidence[0].salary_status == "disclosed"
    assert evidence[0].raw_salary_min == 800000
    assert evidence[0].raw_salary_max == 1000000
    assert evidence[0].raw_salary_currency == "INR"
    assert evidence[0].normalized_currency == "USD"
    assert evidence[0].normalized_annual_min is not None
    assert evidence[0].redirect_url == "https://example.com/e1"
    assert evidence[0].extracted_skills == ["SQL", "PostgreSQL"]
    assert evidence[1].posting_id == "e2"
    assert evidence[1].salary_status == "predicted"
    assert evidence[1].raw_salary_min == 900000
    assert "predicted" in evidence[1].salary_display.lower()
