"""Formatting helpers for rendering MarketBrief as JSON and readable Markdown."""

from __future__ import annotations

from talent_scout.schemas import MarketBrief


def _escape_md_cell(value: str | None) -> str:
    return (value or "").replace("|", "\\|").replace("\n", " ").strip()


def format_money(amount: float | None, currency: str) -> str:
    """Format an annual currency amount concisely."""
    if amount is None:
        return "N/A"
    return f"{currency.upper()} {round(amount):,}"


def render_brief_json(brief: MarketBrief) -> str:
    """Serialize MarketBrief cleanly to indented JSON."""
    return brief.model_dump_json(indent=2)


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render MarketBrief into a client-ready Markdown document."""
    comp = brief.metrics.compensation
    rec = brief.metrics.recency
    notes = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
    ]

    meta_parts = [f"**Currency:** {brief.currency} (annual)"]
    if brief.seniority:
        meta_parts.append(f"**Seniority:** {brief.seniority}")
    if brief.work_mode:
        meta_parts.append(f"**Work Mode:** {brief.work_mode}")
    meta_parts.append(
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.one_line_reason}"
    )
    lines.extend(
        [
            " | ".join(meta_parts[:-1]),
            "",
            meta_parts[-1],
            f"*{brief.hiring_outlook.methodology_note}*",
            "",
        ]
    )

    lines.extend(
        [
            "## Summary",
            "",
            brief.summary,
            "",
            "## Key Insights",
            "",
        ]
    )

    for idx, insight in enumerate(brief.insights, start=1):
        lines.append(
            f"{idx}. **[{insight.confidence} | {insight.supporting_postings} postings]** "
            f"({insight.category.replace('_', ' ').title()}) {insight.finding}  "
            f"_Rationale: {insight.confidence_rationale}_"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Target Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead JD:** {', '.join(brief.recommendations.top_skills_to_lead)}",
            f"- **Strategy Note:** {brief.recommendations.hiring_strategy_note}",
            "",
            "## Market Evidence Snapshot",
            "",
            (f"- **Relevant Postings Analysed:** {brief.metrics.relevant_postings} "
            f"(out of {brief.metrics.total_fetched_deduped} deduplicated; "
            f"{brief.metrics.filtered_irrelevant} filtered as off-target)"),
            (f"- **Recency:** {rec.last_7_days} within 7 days | {rec.days_8_to_14} within 8–14 days | "
            f"{rec.days_15_to_30} within 15–30 days | {rec.older_than_30_days} >30 days"),
        ]
    )

    if comp.median_annual is not None:
        pay_source = (
            "Adzuna ML predicted estimates (0 employer-disclosed)"
            if comp.includes_predicted_in_stats
            else f"{comp.disclosed_count}/{comp.total_relevant_postings} postings ({comp.disclosed_share_pct:.1f}%) employer-disclosed"
        )
        lines.extend(
            [
                f"- **Pay Transparency:** {pay_source}",
                (f"- **Annual Compensation ({comp.currency}):** "
                f"Min {format_money(comp.min_annual, comp.currency)} | "
                f"Middle 50% (Q1–Q3) {format_money(comp.q1_25th_annual, comp.currency)} – "
                f"{format_money(comp.q3_75th_annual, comp.currency)} | "
                f"Median {format_money(comp.median_annual, comp.currency)} | "
                f"Max {format_money(comp.max_annual, comp.currency)}"),
            ]
        )
    else:
        lines.append(
            f"- **Pay Transparency:** 0/{comp.total_relevant_postings} postings disclosed salary data."
        )

    if brief.metrics.top_employers:
        employers_str = ", ".join(
            f"{e.company} ({e.postings})" for e in brief.metrics.top_employers[:6]
        )
        lines.append(f"- **Top Hiring Employers:** {employers_str}")
    else:
        lines.append("- **Top Hiring Employers:** No named hiring employers identified.")

    if brief.metrics.top_skills:
        lines.extend(["", "### Top Requested Skills (Counted Once Per Posting)", ""])
        lines.append("| Skill | Postings | Share |")
        lines.append("| --- | ---: | ---: |")
        for sk in brief.metrics.top_skills[:10]:
            lines.append(f"| {sk.skill} | {sk.postings} | {sk.share_pct:.1f}% |")

    if brief.source_postings:
        lines.extend(["", "## Source Postings Evidence", ""])
        shown = brief.source_postings[:50]
        if len(brief.source_postings) > 50:
            lines.append(
                f"Showing 50 of {len(brief.source_postings)} relevant postings; "
                "all postings are preserved in the JSON brief."
            )
            lines.append("")
        lines.append("| ID | Job Title | Employer | Location | Posted | Salary | Source |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for sp in shown:
            date_str = (sp.posted_at or "Unknown")[:10]
            link_str = f"[Original Link]({sp.redirect_url})" if sp.redirect_url else "N/A"
            lines.append(
                f"| `{_escape_md_cell(sp.posting_id)}` | "
                f"{_escape_md_cell(sp.title)} | "
                f"{_escape_md_cell(sp.employer)} | "
                f"{_escape_md_cell(sp.location)} | "
                f"{_escape_md_cell(date_str)} | "
                f"{_escape_md_cell(sp.salary_display)} | "
                f"{link_str} |"
            )

    lines.extend(["", "## Run Notes", ""])
    lines.append(
        f"- **Postings Pipeline:** {notes.postings_fetched_raw} raw fetched → "
        f"{notes.postings_deduplicated} deduplicated → {notes.postings_analysed} analysed"
    )
    lines.append(f"- **Search Broadening Retries:** {notes.search_retries_used}")
    if notes.broadening_steps:
        for step in notes.broadening_steps:
            lines.append(f"  - {step}")
    if notes.questions_asked:
        lines.append("- **Clarifying Questions & Answers:**")
        for qa in notes.questions_asked:
            if qa.questions:
                for q in qa.questions:
                    lines.append(f"  - Q: {q}")
                lines.append(f"  - A: {qa.answer}")
            for a in qa.assumptions:
                lines.append(f"  - Resolution assumption: {a}")
    else:
        lines.append("- **Clarifying Questions:** None (request was sufficiently clear).")

    if notes.assumptions:
        lines.append("- **Assumptions:**")
        for item in notes.assumptions:
            lines.append(f"  - {item}")
    if notes.warnings:
        lines.append("- **Warnings / API Issues:**")
        for w in notes.warnings:
            lines.append(f"  - {w}")
    if notes.model_used:
        lines.append(f"- **LLM Model Used:** `{notes.model_used}`")

    lines.append("")
    return "\n".join(lines)
