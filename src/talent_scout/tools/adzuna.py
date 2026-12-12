"""Adzuna Jobs API client and LangChain tool definition."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.tools import BaseTool, tool

SUPPORTED_ADZUNA_COUNTRIES = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "ru",
        "sg",
        "us",
        "za",
    }
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) and fval > 0 else None


def _parse_predicted(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def _normalize_adzuna_job(raw: dict[str, Any], country: str, query: str) -> dict[str, Any]:
    company_raw = raw.get("company")
    company = (
        company_raw.get("display_name")
        if isinstance(company_raw, dict)
        else None
    ) or "Unknown"

    loc_raw = raw.get("location")
    location = (
        loc_raw.get("display_name")
        if isinstance(loc_raw, dict)
        else None
    ) or "Unknown"

    cat_raw = raw.get("category")
    category = cat_raw.get("label") if isinstance(cat_raw, dict) else None

    return {
        "id": str(raw.get("id") or ""),
        "title": str(raw.get("title") or "Untitled Role").strip(),
        "company": str(company).strip() or "Unknown",
        "location": str(location).strip() or "Unknown",
        "created": raw.get("created"),
        "salary_min": _safe_float(raw.get("salary_min")),
        "salary_max": _safe_float(raw.get("salary_max")),
        "salary_is_predicted": _parse_predicted(raw.get("salary_is_predicted")),
        "category": category,
        "description": str(raw.get("description") or "").strip(),
        "redirect_url": raw.get("redirect_url"),
        "country_code": country,
        "source_query": query,
    }


class AdzunaClient:
    """Resilient HTTP client for the Adzuna Jobs Search API."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        base_url: str = "https://api.adzuna.com/v1/api/jobs",
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.app_id = app_id.strip()
        self.app_key = app_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, max_retries)
        self.transport = transport
        self.sleep_fn = sleep_fn

    def _request_page(
        self,
        client: httpx.Client,
        country: str,
        page: int,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        url = f"{self.base_url}/{country}/search/{page}"
        last_error = ""
        for attempt in range(self.max_retries):
            try:
                response = client.get(url, params=params)
                if response.status_code == 200:
                    return response.json(), None
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    wait_s = min(4.0, float(retry_after)) if retry_after and retry_after.isdigit() else (0.5 * (2**attempt))
                    last_error = f"Adzuna API rate-limited (HTTP 429) on page {page}."
                    self.sleep_fn(wait_s)
                    continue
                if response.status_code >= 500:
                    last_error = f"Adzuna API server error HTTP {response.status_code} on page {page}."
                    self.sleep_fn(0.5 * (2**attempt))
                    continue
                return None, f"Adzuna API returned HTTP {response.status_code}: {response.text[:160]}"
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_error = f"Adzuna network/timeout error on page {page}: {exc}"
                self.sleep_fn(0.5 * (2**attempt))
            except ValueError as exc:
                return None, f"Adzuna returned invalid JSON on page {page}: {exc}"
        return None, last_error or f"Adzuna request failed after {self.max_retries} attempts."

    def search_jobs(
        self,
        what: str,
        where: str = "",
        country: str = "us",
        max_days_old: int = 30,
        pages: int = 2,
        results_per_page: int = 50,
    ) -> dict[str, Any]:
        """Query Adzuna search pages and return normalized postings plus warnings."""
        warnings: list[str] = []
        if not self.app_id or not self.app_key:
            return {
                "status": "error",
                "total_api_count": 0,
                "postings": [],
                "warnings": ["ADZUNA_APP_ID or ADZUNA_APP_KEY is not configured."],
            }

        norm_country = (country or "us").strip().lower()
        if norm_country not in SUPPORTED_ADZUNA_COUNTRIES:
            warnings.append(
                f"Country '{norm_country}' is not supported by Adzuna; fell back to 'us'."
            )
            norm_country = "us"

        bounded_pages = max(1, min(6, int(pages)))
        bounded_rpp = max(1, min(50, int(results_per_page)))
        bounded_days = max(1, min(365, int(max_days_old)))

        postings: list[dict[str, Any]] = []
        total_api_count = 0

        client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        with httpx.Client(**client_kwargs) as client:
            for page in range(1, bounded_pages + 1):
                params: dict[str, Any] = {
                    "app_id": self.app_id,
                    "app_key": self.app_key,
                    "what": what,
                    "results_per_page": bounded_rpp,
                    "max_days_old": bounded_days,
                }
                if where and where.strip():
                    params["where"] = where.strip()

                payload, err = self._request_page(client, norm_country, page, params)
                if err:
                    warnings.append(err)
                    break
                if not payload:
                    break

                if page == 1:
                    total_api_count = int(payload.get("count") or 0)

                results = payload.get("results") or []
                for item in results:
                    if isinstance(item, dict):
                        postings.append(_normalize_adzuna_job(item, norm_country, what))

                if len(results) < bounded_rpp:
                    break

        status = "ok" if postings or not warnings else "error"
        return {
            "status": status,
            "country": norm_country,
            "what": what,
            "where": where,
            "max_days_old": bounded_days,
            "total_api_count": total_api_count,
            "postings": postings,
            "warnings": warnings,
        }


def build_search_adzuna_tool(client: AdzunaClient) -> BaseTool:
    """Create a LangChain @tool bound to the given AdzunaClient instance."""

    @tool("search_adzuna_jobs", response_format="content_and_artifact")
    def search_adzuna_jobs(
        what: str,
        where: str = "",
        country: str = "us",
        max_days_old: int = 30,
        pages: int = 2,
        results_per_page: int = 50,
    ) -> tuple[str, dict[str, Any]]:
        """Search live job postings from the Adzuna Jobs API.

        Args:
            what: Job title or role keywords (e.g., "Data Analyst", "Software Engineer").
            where: City, state, or region (leave empty for country-wide search).
            country: 2-letter Adzuna country code (e.g., "us", "in", "gb", "ca", "au", "de").
            max_days_old: Maximum posting age in days (1 to 365).
            pages: Number of result pages to fetch (1 to 6, up to 50 postings per page).
            results_per_page: Results per page (1 to 50).
        """
        result = client.search_jobs(
            what=what,
            where=where,
            country=country,
            max_days_old=max_days_old,
            pages=pages,
            results_per_page=results_per_page,
        )
        sample_titles = list(dict.fromkeys(p["title"] for p in result["postings"][:6]))
        summary = {
            "status": result["status"],
            "country": result.get("country", country),
            "what": what,
            "where": where,
            "max_days_old": max_days_old,
            "total_api_count": result["total_api_count"],
            "fetched_count": len(result["postings"]),
            "sample_titles": sample_titles,
            "warnings": result["warnings"],
        }
        artifact = {
            "postings": result["postings"],
            "total_api_count": result["total_api_count"],
            "warnings": result["warnings"],
        }
        return json.dumps(summary), artifact

    return search_adzuna_jobs
