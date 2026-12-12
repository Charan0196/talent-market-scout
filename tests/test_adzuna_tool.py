"""Unit tests for Adzuna API client and LangChain tool using mocked HTTP transports."""

import json

import httpx

from talent_scout.tools.adzuna import AdzunaClient, build_search_adzuna_tool


def test_adzuna_client_paginates_and_normalizes_postings():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "/search/1" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "count": 3,
                    "results": [
                        {
                            "id": "101",
                            "title": "Data Analyst",
                            "company": {"display_name": "Acme"},
                            "location": {"display_name": "Bangalore"},
                            "created": "2026-12-10T00:00:00Z",
                            "salary_min": 800000,
                            "salary_max": 1200000,
                            "salary_is_predicted": "0",
                            "category": {"label": "IT Jobs"},
                            "description": "SQL and Python required",
                            "redirect_url": "https://example.com/101",
                        },
                        {
                            "id": "102",
                            "title": "BI Analyst",
                            "company": {},  # Missing display_name
                            "location": {"display_name": "Bangalore"},
                            "salary_is_predicted": "1",
                            "salary_min": 950000,
                            "salary_max": 950000,
                            "description": "Power BI",
                        },
                    ],
                },
            )
        return httpx.Response(200, json={"count": 3, "results": []})

    client = AdzunaClient(
        app_id="test_id",
        app_key="test_key",
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    res = client.search_jobs(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=30,
        pages=2,
        results_per_page=2,
    )
    assert len(calls) == 2
    assert res["total_api_count"] == 3
    assert len(res["postings"]) == 2
    assert res["postings"][0]["company"] == "Acme"
    assert res["postings"][0]["salary_is_predicted"] is False
    assert res["postings"][1]["company"] == "Unknown"
    assert res["postings"][1]["salary_is_predicted"] is True


def test_adzuna_client_retries_on_429_and_handles_timeouts_gracefully():
    attempts = {"count": 0}

    def rate_limit_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "201",
                        "title": "Software Engineer",
                        "company": {"display_name": "Beta"},
                        "location": {"display_name": "Austin, TX"},
                        "description": "Python",
                    }
                ],
            },
        )

    client = AdzunaClient(
        app_id="test_id",
        app_key="test_key",
        max_retries=2,
        transport=httpx.MockTransport(rate_limit_then_ok),
        sleep_fn=lambda _: None,
    )
    res = client.search_jobs(what="Software Engineer", where="Austin, TX", country="us", pages=1)
    assert attempts["count"] == 2
    assert len(res["postings"]) == 1
    assert res["warnings"] == []

    # Persistent timeout must NOT crash; returns warning and empty postings.
    def always_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = AdzunaClient(
        app_id="test_id",
        app_key="test_key",
        max_retries=2,
        transport=httpx.MockTransport(always_timeout),
        sleep_fn=lambda _: None,
    )
    res_err = timeout_client.search_jobs(what="Data Analyst", country="us", pages=1)
    assert res_err["postings"] == []
    assert len(res_err["warnings"]) >= 1

    missing_creds = AdzunaClient(app_id="", app_key="")
    res_creds = missing_creds.search_jobs(what="Data Analyst")
    assert res_creds["status"] == "error"
    assert "not configured" in res_creds["warnings"][0]

    def server_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    c500 = AdzunaClient(
        app_id="id",
        app_key="key",
        max_retries=2,
        transport=httpx.MockTransport(server_500),
        sleep_fn=lambda _: None,
    )
    res_500 = c500.search_jobs(what="Data Analyst", country="xx_unknown", pages=1)
    assert res_500["postings"] == []
    assert any("not supported" in w for w in res_500["warnings"])
    assert any("500" in w for w in res_500["warnings"])


def test_langchain_tool_returns_content_and_artifact():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "301",
                        "title": "Data Analyst",
                        "company": {"display_name": "Gamma"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL, Tableau",
                    }
                ],
            },
        )

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    tool = build_search_adzuna_tool(client)
    tool_msg = tool.invoke(
        {
            "name": "search_adzuna_jobs",
            "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "pages": 1},
            "id": "call_1",
            "type": "tool_call",
        }
    )
    summary = json.loads(tool_msg.content)
    assert summary["status"] == "ok"
    assert summary["fetched_count"] == 1
    assert len(tool_msg.artifact["postings"]) == 1
    assert tool_msg.artifact["postings"][0]["id"] == "301"
