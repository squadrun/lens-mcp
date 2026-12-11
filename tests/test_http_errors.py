"""Permanent endpoint refusals retain their remedy; transient failures still retry.

Run: uv run python tests/test_http_errors.py
"""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

os.environ.setdefault("LENS_BASE_URL", "http://localhost")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import lens_mcp.server as server


class HttpErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_trace_scan_refusal_preserves_remedy_without_retrying(self):
        detail = "Query exceeded a resource limit. Search a shorter time window."
        for field in ("detail", "error"):
            with self.subTest(field=field):
                requests = []

                def respond(request, requests=requests, field=field):
                    requests.append(request)
                    return httpx.Response(413, json={field: detail})

                async with httpx.AsyncClient(
                    base_url="http://localhost", transport=httpx.MockTransport(respond)
                ) as client:
                    ctx = SimpleNamespace(
                        request_context=SimpleNamespace(
                            lifespan_context={"client": client, "authenticated": True}
                        )
                    )
                    with (
                        patch.object(server.asyncio, "sleep", new_callable=AsyncMock) as sleep,
                        self.assertRaises(httpx.HTTPStatusError) as error,
                    ):
                        await server.search_trace_logs(
                            ctx, query="blank_turn", campaign_id="149", time_range_minutes=1440
                        )

                self.assertIn(detail, str(error.exception))
                self.assertEqual(error.exception.response.status_code, 413)
                self.assertEqual(len(requests), 1)
                sleep.assert_not_awaited()

    async def test_disabled_search_preserves_the_remedy_without_retrying(self):
        detail = (
            "Disabled — broad span search causes ClickHouse overload. "
            "Use list_calls to find calls, then get_call_spans for per-call details."
        )
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(503, json={"detail": detail})

        async with httpx.AsyncClient(
            base_url="http://localhost", transport=httpx.MockTransport(respond)
        ) as client:
            ctx = SimpleNamespace(
                request_context=SimpleNamespace(
                    lifespan_context={"client": client, "authenticated": True}
                )
            )
            with (
                patch.object(server.asyncio, "sleep", new_callable=AsyncMock) as sleep,
                self.assertRaises(RuntimeError) as error,
            ):
                await server.search_spans(ctx, node="llm", time_range_minutes=5, limit=1)

        self.assertIn(detail, str(error.exception))
        self.assertNotIn("shedding load", str(error.exception))
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path, "/api/ext/v1/search")
        sleep.assert_not_awaited()

    async def test_transient_errors_still_retry_and_return_recovered_data(self):
        for response in (
            httpx.Response(503, json={"detail": "Heavy-query capacity exhausted"}),
            httpx.Response(503, json={"detail": {"message": "busy"}}),
            httpx.Response(503, json=["unavailable"]),
            httpx.Response(503, text="Service unavailable"),
            httpx.Response(429, json={"detail": "Rate limited"}),
        ):
            with self.subTest(status=response.status_code, body=response.text):
                requests = []

                def respond(request, requests=requests, response=response):
                    requests.append(request)
                    return (
                        response if len(requests) == 1 else httpx.Response(200, json={"calls": []})
                    )

                async with httpx.AsyncClient(
                    base_url="http://localhost", transport=httpx.MockTransport(respond)
                ) as client:
                    ctx = SimpleNamespace(
                        request_context=SimpleNamespace(
                            lifespan_context={"client": client, "authenticated": True}
                        )
                    )
                    with patch.object(server.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                        result = await server._get(ctx, "/search")

                self.assertEqual(result, {"calls": []})
                self.assertEqual(len(requests), 2)
                sleep.assert_awaited_once_with(0.5)

    async def test_call_details_and_lead_details_return_structured_404_without_error_key(self):
        for fn, expected_reason in (
            (server.get_call_details, "Call not found, or past retention"),
            (server.get_lead_details, "No lead details for this call"),
        ):
            with self.subTest(tool=fn.__name__):

                def respond(request):
                    return httpx.Response(404, json={"detail": "Not found"})

                async with httpx.AsyncClient(
                    base_url="http://localhost", transport=httpx.MockTransport(respond)
                ) as client:
                    ctx = SimpleNamespace(
                        request_context=SimpleNamespace(
                            lifespan_context={"client": client, "authenticated": True}
                        )
                    )
                    res = await fn("missing-call-1", ctx)

                self.assertFalse(res.isError)
                self.assertEqual(
                    res.structuredContent,
                    {"found": False, "call_id": "missing-call-1", "reason": expected_reason},
                )
                self.assertNotIn("error", res.structuredContent)

    async def test_4xx_detail_preserved_for_400_and_422(self):
        for status, body, snippet in (
            (400, {"detail": "time_from must be ISO8601"}, "time_from must be ISO8601"),
            (
                422,
                {"detail": [{"loc": ["query", "limit"], "ctx": {"le": 500}}]},
                '"le":500',
            ),
        ):
            with self.subTest(status=status):

                def respond(request, status=status, body=body):
                    return httpx.Response(status, json=body)

                async with httpx.AsyncClient(
                    base_url="http://localhost", transport=httpx.MockTransport(respond)
                ) as client:
                    ctx = SimpleNamespace(
                        request_context=SimpleNamespace(
                            lifespan_context={"client": client, "authenticated": True}
                        )
                    )
                    with self.assertRaises(httpx.HTTPStatusError) as error:
                        await server._get(ctx, "/calls")

                self.assertIn(snippet, str(error.exception))

    async def test_401_adopts_fresh_cached_token_without_clearing_file(self):
        seen_auth = []

        def respond(request):
            seen_auth.append(request.headers.get("Authorization"))
            if request.headers.get("Authorization") == "Bearer fresh-token":
                return httpx.Response(200, json={"calls": []})
            return httpx.Response(401, json={"detail": "Expired"})

        async with httpx.AsyncClient(
            base_url="http://localhost",
            transport=httpx.MockTransport(respond),
            headers={"Authorization": "Bearer stale-token"},
        ) as client:
            ctx = SimpleNamespace(
                request_context=SimpleNamespace(
                    lifespan_context={"client": client, "authenticated": True}
                )
            )
            with (
                patch.object(server, "_load_cached_token", return_value="fresh-token"),
                patch.object(server, "_is_token_valid", return_value=True),
                patch.object(server, "_clear_cached_token") as clear_mock,
            ):
                result = await server._get(ctx, "/calls")

        self.assertEqual(result, {"calls": []})
        self.assertEqual(seen_auth, ["Bearer stale-token", "Bearer fresh-token"])
        clear_mock.assert_not_called()

    async def test_concurrent_401s_both_adopt_fresh_token_without_clearing_file(self):
        import asyncio

        gate = asyncio.Event()
        first_seen = 0

        async def respond(request):
            nonlocal first_seen
            if request.headers.get("Authorization") == "Bearer fresh-token":
                return httpx.Response(200, json={"calls": []})
            first_seen += 1
            if first_seen == 2:
                gate.set()
            await gate.wait()
            return httpx.Response(401, json={"detail": "Expired"})

        async with httpx.AsyncClient(
            base_url="http://localhost",
            transport=httpx.MockTransport(respond),
            headers={"Authorization": "Bearer stale-token"},
        ) as client:
            ctx = SimpleNamespace(
                request_context=SimpleNamespace(
                    lifespan_context={"client": client, "authenticated": True}
                )
            )
            with (
                patch.object(server, "_load_cached_token", return_value="fresh-token"),
                patch.object(server, "_is_token_valid", return_value=True),
                patch.object(server, "_clear_cached_token") as clear_mock,
            ):
                r1, r2 = await asyncio.gather(
                    server._get(ctx, "/calls"),
                    server._get(ctx, "/calls"),
                )

        self.assertEqual(r1, {"calls": []})
        self.assertEqual(r2, {"calls": []})
        clear_mock.assert_not_called()

    async def test_get_capped_does_not_lower_cap_on_non_limit_422(self):
        def respond(request):
            return httpx.Response(
                422,
                json={"detail": [{"loc": ["query", "start_time_from"], "msg": "invalid"}]},
            )

        prev = server._page_caps["calls"]
        server._page_caps["calls"] = 200
        try:
            async with httpx.AsyncClient(
                base_url="http://localhost", transport=httpx.MockTransport(respond)
            ) as client:
                ctx = SimpleNamespace(
                    request_context=SimpleNamespace(
                        lifespan_context={"client": client, "authenticated": True}
                    )
                )
                with self.assertRaises(httpx.HTTPStatusError):
                    await server._get_capped(
                        ctx, "/calls", {"limit": 200, "offset": 0}, "calls", 100
                    )
            self.assertEqual(server._page_caps["calls"], 200)
        finally:
            server._page_caps["calls"] = prev

    async def test_list_calls_include_ee_and_download_has_more_and_progress(self):
        import tempfile

        requests = []
        progress_events = []

        async def fake_get(ctx, path, params=None):
            requests.append((path, dict(params or {})))
            if path == "/calls":
                return {
                    "calls": [{"call_id": "c1", "total_turns": 5, "duration_ms": 5000}],
                    "has_more": False,
                }
            if path == "/call/c1/traces":
                return {
                    "traces": [
                        {"timestamp_ms": 1, "level": "info", "logger_name": "x", "message": "hi"}
                    ],
                    "has_more": False,
                }
            return {}

        async def record_progress(progress, total=None):
            progress_events.append((progress, total))

        ctx = SimpleNamespace(
            request_context=SimpleNamespace(
                lifespan_context={"client": None, "authenticated": True}
            ),
            report_progress=record_progress,
        )
        with (
            patch.object(server, "_get", side_effect=fake_get),
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict(os.environ, {"CLAUDE_SCRATCHPAD_DIR": tmpdir}),
        ):
            await server.list_calls(ctx, fields="call_id,duration_ms")
            self.assertEqual(requests[-1][1].get("include_ee"), "false")

            await server.list_calls(ctx, fields="call_id,ee_status")
            self.assertNotIn("include_ee", requests[-1][1])

            await server.download_trace_logs("c1", ctx)
            trace_req = next(p for path, p in requests if path == "/call/c1/traces")
            self.assertEqual(trace_req.get("include_total"), "false")
            self.assertEqual(progress_events, [(1, 1)])

    async def test_get_capped_adopts_advertised_422_limit_cap(self):
        seen_limits = []

        def respond(request):
            lim = int(request.url.params["limit"])
            seen_limits.append(lim)
            if lim > 1000:
                return httpx.Response(
                    422,
                    json={"detail": [{"loc": ["query", "limit"], "ctx": {"le": 1000}}]},
                )
            return httpx.Response(200, json={"spans": [], "has_more": False})

        prev = server._page_caps["spans"]
        server._page_caps["spans"] = 2000
        try:
            async with httpx.AsyncClient(
                base_url="http://localhost", transport=httpx.MockTransport(respond)
            ) as client:
                ctx = SimpleNamespace(
                    request_context=SimpleNamespace(
                        lifespan_context={"client": client, "authenticated": True}
                    )
                )
                await server._get_capped(
                    ctx, "/call/c1/spans", {"limit": 2000, "offset": 0}, "spans", 500
                )
            self.assertEqual(seen_limits, [2000, 1000])
            self.assertEqual(server._page_caps["spans"], 1000)
        finally:
            server._page_caps["spans"] = prev

    async def test_perf_query_params_and_schema_memoization(self):
        requests = []

        async def fake_get(ctx, path, params=None):
            requests.append((path, dict(params or {})))
            if path == "/schema":
                return {"schema": "SCHEMA_BODY"}
            if path == "/calls":
                return {
                    "calls": [
                        {
                            "call_id": "c1",
                            "start_time": "2026-12-10T15:05:00+00:00",
                            "duration_ms": 1000,
                            "llm_model": "m1",
                        }
                    ]
                }
            if path == "/call/c1/spans":
                return {
                    "spans": [
                        {
                            "node": "llm.x",
                            "phase": "complete",
                            "event_name": "llm.usage",
                            "value_ms": 120.0,
                            "timestamp_ms": 1000,
                            "turn_number": 1,
                            "metadata": "{}",
                        }
                    ],
                    "has_more": False,
                }
            if path == "/call/c1/traces":
                return {"traces": [], "total": None, "has_more": False}
            return {}

        lc = {"client": None, "authenticated": True}
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=lc))
        with patch.object(server, "_get", side_effect=fake_get):
            s1 = await server.get_schema(ctx)
            s2 = await server.get_schema(ctx)
            self.assertEqual(s1, s2)
            self.assertEqual([p for p, _ in requests if p == "/schema"], ["/schema"])

            await server.aggregate_calls(
                ctx, node="llm", event_name="llm.usage", time_range_minutes=60
            )
            calls_req = next(p for path, p in requests if path == "/calls")
            self.assertEqual(calls_req["include_total"], "false")
            self.assertEqual(calls_req["include_ee"], "false")
            spans_req = next(p for path, p in requests if path == "/call/c1/spans")
            self.assertEqual(spans_req["event_name"], "llm.usage")
            self.assertEqual(spans_req["start_ms"], 1796915100000)

            trace_res = await server.get_call_trace_logs("c1", ctx, search="foo")
            trace_req = next(p for path, p in requests if path == "/call/c1/traces")
            self.assertEqual(trace_req["include_total"], "false")
            self.assertNotIn("total", trace_res.structuredContent)


if __name__ == "__main__":
    unittest.main()
