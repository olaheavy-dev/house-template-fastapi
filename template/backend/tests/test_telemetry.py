"""OpenTelemetry request spans from FastAPI's native telemetry: requests are traced, health probes
are not."""

from __future__ import annotations

import httpx
import pytest
from asgi_lifespan import LifespanManager
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.main import create_app
from app.settings import Settings

pytestmark = pytest.mark.anyio


async def test_requests_are_traced_but_health_probes_are_not() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(
        Settings(_env_file=None, app_env="test"), telemetry={"tracer_provider": provider}
    )

    @app.get("/ping")
    async def ping() -> str:
        return "pong"

    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.get("/health/live")
            await client.get("/ping")
    names = {span.name for span in exporter.get_finished_spans()}
    assert "GET /ping" in names
    assert not any("/health" in name for name in names)


async def test_a_request_span_records_the_route_template_not_the_path() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(
        Settings(_env_file=None, app_env="test"), telemetry={"tracer_provider": provider}
    )

    @app.get("/shelves/{shelf_id}")
    async def shelf(shelf_id: str) -> str:
        return "ok"

    @app.get("/shelves/{shelf_id}/boom")
    async def boom(shelf_id: str) -> None:
        raise RuntimeError("boom")

    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.get("/shelves/PRIVATE-ID")
            await client.get("/shelves/PRIVATE-ID/boom")
            await client.get("/nowhere/PRIVATE-ID")
    spans = exporter.get_finished_spans()
    for span in spans:
        shown = [span.name, *(str(value) for value in (span.attributes or {}).values())]
        assert not any("PRIVATE-ID" in text for text in shown), span.name
    paths = {s.attributes["url.path"] for s in spans if s.attributes and "url.path" in s.attributes}
    assert paths == {"/shelves/{shelf_id}", "/shelves/{shelf_id}/boom", "unmatched"}


def test_no_earlier_test_left_a_global_tracer_provider() -> None:
    # OpenTelemetry's global provider can be set only once. A test that sets one and leaves it
    # changes what every later test in the run sees; this file runs after the ones that do.
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)
