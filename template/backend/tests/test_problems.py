from __future__ import annotations

import re

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel
from structlog.testing import capture_logs

from app.problems import Problem

pytestmark = pytest.mark.anyio


class Course(BaseModel):
    title: str
    weeks: int


@pytest.fixture
def app(app: FastAPI) -> FastAPI:
    @app.get("/courses/{course_id}")
    async def get_course(course_id: int) -> Course:
        raise Problem(404, detail=f"No course {course_id}.")

    @app.post("/courses")
    async def create_course(course: Course) -> Course:
        return course

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("secret internal detail")

    shelves = APIRouter(prefix="/shelves")

    @shelves.get("/{shelf_id}")
    async def shelf(shelf_id: str) -> None:
        raise Problem(404, detail="No such shelf.")

    @shelves.get("/{shelf_id}/boom")
    async def broken_shelf(shelf_id: str) -> None:
        raise RuntimeError("boom")

    api = APIRouter(prefix="/api")
    api.include_router(shelves)
    app.include_router(api)
    return app


async def test_problem_becomes_rfc9457_json(client: httpx.AsyncClient) -> None:
    response = await client.get("/courses/7")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == {
        "type": "about:blank",
        "title": "Not Found",
        "status": 404,
        "detail": "No course 7.",
        "instance": "/courses/%7Bcourse_id%7D",
    }


async def test_unknown_route_is_a_problem_too(client: httpx.AsyncClient) -> None:
    response = await client.get("/nowhere")
    assert response.status_code == 404
    assert response.json()["title"] == "Not Found"


async def test_validation_error_lists_fields_but_never_echoes_input(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post("/courses", json={"title": "Private note", "weeks": "many"})
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == 422
    assert body["errors"][0]["loc"] == ["body", "weeks"]
    assert "many" not in response.text
    assert "Private note" not in response.text


async def test_unexpected_error_hides_details(app: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/boom")
    assert response.status_code == 500
    assert response.json() == {
        "type": "about:blank",
        "title": "Internal Server Error",
        "status": 500,
        "instance": "/boom",
    }
    assert "secret" not in response.text


async def test_unexpected_error_still_carries_the_request_id(app: FastAPI) -> None:
    # The 500 handler runs outside the request-id middleware, so it has to add the header itself.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/boom", headers={"X-Request-ID": "req-42"})
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "req-42"


# Characters RFC 3986 allows in a URI reference (braces are not among them).
URI_REFERENCE = re.compile(r"[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")


async def test_the_instance_is_the_route_template_as_a_uri_reference(
    client: httpx.AsyncClient,
) -> None:
    # The whole template, router prefixes included, percent-encoded; never the ID in the path.
    response = await client.get("/api/shelves/PRIVATE-ID")
    assert response.json()["instance"] == "/api/shelves/%7Bshelf_id%7D"
    assert URI_REFERENCE.fullmatch(response.json()["instance"])
    assert "PRIVATE-ID" not in response.text


async def test_a_path_that_matches_no_route_is_never_echoed(client: httpx.AsyncClient) -> None:
    response = await client.get("/nowhere/PRIVATE-ID")
    assert response.json()["instance"] == "unmatched"
    assert "PRIVATE-ID" not in response.text


async def test_an_unexpected_error_logs_the_route_template_not_the_path(app: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        with capture_logs() as logs:
            response = await client.get("/api/shelves/PRIVATE-ID/boom")
    [entry] = [e for e in logs if e["event"] == "unhandled_error"]
    assert entry["path"] == "/api/shelves/{shelf_id}/boom"
    assert entry["exc_info"]  # an ordinary error keeps its traceback
    assert "PRIVATE-ID" not in response.text
