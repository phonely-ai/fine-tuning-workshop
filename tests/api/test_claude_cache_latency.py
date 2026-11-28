"""A cached Claude answer reports how long Claude took the first time, not the cache lookup time."""

from __future__ import annotations

from pathlib import Path

from api_test_helpers import ApiHarness, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app
from workshop_api.claude import ORIGINAL_LATENCY_KEY


def test_cache_hit_reports_original_latency(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, claude_mock_latency_s=0.3)
    with TestClient(create_app(settings)) as client:
        api = ApiHarness(client)
        h = api.user("07-maria")
        body = {"model": "claude", "temperature": 0, "messages": [{"role": "user", "content": "hello"}]}
        first = api.c.post("/v1/chat/completions", headers=h, json=body)
        second = api.c.post("/v1/chat/completions", headers=api.user("07-bob"), json=body)
    assert first.headers["x-workshop-cache"] == "miss" and second.headers["x-workshop-cache"] == "hit"
    assert int(first.headers["x-workshop-latency-ms"]) >= 300
    assert int(second.headers["x-workshop-latency-ms"]) >= 300  # Claude's original time, not the lookup
    assert ORIGINAL_LATENCY_KEY not in second.json()
    assert first.json()["choices"] == second.json()["choices"]
