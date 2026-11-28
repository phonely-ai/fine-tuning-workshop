"""Fixtures for the SDK tests: a real API server in a background thread, and an SDK configured for it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sdk_test_helpers import LiveApi

import workshop as ws
from workshop import http as ws_http


@pytest.fixture
def live_api(tmp_path: Path) -> Iterator[LiveApi]:
    api = LiveApi(tmp_path / "data").start()
    yield api
    api.stop()


@pytest.fixture
def sdk(live_api: LiveApi) -> Iterator[Any]:
    """The SDK, logged in as 07-maria against the live API, with fast retries."""
    ws.configure(api_url=live_api.url, token=live_api.mint("07-maria"), retries=2, backoff_s=0.01)
    yield ws
    ws_http._config = None
    if ws_http._client is not None:
        ws_http._client.close()
        ws_http._client = None
