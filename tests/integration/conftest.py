"""Fixtures for the integration tests: real processes on free ports, and an SDK that can switch users."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from integration_stack import Stack

import workshop as ws
from workshop import http as ws_http


def _reset_sdk() -> None:
    ws_http._config = None
    if ws_http._client is not None:
        ws_http._client.close()
        ws_http._client = None


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    """One API, one mock vLLM and one fake worker, shared by the tests of a module."""
    s = Stack(tmp_path_factory.mktemp("stack"))
    try:
        s.start_llm().start_api()
        s.start_worker("gpu-1")
        yield s
    finally:
        s.stop()
        _reset_sdk()


@pytest.fixture
def fresh_stack(tmp_path: Path) -> Iterator[Stack]:
    """A stack with nothing started yet, for tests that need their own processes."""
    s = Stack(tmp_path)
    try:
        yield s
    finally:
        s.stop()
        _reset_sdk()


@pytest.fixture
def login() -> Callable[[Stack, str], None]:
    """Point the SDK at a stack as a given user (fast retries for tests)."""

    def _login(s: Stack, username: str) -> None:
        ws.configure(api_url=s.api_url, token=s.mint(username), retries=2, backoff_s=0.05)

    return _login
