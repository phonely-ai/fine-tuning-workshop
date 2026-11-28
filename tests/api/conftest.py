"""Fixtures for the API unit and route tests: an app on a temporary DATA_DIR, driven in process."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test_helpers import ApiHarness, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app
from workshop_api.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def api(settings: Settings) -> Iterator[ApiHarness]:
    with TestClient(create_app(settings)) as client:
        yield ApiHarness(client)
