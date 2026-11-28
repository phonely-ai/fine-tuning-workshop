"""Time helpers: UTC ISO 8601 strings everywhere (SPEC.md, "Conventions")."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime


def now_iso() -> str:
    """The current time in UTC, ISO 8601, second precision, with a Z suffix."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix: str) -> str:
    """A short random id with a prefix, e.g. `job-AbC123xyz_0`."""
    return f"{prefix}{secrets.token_urlsafe(8)}"
