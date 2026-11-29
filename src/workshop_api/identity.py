"""Usernames, tokens and who may see which model (SPEC.md, "Identity" and "Model names")."""

from __future__ import annotations

import hmac
import re
import secrets
from dataclasses import dataclass

from .db import Database
from .errors import APIError
from .timeutil import now_iso

USERNAME_RE = re.compile(r"^(?P<table>\d{2})-(?P<name>[a-z][a-z0-9]{1,15})$")
ADAPTER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
SHARED_OWNER = "shared"
# Tables 80 to 99 are kept for rehearsals (dev/rehearse_room.py starts at 81): the room view and the room's
# prediction counts leave them out, so a rehearsal against the event's API never reaches the live room.
REHEARSAL_TABLES = range(80, 100)


def is_rehearsal(username_or_table: str | int | None) -> bool:
    """True for a rehearsal table (80 to 99), given a table number or a username ("81-r1")."""
    if isinstance(username_or_table, int):
        return username_or_table in REHEARSAL_TABLES
    m = re.match(r"^(\d{2})-", str(username_or_table or ""))
    return bool(m) and int(m.group(1)) in REHEARSAL_TABLES


@dataclass(frozen=True)
class User:
    """An attendee, identified by a `NN-name` username."""

    username: str
    table: int
    name: str

    def as_dict(self) -> dict[str, object]:
        return {"user": self.username, "table": self.table, "name": self.name}


def parse_username(username: str) -> tuple[int, str]:
    """Split `07-maria` into (7, "maria"); raise a 400 APIError if it does not match the format."""
    m = USERNAME_RE.match(username or "")
    if not m:
        raise APIError(
            400,
            "invalid_username",
            f"'{username}' is not a valid username. Use two digits for the table, a dash and a "
            "lowercase name, for example 07-maria.",
        )
    return int(m.group("table")), m.group("name")


def validate_adapter_name(name: str) -> str:
    """Check an adapter/run name against the SPEC regex and return it."""
    if not isinstance(name, str) or not ADAPTER_NAME_RE.match(name):
        raise APIError(
            400,
            "invalid_name",
            f"'{name}' is not a valid name. Use 1 to 48 lowercase letters, digits or dashes, "
            "starting with a letter or digit (for example 'fix-impostor-v2').",
        )
    return name


def adapter_owner(adapter_id: str) -> tuple[str, str] | None:
    """Split an adapter id into (owner, name), or None if it is not shaped like one."""
    owner, sep, name = adapter_id.partition("/")
    if not sep or not ADAPTER_NAME_RE.match(name):
        return None
    if owner == SHARED_OWNER or USERNAME_RE.match(owner):
        return owner, name
    return None


def table_of(username: str) -> int | None:
    """The table number of a username, or None if it is not a username."""
    m = USERNAME_RE.match(username)
    return int(m.group("table")) if m else None


def can_use_adapter(user: User, adapter_id: str) -> bool:
    """A user may use shared adapters, their own and their tablemates' (same table number)."""
    parts = adapter_owner(adapter_id)
    if parts is None:
        return False
    owner, _ = parts
    if owner == SHARED_OWNER:
        return True
    return table_of(owner) == user.table


class UserStore:
    """Users and their bearer tokens, cached in memory for fast authentication."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._by_token: dict[str, User] = {}

    def mint(self, username: str, max_users: int | None = None) -> tuple[User, str]:
        """Create the user if needed and return (user, token). Idempotent: same token on repeat.

        A new username beyond `max_users` people is refused with 403 "The event is full."
        """
        table, name = parse_username(username)
        row = self.db.one("SELECT token FROM users WHERE username = ?", (username,))
        if row is None and max_users is not None and self.count() >= max_users:
            raise APIError(403, "event_full", "The event is full.")
        if row is None:
            token = "wsu-" + secrets.token_urlsafe(24)
            self.db.run(
                "INSERT INTO users(username, table_no, name, token, created_at) VALUES (?,?,?,?,?)",
                (username, table, name, token, now_iso()),
            )
        else:
            token = row["token"]
        user = User(username, table, name)
        self._by_token[token] = user
        return user, token

    def by_token(self, token: str) -> User | None:
        """Look a user up by bearer token."""
        if not token:
            return None
        user = self._by_token.get(token)
        if user is not None:
            return user
        row = self.db.one("SELECT username, table_no, name, token FROM users WHERE token = ?", (token,))
        if row is None or not hmac.compare_digest(row["token"].encode(), token.encode()):
            return None
        user = User(row["username"], row["table_no"], row["name"])
        self._by_token[token] = user
        return user

    def count(self) -> int:
        """People enrolled: table 00 (the organisers and their service accounts) does not count."""
        return int(self.db.scalar("SELECT COUNT(*) FROM users WHERE table_no != 0") or 0)

    def list(self) -> list[dict[str, object]]:
        rows = self.db.all("SELECT username, table_no, created_at FROM users ORDER BY username")
        return [{"user": r["username"], "table": r["table_no"], "created_at": r["created_at"]} for r in rows]
