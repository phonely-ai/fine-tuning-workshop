"""WorkshopAuthenticator: the first login for a new username sets its password.

Attendees have no accounts before the event. They type `NN-name` (table number and first name)
and any password. The first login with a new name stores a salted scrypt hash of that password
in a JSON file; later logins with that name must use the same password. Admin users (from
config) log in with the admin password instead, so nobody can claim an admin name first. Table-00
names belong to the organisers (their admin login and the service accounts the operator commands
create): any other table-00 login is refused.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
from datetime import UTC, datetime

from jupyterhub.auth import Authenticator
from tornado import web
from traitlets import Integer, Unicode, default

from workshop_hub.settings import LOGIN_MESSAGE, RESERVED_MESSAGE, USERNAME_RE, is_reserved

# scrypt cost: about 50 ms and 16 MB per hash. Hashing runs in a thread so 150 people logging in
# at once do not block the hub's event loop.
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2**14, 8, 1, 32

BAD_USERNAME = (
    "Use your two-digit table number, a dash and your first name in lowercase letters, "
    "for example 07-maria."
)


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Return a self-describing salted scrypt hash: scrypt$n$r$p$salt_hex$hash_hex."""
    salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a hash made by hash_password. Constant-time compare."""
    try:
        kind, n, r, p, salt_hex, hash_hex = stored.split("$")
        if kind != "scrypt":
            return False
        expected = bytes.fromhex(hash_hex)
        digest = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


class PasswordStore:
    """Username -> password hash, kept in one JSON file (mode 0600), written atomically."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            with open(self.path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def get(self, username: str) -> str | None:
        """The stored hash for username, or None if the name is new."""
        with self._lock:
            entry = self._load().get(username)
        return entry["hash"] if entry else None

    def count(self) -> int:
        """How many names have a password."""
        with self._lock:
            return len(self._load())

    def _write(self, users: dict) -> None:
        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".hub-users.")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(users, f, indent=1, sort_keys=True)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def set_if_absent(self, username: str, password_hash: str) -> bool:
        """Store the hash unless the name already has one. Returns True if it was stored."""
        with self._lock:
            users = self._load()
            if username in users:
                return False
            users[username] = {"hash": password_hash, "created_at": datetime.now(UTC).isoformat()}
            self._write(users)
            return True

    def delete(self, username: str) -> bool:
        """Forget a user's password so their next login sets a new one (password reset)."""
        with self._lock:
            users = self._load()
            if users.pop(username, None) is None:
                return False
            self._write(users)
            return True


class WorkshopAuthenticator(Authenticator):
    """Username `NN-name`; first login sets the password; admins use the admin password."""

    users_file = Unicode(
        "/var/lib/workshop/hub-users.json", help="JSON file with the password hashes."
    ).tag(config=True)
    admin_password = Unicode(
        "", help="Password for admin users. Empty: admins set theirs on first login too."
    ).tag(config=True)
    min_password_length = Integer(4, help="Shortest password accepted on first login.").tag(config=True)
    max_users = Integer(
        300, help="Most names that may enrol (first logins beyond it are refused). Admins do not count."
    ).tag(config=True)

    @default("allow_all")
    def _allow_all_default(self):
        # Any well-formed NN-name may log in; authenticate() checks the form.
        return True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._first_login_lock = asyncio.Lock()
        self._store: PasswordStore | None = None

    @property
    def store(self) -> PasswordStore:
        if self._store is None or self._store.path != self.users_file:
            self._store = PasswordStore(self.users_file)
        return self._store

    def normalize_username(self, username: str) -> str:
        return super().normalize_username(username.strip())

    async def authenticate(self, handler, data):
        """Return {"name": username} on success, None on a wrong password.

        Raises a 403 with a plain-English message (shown on the login page) for a badly
        formed username or a too-short first password.
        """
        username = self.normalize_username(data.get("username") or "")
        password = data.get("password") or ""
        if not USERNAME_RE.match(username):
            raise web.HTTPError(403, BAD_USERNAME)
        if not password:
            raise web.HTTPError(403, "Type a password.")

        if username in self.admin_users and self.admin_password:
            ok = hmac.compare_digest(password.encode(), self.admin_password.encode())
            if not ok:
                self.log.warning("Wrong admin password for %s", username)
                return None
            return {"name": username, "admin": True}
        if is_reserved(username):
            # Organisers' service accounts (00-organiser, 00-d...) and any admin name without the admin
            # password: nobody may claim them, at first login or later.
            self.log.warning("Refused a login for the reserved name %s", username)
            raise web.HTTPError(403, RESERVED_MESSAGE)

        stored = await asyncio.to_thread(self.store.get, username)
        if stored is None:
            async with self._first_login_lock:
                # Check again under the lock: two first logins for one name at the same moment.
                stored = await asyncio.to_thread(self.store.get, username)
                if stored is None:
                    if await asyncio.to_thread(self.store.count) >= self.max_users:
                        self.log.warning("Enrolment full (%d names); refused %s", self.max_users, username)
                        raise web.HTTPError(
                            403,
                            f"The workshop is full ({self.max_users} people have signed in). "
                            "If you signed in before, check your name. Otherwise ask a host.",
                        )
                    if len(password) < self.min_password_length:
                        raise web.HTTPError(
                            403,
                            f"{username} is new. Pick a password of at least "
                            f"{self.min_password_length} characters.",
                        )
                    new_hash = await asyncio.to_thread(hash_password, password)
                    await asyncio.to_thread(self.store.set_if_absent, username, new_hash)
                    self.log.info("First login for %s: password set", username)
                    return {"name": username}

        if await asyncio.to_thread(verify_password, password, stored):
            return {"name": username}
        self.log.warning("Wrong password for %s", username)
        raise web.HTTPError(
            403,
            f"Wrong password for {username}. If this is not you, add a letter to your name "
            "(for example 07-mariab). If you forgot it, ask a host to reset it.",
        )


__all__ = ["LOGIN_MESSAGE", "PasswordStore", "WorkshopAuthenticator", "hash_password", "verify_password"]
