"""What happens before each person's JupyterLab starts (JupyterHub's pre_spawn_hook).

1. Make sure the Unix user `ws-<username>` exists (systemd mode) or the home folder exists
   (simple mode).
2. On the very first start only (recorded in root-owned state), copy the workshop content into
   the home folder, without following symlinks.
3. Ask the workshop API for this person's token (`POST /admin/users`, idempotent).
4. Put WORKSHOP_TOKEN, WORKSHOP_API_URL, WORKSHOP_USER, WORKSHOP_TABLE and
   WORKSHOP_CONTENT_DIR into the server's environment.
"""

from __future__ import annotations

import asyncio
import os
import pwd
import shutil
import stat
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from workshop_hub.settings import RESERVED_MESSAGE, RESERVED_TABLE, HubSettings, parse_username, unix_name

# useradd takes a lock on /etc/passwd; many people starting at once must take turns.
_useradd_lock = asyncio.Lock()


class SpawnError(RuntimeError):
    """A plain-English reason the server could not start (shown on the spawn page)."""


@dataclass
class UnixUser:
    name: str
    home: str
    uid: int | None
    gid: int | None


def lookup_user(name: str) -> UnixUser | None:
    """The Unix user, or None if it does not exist."""
    try:
        entry = pwd.getpwnam(name)
    except KeyError:
        return None
    return UnixUser(entry.pw_name, entry.pw_dir, entry.pw_uid, entry.pw_gid)


def ensure_unix_user(
    name: str,
    comment: str,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    lookup: Callable[[str], UnixUser | None] = lookup_user,
) -> UnixUser:
    """Create the Unix user with a private home folder if it is missing; return it."""
    user = lookup(name)
    if user is not None:
        return user
    result = run(
        ["useradd", "--create-home", "--shell", "/bin/bash", "--comment", comment, name],
        capture_output=True,
        text=True,
    )
    user = lookup(name)
    if user is None:
        detail = (result.stderr or result.stdout or "").strip()
        raise SpawnError(f"Could not create the Unix user {name}: {detail or 'useradd failed'}")
    os.chmod(user.home, 0o750)  # people cannot read each other's work
    return user


def _is_real_dir(path: str) -> bool:
    """True if path is a directory and not a symlink (never follows a link)."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except FileNotFoundError:
        return False


def _make_dir(path: str, uid: int | None, gid: int | None) -> bool:
    """Create path (not following links). False if something other than a real dir is there."""
    try:
        os.mkdir(path, 0o755)
        _chown(path, uid, gid)
        return True
    except FileExistsError:
        return _is_real_dir(path)


def _copy_file(src: str, dest: str, uid: int | None, gid: int | None) -> bool:
    """Copy src to a NEW file dest. Refuses to overwrite or to follow a symlink at dest."""
    try:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
        shutil.copyfileobj(inp, out)
        if uid is not None and gid is not None:
            os.fchown(out.fileno(), uid, gid)
        os.fchmod(out.fileno(), 0o644)
    return True


def spawn_marker(settings_dir: str, username: str) -> str:
    """Root-owned file that records that this person's content was copied (once, ever)."""
    return os.path.join(settings_dir, username)


def copy_content_once(
    src: str, home: str, marker: str, uid: int | None = None, gid: int | None = None
) -> bool:
    """Copy src into home the first time this person's server starts; never again.

    `marker` lives in root-owned state (not in the home folder), so a person cannot make the
    hub copy again after they have had access to their home. The copy never follows or
    replaces a symlink and never overwrites a file. Returns True if it copied.
    Later content arrives through ws.update_notebooks(), which runs as the person.
    """
    if os.path.lexists(marker):
        return False
    if not _is_real_dir(home):
        os.makedirs(home, exist_ok=True)
        _chown(home, uid, gid)
    if not _is_real_dir(home):
        raise SpawnError(f"{home} is not a folder.")
    src_real = os.path.realpath(src)
    clean = True  # no symlink or unexpected entry met on the way
    if os.path.isdir(src_real):
        for root, dirs, files in os.walk(src_real):
            rel = os.path.relpath(root, src_real)
            dest_root = home if rel == "." else os.path.join(home, rel)
            if dest_root != home and not _make_dir(dest_root, uid, gid):
                clean = False
                dirs[:] = []  # something odd is in the way: skip this whole subtree
                continue
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ipynb_checkpoints")]
            for fname in files:
                if not _copy_file(os.path.join(root, fname), os.path.join(dest_root, fname), uid, gid):
                    clean = False
        # Record what was delivered, so ws.update_notebooks() can later tell untouched files
        # (safe to replace) from files the person edited (kept; the new version goes next to it).
        manifest_dir = os.path.join(home, ".workshop")
        if clean and not os.path.islink(manifest_dir):
            from workshop.notebooks import record_manifest

            record_manifest(src_real, home)
            if _is_real_dir(manifest_dir):
                _chown(manifest_dir, uid, gid)
                for fname in os.listdir(manifest_dir):
                    _chown(os.path.join(manifest_dir, fname), uid, gid)
    os.makedirs(os.path.dirname(marker), mode=0o700, exist_ok=True)
    with open(marker, "w") as f:
        f.write(os.path.basename(src_real) + "\n")
    return True


def _chown(path: str, uid: int | None, gid: int | None) -> None:
    if uid is not None and gid is not None:
        os.lchown(path, uid, gid)  # lchown: never follows a symlink


async def mint_user_token(
    api_url: str,
    admin_token: str,
    username: str,
    transport: httpx.AsyncBaseTransport | None = None,
    attempts: int = 5,
    backoff_s: float = 1.0,
) -> dict:
    """POST /admin/users and return {user, table, token}. Retries while the API is starting."""
    if not admin_token:
        raise SpawnError("ADMIN_TOKEN is not set on the hub, so it cannot get your workshop token.")
    last = ""
    async with httpx.AsyncClient(
        base_url=api_url, transport=transport, timeout=10.0, trust_env=False
    ) as client:
        for attempt in range(attempts):
            try:
                response = await client.post(
                    "/admin/users",
                    json={"username": username},
                    headers={"Authorization": f"Bearer {admin_token}"},
                )
                if response.status_code == 200:
                    body = response.json()
                    if body.get("token"):
                        return body
                    last = "the answer had no token"
                elif 400 <= response.status_code < 500:
                    raise SpawnError(
                        f"The workshop service refused {username} "
                        f"(HTTP {response.status_code}): {response.text[:200]}"
                    )
                else:
                    last = f"HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            if attempt < attempts - 1:
                await asyncio.sleep(backoff_s * 2**attempt)
    raise SpawnError(f"The workshop service at {api_url} is not answering ({last}). Tell a host.")


def make_pre_spawn_hook(
    settings: HubSettings,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    lookup: Callable[[str], UnixUser | None] = lookup_user,
    transport: httpx.AsyncBaseTransport | None = None,
    backoff_s: float = 1.0,
):
    """Build the pre_spawn_hook for these settings. Arguments after settings are for tests."""

    async def pre_spawn_hook(spawner) -> None:
        username = spawner.user.name
        parsed = parse_username(username)
        if parsed is None:
            raise SpawnError(f"{username} is not a workshop username (NN-name).")
        table, _name = parsed
        if table == RESERVED_TABLE and not getattr(spawner.user, "admin", False):
            raise SpawnError(RESERVED_MESSAGE)

        if settings.spawner == "systemd":
            async with _useradd_lock:
                user = await asyncio.to_thread(
                    ensure_unix_user, unix_name(username), f"workshop {username}", run, lookup
                )
            home, uid, gid = user.home, user.uid, user.gid
        else:
            home = getattr(spawner, "home_dir", None) or os.path.join(
                settings.simple_home_root, username
            )
            uid = gid = None
        marker = spawn_marker(settings.spawned_dir, username)
        copied = await asyncio.to_thread(copy_content_once, settings.content_dir, home, marker, uid, gid)
        if copied:
            spawner.log.info("Copied workshop content into %s for %s", home, username)

        minted = await mint_user_token(
            settings.api_url, settings.admin_token, username, transport=transport, backoff_s=backoff_s
        )
        # Assign a new dict: the configured dict can be shared between spawners.
        spawner.environment = {
            **spawner.environment,
            "WORKSHOP_TOKEN": minted["token"],
            "WORKSHOP_API_URL": settings.api_url,
            "WORKSHOP_USER": username,
            "WORKSHOP_TABLE": str(table),
            "WORKSHOP_CONTENT_DIR": settings.content_dir,
        }

    return pre_spawn_hook
