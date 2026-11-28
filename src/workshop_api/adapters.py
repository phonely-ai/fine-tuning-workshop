"""Adapter archives (tar.gz of a PEFT adapter directory): validation, storage and visibility."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tarfile
from pathlib import Path
from typing import Any, BinaryIO

from .db import Database
from .errors import APIError
from .identity import SHARED_OWNER, User, adapter_owner, can_use_adapter

MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_MEMBERS = 256  # an adapter folder holds a handful of files
MAX_EXPANDED_BYTES = 4 * 1024**3


def check_archive(path: Path) -> None:
    """Refuse archives that are not tar.gz, escape their folder, use links, lack adapter_config.json,
    or hold too many entries or too many bytes once unpacked (counted while reading, entry by entry)."""
    try:
        with tarfile.open(path, "r:gz") as tar:
            has_config = False
            expanded = 0
            for count, member in enumerate(tar, start=1):
                expanded += max(member.size, 0)
                if count > MAX_MEMBERS:
                    raise APIError(400, "invalid_adapter", f"The adapter archive has more than {MAX_MEMBERS} entries.")
                if expanded > MAX_EXPANDED_BYTES:
                    raise APIError(400, "invalid_adapter", "The adapter archive unpacks to more than 4 GB.")
                name = member.name
                if name.startswith("/") or ".." in Path(name).parts:
                    raise APIError(400, "invalid_adapter", f"Archive entry '{name}' points outside the adapter folder.")
                if not (member.isfile() or member.isdir()):
                    raise APIError(400, "invalid_adapter", f"Archive entry '{name}' is a link or device; not allowed.")
                if Path(name).name == "adapter_config.json":
                    has_config = True
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise APIError(400, "invalid_adapter", f"The adapter is not a valid tar.gz archive ({exc}).") from None
    if not has_config:
        raise APIError(400, "invalid_adapter", "The adapter archive has no adapter_config.json.")


def stage_upload(src: BinaryIO, dest: Path) -> Path:
    """Copy an uploaded archive next to `dest` under a unique temporary name and validate it.

    Returns the staged path. The caller moves it onto `dest` (atomically, with os.replace) only
    once the upload is accepted, or deletes it; `dest` itself is never touched here.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(8)}.part")
    size = 0
    try:
        with open(tmp, "wb") as out:
            while chunk := src.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_ARCHIVE_BYTES:
                    raise APIError(413, "adapter_too_large", "The adapter archive is larger than 2 GB.")
                out.write(chunk)
        check_archive(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def archive_path(root: Path, adapter_id: str) -> Path:
    """Where an adapter's archive lives: DATA_DIR/adapters/<owner>/<name>.tar.gz."""
    owner, _, name = adapter_id.partition("/")
    return root / owner / f"{name}.tar.gz"


def public_adapter(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "owner": row["owner"],
        "table": row["table_no"],
        "created_at": row["created_at"],
        "job_id": row["job_id"],
        "recipe": json.loads(row["recipe"]),
        "train_key": row.get("train_key"),
        "parent": row.get("parent"),  # the adapter its training started from (None: a new adapter)
    }


def file_sha256(path: str | os.PathLike[str]) -> str:
    """sha256 of a file, read in chunks (adapter archives can be hundreds of MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def starting_adapter(db: Database, user: User, adapter_id: str) -> dict[str, Any]:
    """The adapter row a training run may continue from: it exists, its archive is on disk, and the
    person may use it (shared, their own or a tablemate's: the rules of chat). Plain-English 4xx otherwise."""
    if adapter_owner(adapter_id) is None:
        raise APIError(400, "invalid_recipe", f"'{adapter_id}' is not an adapter id. Use one from ws.adapters(), "
                                              "for example 'shared/live'.")
    if not can_use_adapter(user, adapter_id):
        raise APIError(403, "forbidden", f"You cannot start from '{adapter_id}': it belongs to another table.")
    row = db.one("SELECT * FROM adapters WHERE id = ?", (adapter_id,))
    if row is None:
        raise APIError(404, "adapter_not_found", f"There is no adapter called '{adapter_id}' to start from (yet). "
                                                 "Use an id from ws.adapters().")
    if not row["path"] or not os.path.isfile(row["path"]):
        raise APIError(404, "adapter_not_found", f"The archive of '{adapter_id}' is missing, so training cannot "
                                                 "start from it. Ask an organiser.")
    return row


def adapter_identity(db: Database, row: dict[str, Any]) -> str:
    """What a training run that starts from this adapter starts from, for the training-cache key.

    A trained adapter's training key names its inputs exactly (an adapter from the cache shares the
    key and the archive of the run it reuses). An adapter without one (a shared adapter the organisers
    uploaded or promoted) is named by its archive's checksum, computed once and stored.
    """
    if row.get("train_key"):
        return f"train:{row['train_key']}"
    digest = row.get("archive_sha256")
    if not digest:
        digest = file_sha256(row["path"])
        db.run("UPDATE adapters SET archive_sha256 = ? WHERE id = ?", (digest, row["id"]))
    return f"sha256:{digest}"


def archive_digest(db: Database, row: dict[str, Any]) -> str:
    """The sha256 of an adapter's archive as it is now: stored for shared adapters (set whenever they are
    published), computed once and stored for trained ones (their archives never change)."""
    digest = row.get("archive_sha256")
    if not digest:
        digest = file_sha256(row["path"])
        db.run("UPDATE adapters SET archive_sha256 = ? WHERE id = ?", (digest, row["id"]))
    return digest


def lora_shape(row: dict[str, Any]) -> tuple[int, int] | None:
    """(rank, alpha) of an adapter: from its training recipe, else from its archive's adapter_config.json."""
    try:
        recipe = json.loads(row.get("recipe") or "{}")
    except ValueError:
        recipe = {}
    if isinstance(recipe, dict) and isinstance(recipe.get("lora_rank"), int) and isinstance(recipe.get("lora_alpha"), int):
        return recipe["lora_rank"], recipe["lora_alpha"]
    try:
        with tarfile.open(row["path"], "r:gz") as tar:
            for member in tar:
                if member.isfile() and Path(member.name).name == "adapter_config.json":
                    f = tar.extractfile(member)
                    config = json.loads(f.read()) if f is not None else {}
                    rank, alpha = config.get("r"), config.get("lora_alpha")
                    if isinstance(rank, int):
                        return rank, int(alpha) if isinstance(alpha, (int, float)) else 2 * rank
                    return None
    except (tarfile.TarError, OSError, EOFError, ValueError):
        return None
    return None


def visible_adapters(db: Database, user: User) -> list[dict[str, Any]]:
    """Shared adapters, plus own and tablemates' adapters, newest first."""
    rows = db.all(
        "SELECT * FROM adapters WHERE owner = ? OR table_no = ? ORDER BY created_at DESC, id",
        (SHARED_OWNER, user.table),
    )
    return [public_adapter(r) for r in rows]
