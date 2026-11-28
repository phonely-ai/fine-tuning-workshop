"""Training-data uploads: validation and storage (SPEC.md, `POST /v1/files`)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .db import Database
from .errors import APIError
from .timeutil import new_id, now_iso

MAX_BYTES = 20 * 1024 * 1024
MAX_LINES = 20_000


@dataclass
class CheckedFile:
    """The result of checking an upload: line count and the first training-format problem, if any."""

    lines: int
    problem: str | None


def _training_problem(obj: dict[str, Any], line_no: int) -> str | None:
    """Return a one-line description of why this example is not prompt-completion data, or None."""
    prompt, completion = obj.get("prompt"), obj.get("completion")
    if not isinstance(prompt, list) or not isinstance(completion, list):
        return (
            f"Line {line_no} is not a training example: each line needs a 'prompt' list and a "
            "'completion' list of chat messages."
        )
    if not completion:
        return f"Line {line_no} has an empty 'completion'; it needs at least one assistant message."
    for msg in prompt + completion:
        if not isinstance(msg, dict) or "role" not in msg:
            return f"Line {line_no} has a message without a 'role'."
    if any(m.get("role") != "assistant" for m in completion):
        return f"Line {line_no}: every message in 'completion' must have role 'assistant'."
    return None


def check_jsonl(data: bytes) -> CheckedFile:
    """Check an upload is JSONL with one JSON object per line, within the size and line caps.

    Blank lines are ignored. Raises a 400 APIError for anything that is not acceptable at all;
    returns the first training-format problem (or None) so that training can refuse it later
    with a helpful message while the file itself is still stored.
    """
    if len(data) > MAX_BYTES:
        raise APIError(413, "file_too_large", f"The file is {len(data) / 1e6:.1f} MB; the limit is 20 MB.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise APIError(400, "invalid_file", f"The file is not UTF-8 text (byte {exc.start}).") from None
    lines = 0
    problem: str | None = None
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        lines += 1
        if lines > MAX_LINES:
            raise APIError(400, "too_many_lines", f"The file has more than {MAX_LINES:,} lines; that is the limit.")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise APIError(400, "invalid_file", f"Line {line_no} is not valid JSON: {exc.msg}.") from None
        if not isinstance(obj, dict):
            raise APIError(400, "invalid_file", f"Line {line_no} is JSON but not an object ({{...}}).")
        if problem is None:
            problem = _training_problem(obj, line_no)
    if lines == 0:
        raise APIError(400, "empty_file", "The file is empty; it needs at least one JSON line.")
    return CheckedFile(lines=lines, problem=problem)


def clean_filename(name: str | None) -> str:
    """Keep only a safe base name for display."""
    base = os.path.basename(name or "") or "data.jsonl"
    base = re.sub(r"[^A-Za-z0-9._ ()-]", "_", base)
    return base[:100]


def public_file(row: dict[str, Any]) -> dict[str, Any]:
    """The file object returned to users."""
    return {
        "id": row["id"],
        "filename": row["filename"],
        "bytes": row["bytes"],
        "lines": row["lines"],
        "created_at": row["created_at"],
    }


class FileStore:
    """Uploaded JSONL files: rows in SQLite, bytes under DATA_DIR/files."""

    def __init__(self, db: Database, root: Path) -> None:
        self.db = db
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._reserved: dict[str, int] = {}  # bytes of uploads being checked right now, per person
        self._quota_lock = threading.Lock()

    def path(self, file_id: str) -> Path:
        return self.root / f"{file_id}.jsonl"

    def save(self, owner: str, filename: str | None, data: bytes, checked: CheckedFile | None = None) -> dict[str, Any]:
        """Validate (unless already checked) and store an upload; return the stored row."""
        checked = checked or check_jsonl(data)
        file_id = new_id("file-")
        tmp = self.path(file_id).with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(self.path(file_id))
        row = {
            "id": file_id,
            "owner": owner,
            "filename": clean_filename(filename),
            "bytes": len(data),
            "lines": checked.lines,
            "problem": checked.problem,
            "created_at": now_iso(),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        self.db.run(
            "INSERT INTO files(id, owner, filename, bytes, lines, problem, created_at, sha256)"
            " VALUES (?,?,?,?,?,?,?,?)",
            tuple(row.values()),
        )
        return row

    def sha256(self, row: dict[str, Any]) -> str | None:
        """The content hash of an upload (computed and stored now for files saved before hashes
        existed). None if the stored bytes are missing."""
        if row.get("sha256"):
            return str(row["sha256"])
        try:
            digest = hashlib.sha256(self.path(row["id"]).read_bytes()).hexdigest()
        except OSError:
            return None
        self.db.run("UPDATE files SET sha256 = ? WHERE id = ?", (digest, row["id"]))
        return digest

    def stored_bytes(self, owner: str) -> int:
        """How many bytes of uploads this person has stored."""
        return int(self.db.scalar("SELECT COALESCE(SUM(bytes), 0) FROM files WHERE owner = ?", (owner,)) or 0)

    def check_quota(self, owner: str, new_bytes: int, quota: int) -> None:
        """Refuse an upload that would take this person over their stored-upload quota (counting
        uploads of theirs that are being checked right now)."""
        used = self.stored_bytes(owner) + self._reserved.get(owner, 0)
        if used + new_bytes > quota:
            raise APIError(
                413,
                "upload_quota",
                f"You have {used / 1e6:.0f} MB of uploads stored and this file is {new_bytes / 1e6:.1f} MB; "
                f"the limit is {quota // (1024 * 1024)} MB per person. Reuse an earlier file id "
                "(ws.train accepts one) instead of uploading the same data again.",
            )

    @contextlib.contextmanager
    def reserve(self, owner: str, new_bytes: int, quota: int) -> Iterator[None]:
        """Check the quota and hold ``new_bytes`` of it for this upload in one step, until the upload is
        saved or refused: two uploads at once cannot both slip under the limit."""
        with self._quota_lock:
            self.check_quota(owner, new_bytes, quota)
            self._reserved[owner] = self._reserved.get(owner, 0) + new_bytes
        try:
            yield
        finally:
            with self._quota_lock:
                left = self._reserved.get(owner, 0) - new_bytes
                if left > 0:
                    self._reserved[owner] = left
                else:
                    self._reserved.pop(owner, None)

    def get(self, file_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM files WHERE id = ?", (file_id,))

    def list_for(self, owner: str) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM files WHERE owner = ? ORDER BY created_at DESC, rowid DESC", (owner,))
