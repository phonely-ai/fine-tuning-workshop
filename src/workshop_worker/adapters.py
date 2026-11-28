"""The adapter cache on disk: safe unpacking, validation, versioned directories and LRU cleanup.

Layout: `ADAPTER_DIR/<safe id>--<digest>/` holds `adapter_config.json`, the weights and
`.workshop-adapter.json` (the adapter id). Each new version of an adapter gets a new directory,
so vLLM can reload it in place from a new path without reusing cached state from the old one.
The `.workshop-adapter.json` file's mtime is the adapter's last use, for LRU eviction.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

META = ".workshop-adapter.json"
WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
MAX_UNPACKED_BYTES = 4 * 1024**3
MAX_MEMBERS = 256  # an adapter folder holds a handful of files


class AdapterError(ValueError):
    """An adapter archive or directory is not usable."""


@dataclass
class Entry:
    """One adapter on disk."""

    adapter_id: str
    path: Path
    last_used: float


def safe_name(adapter_id: str) -> str:
    """A directory-name-safe version of an adapter id such as `07-maria/hindsight`."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", adapter_id).strip("._") or "adapter"


def safe_extract(archive: bytes, dest: Path) -> None:
    """Unpack a tar(.gz) archive into `dest`, refusing links, devices, absolute paths and `..`, and
    archives with too many entries or too many bytes (counted while reading, before anything is written)."""
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
            members = []
            for m in tar:
                members.append(m)
                if len(members) > MAX_MEMBERS:
                    raise AdapterError(f"archive has more than {MAX_MEMBERS} entries")
                name = m.name
                parts = Path(name).parts
                if name.startswith(("/", "\\")) or ".." in parts:
                    raise AdapterError(f"archive member {name!r} points outside the adapter directory")
                if not (m.isfile() or m.isdir()):
                    raise AdapterError(f"archive member {name!r} is not a regular file or directory")
                total += max(m.size, 0)
                if total > MAX_UNPACKED_BYTES:
                    raise AdapterError("archive unpacks to more than 4 GB")
            tar.extractall(dest, members=members, filter="data")
    except (tarfile.TarError, EOFError, OSError) as e:
        raise AdapterError(f"cannot unpack adapter archive: {e}") from None


def find_adapter_root(directory: Path) -> Path:
    """The directory that holds adapter_config.json: `directory` itself or its single subdirectory."""
    if (directory / "adapter_config.json").is_file():
        return directory
    candidates = [p.parent for p in directory.glob("*/adapter_config.json")]
    if len(candidates) == 1:
        return candidates[0]
    raise AdapterError("archive has no adapter_config.json at its top level or in one top-level folder")


def validate_adapter(root: Path, base_model: str, max_rank: int) -> dict:
    """Check adapter_config.json and the weights; point the config at `base_model` if it names another path.

    Returns the (possibly rewritten) adapter config.
    """
    try:
        config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AdapterError(f"adapter_config.json is unreadable: {e}") from None
    if not isinstance(config, dict):
        raise AdapterError("adapter_config.json is not a JSON object")
    if config.get("peft_type") != "LORA":
        raise AdapterError(f"adapter peft_type is {config.get('peft_type')!r}, not 'LORA'")
    rank = config.get("r")
    if isinstance(rank, int) and rank > max_rank:
        raise AdapterError(f"adapter rank {rank} is above the server's maximum ({max_rank})")
    if not any((root / w).is_file() for w in WEIGHT_FILES):
        raise AdapterError("adapter has no adapter_model.safetensors")
    if config.get("base_model_name_or_path") != base_model:
        # A local path or another spelling of the same model: vLLM wants the hub id.
        config["base_model_name_or_path"] = base_model
        (root / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def make_tarball(directory: Path, files: list[str] | None = None) -> bytes:
    """tar.gz the adapter files with the files at the archive's top level."""
    names = files or sorted(p.name for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in names:
            tar.add(directory / name, arcname=name)
    return buf.getvalue()


class AdapterStore:
    """Adapters on local disk, at most `max_keep` of them (least recently used go first)."""

    def __init__(self, root: Path, max_keep: int = 48) -> None:
        self.root = Path(root)
        self.max_keep = max(1, max_keep)
        self.entries: dict[str, Entry] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self.scan()

    # -- bookkeeping ------------------------------------------------------------------------

    def scan(self) -> None:
        """Rebuild the index from disk; delete leftovers (temp folders, stale versions)."""
        self.entries.clear()
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            meta = d / META
            try:
                adapter_id = json.loads(meta.read_text(encoding="utf-8"))["id"]
                last_used = meta.stat().st_mtime
            except (OSError, ValueError, KeyError, TypeError):
                shutil.rmtree(d, ignore_errors=True)  # temp folder or half-written install
                continue
            old = self.entries.get(adapter_id)
            if old and old.last_used >= last_used:
                shutil.rmtree(d, ignore_errors=True)
                continue
            if old:
                shutil.rmtree(old.path, ignore_errors=True)
            self.entries[adapter_id] = Entry(adapter_id, d, last_used)

    def path(self, adapter_id: str) -> Path | None:
        """Local directory of an adapter, if it is on disk."""
        e = self.entries.get(adapter_id)
        return e.path if e and e.path.is_dir() else None

    def touch(self, adapter_id: str) -> None:
        """Mark an adapter as just used."""
        e = self.entries.get(adapter_id)
        if e is None:
            return
        e.last_used = time.time()
        try:
            os.utime(e.path / META, (e.last_used, e.last_used))
        except OSError:
            pass

    def remove(self, adapter_id: str) -> None:
        """Delete an adapter from disk."""
        e = self.entries.pop(adapter_id, None)
        if e is not None:
            shutil.rmtree(e.path, ignore_errors=True)

    def eviction_candidates(self, keep: set[str] | None = None) -> list[str]:
        """Adapter ids to delete so that at most `max_keep` remain (oldest first), never those in `keep`."""
        keep = keep or set()
        excess = len(self.entries) - self.max_keep
        if excess <= 0:
            return []
        ordered = sorted(self.entries.values(), key=lambda e: e.last_used)
        return [e.adapter_id for e in ordered if e.adapter_id not in keep][:excess]

    # -- installing -------------------------------------------------------------------------

    def _install(self, adapter_id: str, staged_root: Path, digest: str) -> tuple[Path, Path | None]:
        target = self.root / f"{safe_name(adapter_id)}--{digest[:12]}"
        old = self.entries.get(adapter_id)
        if target.exists():
            shutil.rmtree(target)
        (staged_root / META).write_text(json.dumps({"id": adapter_id, "installed_at": time.time()}))
        os.replace(staged_root, target)
        self.entries[adapter_id] = Entry(adapter_id, target, time.time())
        previous = old.path if old and old.path != target else None
        return target, previous

    def install_archive(
        self, adapter_id: str, archive: bytes, base_model: str, max_rank: int
    ) -> tuple[Path, Path | None]:
        """Unpack and validate a tar.gz; returns (new path, previous version's path or None).

        The previous version's directory is left in place: delete it with `discard` once vLLM
        has switched to the new path.
        """
        digest = hashlib.sha256(archive).hexdigest()
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
        try:
            safe_extract(archive, tmp)
            root = find_adapter_root(tmp)
            validate_adapter(root, base_model, max_rank)
            if root != tmp:
                staged = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
                staged.rmdir()
                os.replace(root, staged)
                shutil.rmtree(tmp, ignore_errors=True)
                tmp = staged
            return self._install(adapter_id, tmp, digest)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    def install_directory(
        self, adapter_id: str, source: Path, base_model: str, max_rank: int
    ) -> tuple[Path, Path | None]:
        """Copy a freshly trained adapter directory into the store (same return as install_archive)."""
        validate_adapter(source, base_model, max_rank)
        h = hashlib.sha256()
        for p in sorted(source.iterdir()):
            if p.is_file():
                h.update(p.name.encode())
                h.update(str(p.stat().st_size).encode())
        h.update(str(time.time_ns()).encode())
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
        try:
            for p in source.iterdir():
                if p.is_file() and not p.name.startswith("."):
                    shutil.copy2(p, tmp / p.name)
            return self._install(adapter_id, tmp, h.hexdigest())
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    @staticmethod
    def discard(path: Path | None) -> None:
        """Delete an old version directory returned by an install."""
        if path is not None:
            shutil.rmtree(path, ignore_errors=True)
