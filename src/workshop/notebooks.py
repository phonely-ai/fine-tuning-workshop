"""Bring new or changed workshop content into the home folder without touching anyone's edits.

The organisers publish content to WORKSHOP_CONTENT_DIR (default /opt/workshop/content/current).
A manifest in ~/.workshop/content-manifest.json remembers, for each file, the checksum of the
version last delivered and of what was written to each path. A file is overwritten only if it
is still exactly what we wrote there; otherwise the new version goes next to it as
"<name> (updated).ipynb" (or "(updated 2)", ...).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

DEFAULT_CONTENT_DIR = "/opt/workshop/content/current"
_SKIP_DIRS = {".ipynb_checkpoints", "__pycache__", ".git"}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_path(home: Path) -> Path:
    return home / ".workshop" / "content-manifest.json"


def _load_manifest(home: Path) -> dict[str, dict[str, str]]:
    try:
        data = json.loads(_manifest_path(home).read_text())
    except (OSError, ValueError):
        data = {}
    return {"delivered": dict(data.get("delivered") or {}), "written": dict(data.get("written") or {})}


def _save_manifest(home: Path, manifest: dict[str, dict[str, str]]) -> None:
    path = _manifest_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(path)


def _content_files(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if not name.startswith("."):
                out.append(Path(dirpath) / name)
    return out


def _candidates(rel: Path) -> list[Path]:
    """The path itself, then "<stem> (updated)<suffix>", "(updated 2)", ..."""
    out = [rel]
    for n in range(1, 50):
        tag = " (updated)" if n == 1 else f" (updated {n})"
        out.append(rel.with_name(f"{rel.stem}{tag}{rel.suffix}"))
    return out


def update_notebooks(content_dir: str | os.PathLike[str] | None = None,
                     home: str | os.PathLike[str] | None = None, *, quiet: bool = False) -> list[str]:
    """Copy new or changed workshop files into the home folder. Returns the paths written (relative).

    Never overwrites a file the attendee edited: the new version is written next to it as
    "<name> (updated).ipynb" instead.
    """
    src_root = Path(content_dir or os.environ.get("WORKSHOP_CONTENT_DIR", DEFAULT_CONTENT_DIR))
    home_dir = Path(home or Path.home())
    if not src_root.is_dir():
        if not quiet:
            print(f"No workshop content found at {src_root}.")
        return []
    manifest = _load_manifest(home_dir)
    written: list[str] = []
    for src in _content_files(src_root):
        rel = src.relative_to(src_root)
        key = rel.as_posix()
        new_hash = _sha(src)
        if manifest["delivered"].get(key) == new_hash:
            continue  # this version was already delivered (perhaps edited since): nothing to do
        for cand in _candidates(rel):
            dest = home_dir / cand
            cand_key = cand.as_posix()
            if dest.exists():
                current = _sha(dest)
                if current == new_hash:
                    manifest["written"][cand_key] = new_hash
                    break  # already there
                if manifest["written"].get(cand_key) != current:
                    continue  # edited by the attendee (or not ours): leave it alone
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".workshop-tmp")
            shutil.copyfile(src, tmp)
            tmp.replace(dest)
            manifest["written"][cand_key] = new_hash
            written.append(cand_key)
            break
        manifest["delivered"][key] = new_hash
    _save_manifest(home_dir, manifest)
    if not quiet:
        if written:
            print("Updated: " + ", ".join(written))
        else:
            print("Everything is up to date.")
    return written


def record_manifest(content_dir: str | os.PathLike[str], home: str | os.PathLike[str]) -> None:
    """Mark the files just copied from content_dir into home as pristine (for the hub's first copy)."""
    src_root, home_dir = Path(content_dir), Path(home)
    manifest = _load_manifest(home_dir)
    for src in _content_files(src_root):
        key = src.relative_to(src_root).as_posix()
        dest = home_dir / key
        if dest.exists():
            h = _sha(src)
            if _sha(dest) == h:
                manifest["delivered"][key] = h
                manifest["written"][key] = h
    _save_manifest(home_dir, manifest)
