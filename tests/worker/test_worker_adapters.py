"""The on-disk adapter store: safe unpacking, validation, versions and LRU order."""

from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import pytest
from conftest import adapter_archive

from workshop_worker.adapters import AdapterError, AdapterStore, safe_extract

BASE = "Qwen/Qwen3-4B-Instruct-2507"


def tar_with(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for info, data in members:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return buf.getvalue()


def file_info(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil", "a/../../evil"])
def test_safe_extract_refuses_paths_outside(tmp_path: Path, name: str):
    with pytest.raises(AdapterError, match="outside"):
        safe_extract(tar_with([file_info(name, b"x")]), tmp_path)
    assert not (tmp_path.parent / "evil.txt").exists()


def test_safe_extract_refuses_links(tmp_path: Path):
    link = tarfile.TarInfo("adapter_model.safetensors")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    with pytest.raises(AdapterError, match="not a regular file"):
        safe_extract(tar_with([(link, None)]), tmp_path)


def test_safe_extract_refuses_garbage(tmp_path: Path):
    with pytest.raises(AdapterError, match="cannot unpack"):
        safe_extract(b"this is not a tarball", tmp_path)


def test_install_validates_and_rewrites_base_model(tmp_path: Path):
    store = AdapterStore(tmp_path / "store", max_keep=5)
    path, previous = store.install_archive("07-ann/x", adapter_archive(tmp_path, "07-ann/x"), BASE, 64)
    assert previous is None
    assert json.loads((path / "adapter_config.json").read_text())["base_model_name_or_path"] == BASE
    assert store.path("07-ann/x") == path
    with pytest.raises(AdapterError, match="rank 128"):
        store.install_archive("07-ann/y", adapter_archive(tmp_path, "07-ann/y", rank=128), BASE, 64)
    assert store.path("07-ann/y") is None
    assert [p.name for p in (tmp_path / "store").iterdir() if p.name.startswith(".tmp")] == []


def test_install_rejects_archive_without_config(tmp_path: Path):
    store = AdapterStore(tmp_path / "store")
    with pytest.raises(AdapterError, match="adapter_config.json"):
        store.install_archive("07-ann/x", tar_with([file_info("weights.bin", b"x")]), BASE, 64)


def test_lru_order_and_rescan(tmp_path: Path):
    store = AdapterStore(tmp_path / "store", max_keep=2)
    for name in ("t/a", "t/b", "t/c"):
        store.install_archive(name, adapter_archive(tmp_path, name), BASE, 64)
        time.sleep(0.01)
    assert store.eviction_candidates() == ["t/a"]
    store.touch("t/a")
    assert store.eviction_candidates() == ["t/b"]
    assert store.eviction_candidates(keep={"t/b"}) == ["t/c"]
    # A restart rebuilds the index from disk and removes junk.
    (tmp_path / "store" / ".tmp-half-written").mkdir()
    again = AdapterStore(tmp_path / "store", max_keep=2)
    assert sorted(again.entries) == ["t/a", "t/b", "t/c"]
    assert again.eviction_candidates() == ["t/b"]
    assert not (tmp_path / "store" / ".tmp-half-written").exists()


def test_new_version_gets_new_directory(tmp_path: Path):
    store = AdapterStore(tmp_path / "store")
    p1, _ = store.install_archive("t/a", adapter_archive(tmp_path, "t/a", marker="1"), BASE, 64)
    p2, previous = store.install_archive("t/a", adapter_archive(tmp_path, "t/a", marker="2"), BASE, 64)
    assert p1 != p2 and previous == p1 and p1.exists()
    store.discard(previous)
    assert not p1.exists() and store.path("t/a") == p2


def test_an_archive_with_too_many_entries_is_refused_before_unpacking(tmp_path):
    from workshop_worker import adapters as ad

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for i in range(ad.MAX_MEMBERS + 1):
            info = tarfile.TarInfo(f"f{i}")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ad.AdapterError, match="more than 256 entries"):
        ad.safe_extract(buf.getvalue(), dest)
    assert not any(dest.iterdir())
