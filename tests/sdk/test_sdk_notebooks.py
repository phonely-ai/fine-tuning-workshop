"""ws.update_notebooks(): new content arrives, edited files are never overwritten."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from workshop.notebooks import record_manifest, update_notebooks


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    content, home = tmp_path / "content", tmp_path / "home"
    (content / "notebooks").mkdir(parents=True)
    (content / "data").mkdir()
    home.mkdir()
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 1}')
    (content / "data" / "logs.jsonl").write_text("{}\n")
    (content / ".ipynb_checkpoints").mkdir()
    (content / ".ipynb_checkpoints" / "junk.ipynb").write_text("x")
    return content, home


def test_first_run_copies_everything(dirs: tuple[Path, Path]) -> None:
    content, home = dirs
    written = update_notebooks(content, home, quiet=True)
    assert sorted(written) == ["data/logs.jsonl", "notebooks/01_start.ipynb"]
    assert (home / "notebooks" / "01_start.ipynb").read_text() == '{"v": 1}'
    assert not (home / ".ipynb_checkpoints").exists()
    assert update_notebooks(content, home, quiet=True) == []
    manifest = json.loads((home / ".workshop" / "content-manifest.json").read_text())
    assert set(manifest["delivered"]) == {"data/logs.jsonl", "notebooks/01_start.ipynb"}


def test_untouched_file_is_updated_in_place(dirs: tuple[Path, Path]) -> None:
    content, home = dirs
    update_notebooks(content, home, quiet=True)
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 2}')
    assert update_notebooks(content, home, quiet=True) == ["notebooks/01_start.ipynb"]
    assert (home / "notebooks" / "01_start.ipynb").read_text() == '{"v": 2}'


def test_edited_file_is_kept_and_update_written_beside_it(dirs: tuple[Path, Path]) -> None:
    content, home = dirs
    update_notebooks(content, home, quiet=True)
    (home / "notebooks" / "01_start.ipynb").write_text('{"mine": true}')
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 2}')
    assert update_notebooks(content, home, quiet=True) == ["notebooks/01_start (updated).ipynb"]
    assert (home / "notebooks" / "01_start.ipynb").read_text() == '{"mine": true}'
    assert (home / "notebooks" / "01_start (updated).ipynb").read_text() == '{"v": 2}'
    # Running again changes nothing.
    assert update_notebooks(content, home, quiet=True) == []
    # A third version replaces the untouched "(updated)" copy.
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 3}')
    assert update_notebooks(content, home, quiet=True) == ["notebooks/01_start (updated).ipynb"]
    # If the "(updated)" copy is edited too, the next version goes to "(updated 2)".
    (home / "notebooks" / "01_start (updated).ipynb").write_text('{"mine": 2}')
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 4}')
    assert update_notebooks(content, home, quiet=True) == ["notebooks/01_start (updated 2).ipynb"]
    assert (home / "notebooks" / "01_start.ipynb").read_text() == '{"mine": true}'


def test_unknown_existing_file_is_never_overwritten(dirs: tuple[Path, Path]) -> None:
    """Files copied by the hub without a manifest: identical ones are adopted, different ones kept."""
    content, home = dirs
    (home / "notebooks").mkdir()
    (home / "notebooks" / "01_start.ipynb").write_text('{"something": "else"}')
    (home / "data").mkdir()
    (home / "data" / "logs.jsonl").write_text("{}\n")
    written = update_notebooks(content, home, quiet=True)
    assert written == ["notebooks/01_start (updated).ipynb"]
    assert (home / "notebooks" / "01_start.ipynb").read_text() == '{"something": "else"}'


def test_record_manifest_then_update(dirs: tuple[Path, Path]) -> None:
    content, home = dirs
    (home / "notebooks").mkdir()
    (home / "notebooks" / "01_start.ipynb").write_text('{"v": 1}')
    record_manifest(content, home)
    (content / "notebooks" / "01_start.ipynb").write_text('{"v": 2}')
    assert "notebooks/01_start.ipynb" in update_notebooks(content, home, quiet=True)


def test_missing_content_dir(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKSHOP_CONTENT_DIR", str(tmp_path / "nope"))
    assert update_notebooks(home=tmp_path) == []
    assert "No workshop content" in capsys.readouterr().out
