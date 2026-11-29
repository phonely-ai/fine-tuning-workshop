"""Generated data (size, determinism, up to date) and the notebooks (up to date, run end to end)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nbformat
import pytest

from bankdesk import data, make_data

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "content"


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("data")
    make_data.main(["--out", str(out)])
    return out


def test_make_data_writes_2000_calls_under_10_mb(generated):
    logs = data.read_jsonl(generated / data.LOGS_FILE)
    assert len(logs) == 2000
    total = sum(p.stat().st_size for p in generated.iterdir())
    assert total < 10_000_000
    manifest = json.loads((generated / "manifest.json").read_text())
    assert manifest["synthetic"] is True and manifest["logs"]["calls"] == 2000


def test_make_data_is_deterministic(generated, tmp_path):
    make_data.main(["--out", str(tmp_path), "--calls", "50"])
    first = (tmp_path / data.LOGS_FILE).read_bytes()
    make_data.main(["--out", str(tmp_path), "--calls", "50"])
    assert (tmp_path / data.LOGS_FILE).read_bytes() == first
    assert first.splitlines() == (generated / data.LOGS_FILE).read_bytes().splitlines()[:50]


def test_shipped_data_is_up_to_date(generated):
    for name in (data.LOGS_FILE, "manifest.json"):
        shipped = CONTENT / "data" / name
        assert shipped.exists(), f"run: python -m bankdesk.make_data ({name} missing)"
        assert shipped.read_bytes() == (generated / name).read_bytes(), (
            f"run: python -m bankdesk.make_data ({name})"
        )


def test_data_loaders_find_the_files_or_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("BANKDESK_DATA", str(CONTENT / "data"))
    assert len(data.load_logs(5)) == 5


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebooks", CONTENT / "build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NOTEBOOK_NAMES = ["00_start_here", "01_audit_the_win", "02_fix_it_cheaply"]


def test_notebooks_are_up_to_date_and_valid(tmp_path):
    builder = _builder()
    paths = builder.build(tmp_path / "notebooks", tmp_path / "held", extras=tmp_path / "extras")
    assert [p.stem for p in paths] == NOTEBOOK_NAMES
    for p in paths:
        shipped = CONTENT / "notebooks" / p.name
        assert shipped.read_text() == p.read_text(), f"run: python content/build_notebooks.py ({p.name})"
        nbk = nbformat.read(shipped, as_version=4)
        nbformat.validate(nbk)
        assert "Your turn" in " ".join(c.source for c in nbk.cells)
    assert sorted(p.stem for p in (CONTENT / "notebooks").glob("*.ipynb")) == NOTEBOOK_NAMES
    # Nothing is held back or optional any more: the builder leaves those folders without notebooks.
    assert not list((CONTENT / "held" / "notebooks").glob("*.ipynb")) and not list((CONTENT / "extras").glob("*.ipynb"))


def test_notebook_text_names_no_model_size_and_no_measured_numbers():
    """The base model comes from ws.status(); every measured number comes from a cell (run live, or read from
    a stored result whose source the cell prints), never from the text."""
    import re

    builder = _builder()
    for name, cells in builder.NOTEBOOKS.items():
        text = " ".join(c.source for c in cells if c.cell_type == "markdown")
        for banned in ("4B", "4 billion", "1.7B", "Qwen", "billion parameters", "143", "378", "1985-03-03"):
            assert banned not in text, (name, banned)
        assert not re.search(r"\d+(\.\d+)?\s?%", text.replace("95% interval", "")), name  # no shares in the text
        assert not re.search(r"\b\d+ of \d+\b", text), name  # no counts in the text
        assert "wins by" not in text.lower(), name


def _in_order(text: str, steps: tuple[str, ...]) -> None:
    for step in steps:
        assert step in text, step
    assert [text.index(s) for s in steps] == sorted(text.index(s) for s in steps)


def test_notebook_01_audits_the_win_in_the_order_of_the_talk():
    nb01 = " ".join(c.source for c in _builder().NB01)
    _in_order(nb01, ("audit.ledger_call()", "audit.show_call(CALL)", "audit.old_board()",
                     'audit.vote("sign-the-28-november-board"', "audit.judge_of_speed()", "audit.rejudge_haiku()",
                     "audit.haiku_wrong_changes()", "audit.show_wrong_change(", "audit.winner_pair()",
                     "audit.haiku_same_calls()", 'audit.run_pair("baseline", caller_wording=audit.UNSEEN)',
                     "audit.stored_tuned_pair()", "audit.unseen_full_set()", "audit.invented_calls(UNSEEN)",
                     "audit.show_call(BREAK.flagged[0])", "audit.show_call(BREAK.flagged[1])",
                     'audit.vote("board-you-would-sign"', 'audit.vote("where-the-fix-lives"'))
    # Both fine-tuned models are named: the winner (the expert's calls) and the baseline R (relabelled logs).
    assert "the 28 November winner" in nb01 and "the baseline R" in nb01


def test_notebook_02_tries_the_cheap_fixes_first_then_the_weights_and_predicts_before_it_reveals():
    nb02 = " ".join(c.source for c in _builder().NB02)
    _in_order(nb02, ("audit.train_patch()", "arg_check=True", '("R", "unseen + code check")', 'show_e9_call("code check")',
                     "tool_examples=False", '("R", "unseen + no examples")', 'show_e9_call("no examples")',
                     "a habit, not a rule", 'audit.vote("which-training-data"', "audit.fix_table(",
                     'show_e9_call("habit callers")', 'audit.compare("baseline", "fix"', "PATCH_RUN.status()",
                     "audit.show_corrected_call(PATCH_RUN)", "PATCH_RUN.wait()", "audit.patch_board(PATCH)",
                     '("R+patch", "unseen")', 'audit.vote("table-patch"', "audit.final_board()"))
    # Both cheap fixes run on the unseen caller, the same calls as the break; the patch starts first.
    assert nb02.count('base={"caller_wording": audit.UNSEEN}') == 2
    assert nb02.index("PATCH_RUN = audit.train_patch()") < nb02.index("arg_check=True")


def test_every_notebook_runs_headless_in_under_two_minutes(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from run_notebooks import notebook_paths, run
    finally:
        sys.path.pop(0)
    state = tmp_path / "fake_state.json"
    paths = notebook_paths()
    assert [p.stem for p in paths] == NOTEBOOK_NAMES
    for path in paths:
        secs = run(path, timeout=120, state=state)
        assert secs < 120, f"{path.name} took {secs:.0f} s"
