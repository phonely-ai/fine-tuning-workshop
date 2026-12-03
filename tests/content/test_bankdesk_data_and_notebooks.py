"""Generated data (size, determinism, up to date) and the notebooks (up to date, run end to end)."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path

import nbformat
import pytest

from bankdesk import audit, data, make_data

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


NOTEBOOK_NAMES = ["00_start_here", "01_the_labels", "02_the_break_and_the_fix", "03_the_room_and_production"]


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


def test_notebook_00_names_the_playbook_starts_run_1_shows_the_ladder_then_scores_one_call():
    nb00 = " ".join(c.source for c in _builder().NB00)
    # The set-up steps come first, and name the kernel that bootstrap/hyperpod/connect.sh registers.
    connect = (ROOT / "bootstrap" / "hyperpod" / "connect.sh").read_text()
    kernel = next(line.split("=", 1)[1] for line in connect.splitlines() if line.startswith("KERNEL="))
    _in_order(nb00, ("the playbook for beating a frontier model with an open one",
                     "## Before you run a cell", "bootstrap/hyperpod/start.sh 07-maria", "Claude Code and Codex", "`AGENTS.md`",
                     f"`{kernel} (.venv)`", "No module named 'bankdesk'", "bootstrap/hyperpod/connect.sh 07-maria",
                     "## The task",
                     "serves more callers than Claude Haiku 5.5",
                     "audit.headline()", "audit.setup()",
                     "code checks", 'RUN1 = audit.start_run("run 1")', "## The ladder: where should a behaviour live?",
                     *(f"| {name} | {line} |" for _, name, line in audit.RUNGS),
                     "Tell the model at the moment it decides", "## The first level",
                     "audit.ledger_call()", "audit.show_call(CALL)",
                     "of 50 practice calls, 35 come from callers the bank may help",
                     "audit.score_the_right_thing()", "01_the_labels"))
    # The principles answer later predictions, so they come at the end of the hour (notebook 03).
    assert "Four principles" not in nb00 and "Coverage, not volume" not in nb00
    assert "Nobody expects" not in nb00


def test_notebook_01_is_experiment_1_label_predict_read_the_room():
    nb01 = " ".join(c.source for c in _builder().NB01)
    _in_order(nb01, ("# 1. Experiment 1. Training on examples (SFT): the labels", 'audit.start_run("run 1")', "audit.labeller_turns()", "audit.reveal_labels(MY_LABELS)",
                     "The same rule book writes those labels and scores every call",
                     "audit.predict_lookalike(COPY_SERVES, RELABEL_SERVES)", "audit.evaluate_run1(RUN1)",
                     "audit.post_run1(RESULT)", "audit.room_run1()", "audit.room_dots()", "audit.prompt_rung()",
                     "audit.who_writes_the_labels()", "MINE = audit.working_model(RUN1)"))
    assert f"After {audit.RUN1_WAIT} minutes the organisers' stored result" in " ".join(nb01.split())


def test_notebook_02_finds_the_break_runs_the_refusal_contest_and_decides_run_2():
    nb02 = " ".join(c.source for c in _builder().NB02)
    _in_order(nb02, ('RUN1 = audit.start_run("run 1")', 'RUN2 = audit.start_run("run 2")',
                     "audit.predict_patch_breaks(BREAKS, RUN2)",
                     "## Experiment 2. Code checks and tool descriptions against training",
                     "MINE = audit.working_model(RUN1)", "audit.run_pair(MINE, caller_wording=audit.UNSEEN)",
                     "audit.invented_calls(UNSEEN)",
                     "audit.show_tool_examples()", 'audit.vote("code-check-fixes-it"', '("R", "unseen + code check")',
                     '("R", "unseen + no examples")',
                     "## Experiment 3, part one. Code around the model: the tool's reply at the moment the model decides",
                     "audit.retry_calls(UNSEEN)", "audit.show_refusal(RETRY.flagged[0])",
                     "audit.predict_refusal(COMPLETED, ADD)", "MY_REFUSAL = (",
                     "audit.refusal_pair(MY_REFUSAL", 'audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)',
                     'audit.lever_table("refusal message")', "without any training",
                     "## One failure, four places to fix it",
                     "audit.predict_rl_retries(RETRIES)", "The recipe, in three lines", "audit.one_failure_four_rungs()",
                     "audit.vote_ship_fix(SHIP_FIX, WHY)",
                     "## Experiment 3, part two. Training on examples (SFT): coverage, and what a patch breaks",
                     "audit.evaluate_run2(RUN2)",
                     "audit.post_run2(PATCHED, DECISION)", '("mixed", "sealed caller")], "E13")'))
    # Run 2 starts in the first cell, before anything waits on run 1; the patch is the table's by its number.
    first_cell = next(c.source for c in _builder().NB02 if c.cell_type == "code")
    assert 'start_run("run 2")' in first_cell and "working_model" not in first_cell and ".agent(" not in first_cell
    assert "PATCH =" not in nb02 and "pick=" not in nb02 and "instinct" not in nb02
    assert f"After {audit.RUN2_WAIT} minutes the organisers' stored result" in " ".join(nb02.split())
    # The refusal to rewrite is written out in the cell, word for word the bank's (no variable to look up).
    cell = next(c.source for c in _builder().NB02 if "MY_REFUSAL = (" in c.source)
    literal = cell[cell.index("MY_REFUSAL = (") + len("MY_REFUSAL = "):cell.index("  # Your turn: rewrite this text")]
    assert ast.literal_eval(literal) == audit.SECOND_CHECK_REFUSAL and "audit.SECOND_CHECK_REFUSAL" not in nb02
    # The cheap fixes are stored results, never rerun live; the organisers' answer comes after the attendee's own text.
    assert "arg_check=True" not in nb02 and "tool_examples=False" not in nb02
    assert nb02.index("audit.refusal_pair(MY_REFUSAL") < nb02.index('audit.lever_table("refusal message")')


def test_notebook_03_shows_the_room_once_then_the_capstone_the_ladder_and_how_much_room():
    nb03 = " ".join(c.source for c in _builder().NB03)
    _in_order(nb03, ("*About 8 minutes.*", "audit.room_refusals()", "audit.room_run2()",
                     "## Your turn: one failure we never fixed for you", 'audit.show_independent_call("follow-up")',
                     "audit.post_capstone(RUNG, FIX, TEST)", "## The ladder, measured", "audit.ladder_card()",
                     "before our final model (RH + RL)",
                     "event GPUs (the GPUs rented for today)",
                     "audit.traffic_decision(TRAFFIC)", "## How much room", "audit.how_much_room()"))
    # The room boards notebook 01 already shows, the votes and the recap are gone (the slides carry the recap).
    for gone in ("audit.room_run1()", "audit.room_dots()", "audit.haiku_comparison()", "audit.independent_callers()",
                 "FIRST_RUNG", "Four principles", "Production next steps", "audit.cost_table()"):
        assert gone not in nb03, gone


def test_the_hour_has_about_thirty_code_cells():
    cells = [c for cells in _builder().NOTEBOOKS.values() for c in cells if c.cell_type == "code"]
    assert len(cells) <= 35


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
    # The other capacity: one run per table, tablemates sharing it.
    os.environ["WORKSHOP_CAPACITY"] = "one per table"
    try:
        for path in paths:
            run(path, timeout=120, state=tmp_path / "fake_state_tables.json")
    finally:
        del os.environ["WORKSHOP_CAPACITY"]
