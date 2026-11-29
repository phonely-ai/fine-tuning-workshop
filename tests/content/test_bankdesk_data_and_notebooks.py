"""Generated data (size, determinism, up to date) and the notebooks (up to date, run end to end)."""

from __future__ import annotations

import importlib.util
import json
import os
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


NOTEBOOK_NAMES = ["00_start_here", "01_levers_without_training", "02_levers_that_need_data",
                  "03_the_room_and_production"]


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


def test_notebook_00_scores_one_call_then_shows_where_the_hour_starts_and_what_a_call_costs():
    nb00 = " ".join(c.source for c in _builder().NB00)
    _in_order(nb00, ("audit.setup()", "audit.ledger_call()", "audit.show_call(CALL)", "audit.starting_point()",
                     "audit.cost_table()", 'audit.get_agent("live")'))


def test_notebook_01_starts_run_1_first_then_pulls_the_levers_that_need_no_training():
    nb01 = " ".join(c.source for c in _builder().NB01)
    _in_order(nb01, ('RUN1 = audit.start_run("run 1")', "audit.score_the_right_thing()",
                     'base={"guards": False}, guards=True', 'audit.lever_table("code checks")',
                     "prompt=audit.readback_prompt()", 'audit.lever_table("prompt")', "audit.prompt_with(MY_RULE_2)",
                     "clean_transcript=True", 'audit.lever_table("perfect transcript")', "RUN1.status()"))
    # Every lever without training runs on the bank's live model.
    assert nb01.count('audit.run_pair("live"') == 4


def test_notebook_02_evaluates_run_1_finds_the_breaks_and_starts_run_2_before_the_cheap_fixes():
    nb02 = " ".join(c.source for c in _builder().NB02)
    _in_order(nb02, ('audit.start_run("run 1")', "RUN1.agent()", "audit.evaluate_run1(RUN1)", "audit.post_run1(RESULT)",
                     'audit.lever_table("hands-on size")', "audit.show_copy_vs_relabel()", 'audit.lever_table("selection")',
                     '("R+patch", "default caller"), "E10"', "audit.run_pair(MINE, caller_wording=audit.UNSEEN)",
                     'audit.post_result("lever5"', "audit.seed_note()", "audit.unseen_full_set()",
                     "audit.invented_calls(UNSEEN)", "audit.independent_callers()",
                     'audit.show_independent_call("follow-up")', 'audit.show_independent_call("caller ended early")',
                     "audit.retry_calls(UNSEEN)", "audit.show_refusal(RETRY.flagged[0])",
                     "audit.predict_refusal(COMPLETED, ADD)", "MY_REFUSAL = audit.SECOND_CHECK_REFUSAL  #",
                     "audit.refusal_pair(MY_REFUSAL", 'audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)',
                     'audit.lever_table("refusal message")', "without any training",
                     'RUN2 = audit.start_run("run 2")', "arg_check=True", 'show_e9_call("code check")',
                     "tool_examples=False", 'show_e9_call("no examples")', "A habit, not a rule", "RUN2.agent()",
                     'audit.post_result("lever6"', '("RH", "sealed caller")], "E10")', 'show_e9_call("habit callers")'))
    # Both cheap fixes run on the unseen caller, the same calls as the break; every single run has the seed note.
    assert nb02.count('base={"caller_wording": audit.UNSEEN}') == 2 and nb02.count("audit.seed_note()") == 2


def test_notebook_03_pools_the_room_then_cost_the_locked_results_and_production():
    nb03 = " ".join(c.source for c in _builder().NB03)
    _in_order(nb03, ("audit.room_run1()", "audit.room_dots()", "audit.room_levers()", "audit.room_refusals()",
                     "audit.cost_table()",
                     "audit.final_board()",
                     "What changes at production scale", 'audit.vote("first-lever-on-monday"'))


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
        for path in paths[1:3]:
            run(path, timeout=120, state=tmp_path / "fake_state_tables.json")
    finally:
        del os.environ["WORKSHOP_CAPACITY"]
