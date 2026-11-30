"""The timed rehearsal runner (dev/rehearse_room.py): its answers, one attendee in laptop mode, and the summary."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]


def _runner():
    spec = importlib.util.spec_from_file_location("rehearse_room", ROOT / "dev" / "rehearse_room.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_answer_the_rehearsal_types_still_finds_its_cell():
    rr = _runner()
    sources = " ".join(c.source for p in rr.NOTEBOOKS for c in nbformat.read(p, as_version=4).cells)
    for side in ("even", "odd"):
        for old, new in rr.ANSWERS[side]:
            assert old in sources, (side, old)
    assert 'DECISION = "ship"' in rr._answered('DECISION = ""  # Your table\'s call', 0)
    assert 'BREAKS = "nothing"' in rr._answered('BREAKS = ""  # Your turn', 1)
    assert 'RUNG = "check"' in rr._answered('RUNG = ""  # Your turn', 0)
    assert [rr.is_late(i, "odd") for i in range(3)] == [False, True, False] and rr.is_late(0, "all")


def test_a_late_laptop_attendee_takes_the_stored_results_without_an_error(tmp_path):
    rr = _runner()
    user = rr.laptop_users(2, 81)[1]
    totals = rr.run_attendee(user, "", 0.0, 120, tmp_path, threading.Lock(), laptop=True, late=True,
                             notebooks=[ROOT / "content" / "notebooks" / "01_the_labels.ipynb"])
    cells = [json.loads(line) for line in (tmp_path / "cells.jsonl").read_text().splitlines()]
    assert totals["errors"] == 0 and not [c for c in cells if c["error"]]
    assert totals["late"] and totals["stood in"] == 1
    summary = rr.summarize(tmp_path, [totals], [], {})
    assert summary["late attendees, and the cells where a stored result stood in"] == [{"user": user["user"],
                                                                                          "stood in": 1}]


def test_one_laptop_attendee_is_timed_cell_by_cell_and_summarized(tmp_path):
    rr = _runner()
    user = rr.laptop_users(1, 81)[0]
    assert user["user"] == "81-r1"
    totals = rr.run_attendee(user, "", 0.0, 120, tmp_path, threading.Lock(), laptop=True,
                             notebooks=[ROOT / "content" / "notebooks" / "00_start_here.ipynb"])
    cells = [json.loads(line) for line in (tmp_path / "cells.jsonl").read_text().splitlines()]
    code = [c for c in cells if c["kind"] == "code"]
    assert code and not [c for c in code if c["error"]] and totals["errors"] == 0
    summary = rr.summarize(tmp_path, [totals], [], {})
    assert summary["fits in 60 minutes"] == {"median": True, "90th percentile": True}
    assert summary["slowest code cells (median s, max s)"][0]["notebook"] == "00_start_here"
    assert rr._percentile([1, 2, 3, 4, 100], 0.9) == 100 and rr._percentile([], 0.5) != rr._percentile([], 0.5)
