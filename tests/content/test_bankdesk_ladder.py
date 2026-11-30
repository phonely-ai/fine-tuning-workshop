"""The ladder: notebook 03's card (votes, reveal) and "How much room", read from the stored results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from bankdesk import audit

CACHED = Path(__file__).resolve().parents[2] / "content" / "data" / "cached"
SOURCE = [{"experiment": "a sample for the tests", "file": "none", "simulator code": "none", "run": "2026-11-30"}]


def diff(mean: float, low: float, high: float, verdict: str, calls: int = 60, **kw) -> dict:
    return {"calls": calls, "mean": mean, "low": low, "high": high, "verdict": verdict, **kw}


def cell(failure: str, count_before: int, count_after: int, of: int = 60, metric: str = "served", **kw) -> dict:
    return {"failure": failure, "tried": f"a sample fix for {failure}", "set": "sample", "metric": metric,
            "before": {"label": "before", "count": count_before, "of": of},
            "after": {"label": "after", "count": count_after, "of": of},
            "difference": diff(0.65, 0.53, 0.77, "higher"), **kw}


def headline(label: str, served: int) -> dict:
    return {"set": "ordinary", "condition": "sealed caller",
            "row": {"label": label, "calls": 200, "eligible": 143, "served": served, "wrong changes": 2, "hang-ups": 3},
            "differences": [diff(0.084, 0.03, 0.14, "higher", calls=143, what=f"{label} minus R", metric="served")]}


SAMPLES = {
    "e16.json": {"ladder": [cell("refusal", 8, 47, also=[diff(0.0, -0.02, 0.02, "no clear difference",
                                                             metric="hang-ups")])],
                 "headline": headline("R + RL, a sample", 131), "calls per gpu hour": 11850},
    "e17.json": {"ladder": [cell("misheard", 43, 177, of=180)], "headline": headline("a bigger sample", 137),
                 "calls per gpu hour": 3000, "gpu per hour": 2.52},
    "e18.json": {"ladder": [cell("no-day", 3, 19, of=20)]},
    "e19.json": {"ladder": [cell("misheard", 5, 11, of=20)]},
    "e20.json": {"ladder": [cell("misheard", 172, 175, of=180)], "headline": headline("the student, a sample", 139)},
}


@pytest.fixture
def cached(tmp_path, monkeypatch) -> Path:
    """A copy of the stored results the notebooks read, which a test may change."""
    out = tmp_path / "cached"
    shutil.copytree(CACHED, out)
    monkeypatch.setenv("BANKDESK_CACHED", str(out))
    return out


def write_samples(folder: Path) -> None:
    for name, body in SAMPLES.items():
        meta = {"what": f"A sample of {name}.", "source": SOURCE, "made_by": "the tests", "date": "2026-11-30", **body}
        (folder / name).write_text(json.dumps(meta))


def no_room(monkeypatch) -> None:
    def down(*a, **k):
        raise ConnectionError("no room view")

    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=down, predictions=down))


def test_the_card_reads_each_measured_cell_from_its_stored_file_and_marks_the_rest_pending(monkeypatch, capsys):
    no_room(monkeypatch)
    levers = json.loads((CACHED / "levers.json").read_text())["levers"]
    lookalike = {r["label"]: r for r in levers["hands-on size"]["rows"] if r["set"] == "look-alike"}
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    copy, relabel = lookalike["copied logs, 500 turns"], lookalike["relabelled logs, 500 turns"]
    assert f"{copy['served']} of {copy['eligible']} (copied) to {relabel['served']} of {relabel['eligible']}" in out
    for words in ("Tool design (E9)", "Built-in checks (E9)", "Weights by SFT, coverage (E10)",
                  "Weights by SFT, what a patch breaks (E13)", "Tool design (E12)", "the logs"):
        assert words in out, words
    # Results still to come: pending where they belong, or not yet tied to one failure.
    for exp in ("E16", "E19", "E20"):
        assert f"({exp}):" in out
    assert out.count("Pending, measured by the organisers before the event.") == 5
    assert "Still to come, not yet tied to one failure: - A bigger model (E17)" in out and "Workflow (E18)" in out
    assert out.count("No rung measured yet.") == 2  # the two failures only an independent caller found
    summary = audit.ladder_summary()
    assert summary.loc["misheard account", "SFT"] == "better / pending"
    assert summary.loc["invented birthday", "tool design"] == "worse"
    assert summary.loc["invented birthday", "built-in checks"] == "no clear difference"
    assert summary.loc["invented birthday", "SFT"] == "better / better, hang-ups worse"
    assert summary.loc["Done without the transfer", "tool design"] == "better"
    assert summary.loc["Done without the transfer", "RL"] == "pending"


def test_a_changed_stored_number_changes_the_card(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    meta = json.loads((cached / "levers.json").read_text())
    row = next(r for r in meta["levers"]["hands-on size"]["rows"]
               if r["set"] == "look-alike" and r["label"] == "relabelled logs, 500 turns")
    row["served"] -= 2
    (cached / "levers.json").write_text(json.dumps(meta))
    audit.ladder_card()
    assert f"to {row['served']} of {row['eligible']} (relabelled)" in " ".join(capsys.readouterr().out.split())


def test_results_to_come_fill_the_card_and_how_much_room_when_their_files_are_there(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    write_samples(cached)
    for name in SAMPLES:
        assert audit.check_to_come(name) == [], name
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    assert "Pending" not in out and "Still to come" not in out
    assert "8 of 60 (before) to 47 of 60 (after)" in out and "Weights by RL (E16)" in out
    assert "A bigger model (E17)" in out and "Workflow (E18)" in out and "Prompt (E19)" in out
    assert "Weights by SFT, who writes the labels (E20)" in out
    assert out.count("No rung measured yet.") == 1  # the workflow sample measured the appointment without a day
    summary = audit.ladder_summary()
    assert summary.loc["Done without the transfer", "RL"] == "better"
    assert summary.loc["appointment, no day", "workflow"] == "better"

    table = audit.how_much_room()
    out = capsys.readouterr().out
    assert list(table.index) == ["RH (final run)", "the student, a sample", "R + RL, a sample", "a bigger sample",
                                 "Claude Haiku 5.5, best prompt"]
    assert table.loc["R + RL, a sample", "eligible callers served"] == "131 of 143 (92%)"
    assert table.loc["a bigger sample", "price per call"] == f"${2.52 / 3000:.5f} at full use"
    assert table.loc["the student, a sample", "price per call"] == "not measured"  # its file gives no throughput
    assert "can the student beat the teacher?" in out.lower() and "R + RL, a sample minus R" in out


def test_a_result_that_breaks_the_format_shows_as_pending_and_says_why(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    write_samples(cached)
    bad = json.loads((cached / "e16.json").read_text())
    bad["ladder"][0]["difference"]["verdict"] = "much better"
    bad["ladder"][0]["failure"] = "everything"
    (cached / "e16.json").write_text(json.dumps(bad))
    (cached / "e19.json").write_text("{not json")
    problems = audit.check_to_come("e16.json")
    assert any("verdict" in p for p in problems) and any("failure" in p for p in problems)
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    assert "e16.json does not follow the format" in out and "e19.json could not be read" in out
    assert "Weights by RL (E16): R trained again" in out and "Pending" in out
    assert audit.check_to_come("e18.json") == [] and audit.check_to_come("missing.json") == []
    elsewhere = json.loads((cached / "e17.json").read_text())
    elsewhere["headline"]["condition"] = "default caller"
    assert any("sealed caller" in p for p in audit.check_to_come("e17.json", elsewhere))


def test_votes_post_one_rung_per_failure_and_say_what_is_wrong(monkeypatch, capsys):
    posted = []
    room = SimpleNamespace(predict=lambda q, a: posted.append((q, a)),
                           predictions=lambda q: {"count": 3, "counts": {"sft": 2, "prompt": 1}, "mine": "sft"})
    monkeypatch.setattr(audit, "_ws", lambda: room)
    audit.ladder_votes({"misheard": "Weights by SFT", "invented": " tool  design ", "refusal": "",
                        "follow-up": "RL", "no-day": "a bigger model"})
    assert posted == [("ladder-misheard", "sft"), ("ladder-invented", "tool design"), ("ladder-follow-up", "rl"),
                      ("ladder-no-day", "bigger model")]
    out = capsys.readouterr().out
    assert "Posted 4 first rung(s); blank, so not posted: refusal" in out and "the room SFT 2 · prompt 1" in out
    with pytest.raises(ValueError, match="is not a rung"):
        audit.ladder_votes({"misheard": "magic"})
    with pytest.raises(ValueError, match="comes first for every failure"):
        audit.ladder_votes({"misheard": "Measure the outcome"})
    with pytest.raises(ValueError, match="has no failure"):
        audit.ladder_votes({"misread": "prompt"})
    no_room(monkeypatch)
    audit.ladder_votes({"misheard": "prompt"})
    assert "not reachable" in capsys.readouterr().out
