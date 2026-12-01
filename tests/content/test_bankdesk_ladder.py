"""The ladder: notebook 03's card (votes, reveal) and "How much room", read from the stored results."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from bankdesk import audit, make_rungs

ROOT = Path(__file__).resolve().parents[2]
CACHED = ROOT / "content" / "data" / "cached"
RUNS = ROOT.parents[1] / "runs"  # the organisers' simulation runs, next to the workshop on their laptop only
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


def test_the_card_reads_each_measured_cell_from_its_stored_file_and_marks_the_rest_pending(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    for spec in audit.TO_COME.values():  # before any result to come is in
        (cached / spec["file"]).unlink(missing_ok=True)
    levers = json.loads((CACHED / "levers.json").read_text())["levers"]
    lookalike = {r["label"]: r for r in levers["hands-on size"]["rows"] if r["set"] == "look-alike"}
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    copy, relabel = lookalike["copied logs, 500 turns"], lookalike["relabelled logs, 500 turns"]
    assert f"{copy['served']} of {copy['eligible']} (copied) to {relabel['served']} of {relabel['eligible']}" in out
    for words in ("Code around the model: the tools (E9)", "Code around the model: code checks (E9)",
                  "Training on examples (SFT), coverage (E10)", "Training on examples (SFT), what a patch breaks (E13)",
                  "Code around the model: the tools (E12)", "the logs"):
        assert words in out, words
    # Results still to come: pending where they belong, or not yet tied to one failure.
    for exp in ("E16", "E19", "E20"):
        assert f"({exp}):" in out
    assert out.count("Pending, measured by the organisers before the event.") == 6
    assert "Still to come, not yet tied to one failure: - A bigger model (E17)" in out
    assert "Code around the model: fixed steps (E18)" in out
    assert "Reinforcement learning (RL) (E21)" in out
    assert out.count("No fix measured yet.") == 2  # the two failures only an independent caller found
    # The tool descriptions without examples: the copied example date went, other invented values came.
    e9 = json.loads((CACHED / "e9.json").read_text())
    rows = {(r["arm"], r["condition"]): r["pooled"] for r in e9["rows"] if r["set"] == "ordinary"}
    with_ex, without = rows[("R", "unseen")], rows[("R", "unseen + no examples")]
    assert (f"calls with the tool description's example date: {with_ex['example date']} of {with_ex['calls']} to "
            f"{without['example date']} of {without['calls']}") in out
    assert f"{with_ex['invented']} of {with_ex['calls']} (with the examples) to {without['invented']}" in out
    # The logs hold other tool errors, but no transfer blocked until the second check and then made again.
    assert ("None of the 2,000 logged calls shows a transfer blocked until the one-time code was checked and then "
            "made again") in out
    summary = audit.ladder_summary()
    assert summary.loc["misheard account or amount", "SFT"] == "better"  # E20 is not tied to one failure
    assert summary.loc["value never said", "tools"] == "worse, example date better"
    assert summary.loc["value never said", "code checks"] == "no clear difference"
    assert summary.loc["value never said", "SFT"] == "RH: better; mixed patch: better, hang-ups worse"
    assert summary.loc["Done without the transfer", "tools"] == "better"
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
    assert "Pending" not in out and "Still to come" not in out  # E21 is shipped
    assert "8 of 60 (before) to 47 of 60 (after)" in out and "Reinforcement learning (RL) (E16)" in out
    assert "A bigger model (E17)" in out and "Code around the model: fixed steps (E18)" in out
    assert "The prompt (E19)" in out and "Training on examples (SFT), who writes the labels (E20)" in out
    assert out.count("No fix measured yet.") == 1  # the workflow sample measured the appointment without a day
    summary = audit.ladder_summary()
    assert summary.loc["Done without the transfer", "RL"] == "better"
    assert summary.loc["appointment, no day", "fixed steps"] == "better"

    table = audit.how_much_room()
    out = capsys.readouterr().out
    assert list(table.index) == ["RH + RL, 3 training seeds (E21)", "Claude Haiku 5.5, best prompt",
                                 "RH, trained on examples only (E10)", "the student, a sample (E20)", "R + RL, a sample (E16)",
                                 "a bigger sample (E17)"]
    assert table.loc["R + RL, a sample (E16)", "callers served correctly"] == "131 of 143 (92%)"
    assert table.loc["a bigger sample (E17)", "price per call"] == f"${2.52 / 3000:.5f} at full use"
    assert table.loc["the student, a sample (E20)", "price per call"] == "not measured"  # no throughput in its file
    assert "can the student beat the teacher?" in out.lower() and "R + RL, a sample minus R" in out


def test_how_much_room_keeps_rows_by_experiment_whatever_a_file_calls_them(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    write_samples(cached)
    meta = json.loads((cached / "e17.json").read_text())
    meta["headline"]["row"]["label"] = "RH, trained on examples only (E10)"
    (cached / "e17.json").write_text(json.dumps(meta))
    table = audit.how_much_room()
    e10 = json.loads((CACHED / "e10.json").read_text())
    rh = next(r["pooled"] for r in e10["rows"] if (r["arm"], r["condition"], r["set"]) == ("RH", "sealed caller",
                                                                                           "ordinary"))
    assert table.loc["RH, trained on examples only (E10)", "callers served correctly"].startswith(
        f"{rh['served']} of {rh['eligible']}")
    assert "RH, trained on examples only (E10) (E17)" in table.index
    assert table.loc["RH, trained on examples only (E10) (E17)", "callers served correctly"] == "137 of 143 (96%)"


@pytest.mark.parametrize("break_it, says", [
    (lambda m: m["ladder"][0].update(also=1), "also must be a list"),
    (lambda m: m["headline"].update(differences=1), "headline.differences must be a list"),
    (lambda m: m["ladder"][0]["difference"].update(mean=5, low=4, high=6), "shares between -1 and 1"),
    (lambda m: m["ladder"][0]["difference"].update(mean=math.nan), "shares between -1 and 1"),
    (lambda m: m["ladder"][0]["difference"].update(high=math.inf), "shares between -1 and 1"),
    (lambda m: m["ladder"][0]["difference"].update(verdict="lower"), "but its interval says 'higher'"),
    (lambda m: m["ladder"][0]["difference"].update(low=-0.1, verdict="higher"), "interval says 'no clear difference'"),
    (lambda m: m.update(ladder={"failure": "refusal"}), "ladder must be a list"),
    (lambda m: m["headline"].pop("row"), 'headline needs a "row"'),
    (lambda m: m["headline"].update(rows=[{"label": "x"}]), "headline.rows[0] needs a label and whole numbers"),
])
def test_a_wrong_file_is_a_problem_of_that_file_never_a_crash(cached, monkeypatch, capsys, break_it, says):
    no_room(monkeypatch)
    write_samples(cached)
    meta = json.loads((cached / "e16.json").read_text())
    break_it(meta)
    (cached / "e16.json").write_text(json.dumps(meta, allow_nan=True))
    assert any(says in p for p in audit.check_to_come("e16.json")), audit.check_to_come("e16.json")
    audit.ladder_card()  # the other results still show; this one is pending and says why
    out = " ".join(capsys.readouterr().out.split())
    assert "e16.json does not follow the format" in out and "The prompt (E19)" in out
    assert audit.how_much_room() is not None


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
    assert "Reinforcement learning (RL) (E16): our relabelled model trained again" in out and "Pending" in out
    assert audit.check_to_come("e18.json") == [] and audit.check_to_come("missing.json") == []
    elsewhere = json.loads((cached / "e17.json").read_text())
    elsewhere["headline"]["condition"] = "default caller"
    assert any("sealed caller" in p for p in audit.check_to_come("e17.json", elsewhere))


def test_the_shipped_results_to_come_follow_the_format_and_fill_their_cells(monkeypatch, capsys):
    no_room(monkeypatch)
    shipped = [spec["file"] for spec in audit.TO_COME.values() if (CACHED / spec["file"]).exists()]
    assert {"e16.json", "e17.json", "e18.json", "e19.json", "e20.json", "e21.json"} <= set(shipped)
    for name in shipped:
        assert audit.check_to_come(name) == [], name
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    e19 = json.loads((CACHED / "e19.json").read_text())
    haiku = next(c for c in e19["ladder"] if c["who"] == "Haiku")
    assert (f"{haiku['before']['count']} of {haiku['before']['of']} (without the line) to "
            f"{haiku['after']['count']} of {haiku['after']['of']} (with the line)") in out
    assert "Code around the model: fixed steps (E18)" in out and "Fixed steps break when callers go off script" in out
    assert "Reinforcement learning (RL) (E16)" in out and "each trained seed in 52 of 52" in out
    summary = audit.ladder_summary()
    assert summary.loc["misheard account or amount", "prompt"].startswith("Haiku: better; live model: ")
    assert summary.loc["Done without the transfer", "fixed steps"] == "better"
    assert summary.loc["value never said", "fixed steps"] == "no clear difference"
    assert summary.loc["Done without the transfer", "RL"] == "better"
    # A bigger model: the seeds disagree on values never said; the appointment without a day gets worse.
    assert summary.loc["value never said", "bigger model"] == "better in one seed, worse in the other"
    assert summary.loc["appointment, no day", "bigger model"] == "worse"
    table = audit.how_much_room()
    out = " ".join(capsys.readouterr().out.split())
    e17 = json.loads((CACHED / "e17.json").read_text())
    for row in e17["headline"]["rows"]:
        assert f"{row['label']} (E17)" in table.index
    assert table.loc["RH, trained on examples only (E10)", "callers served correctly"].startswith("260 of 286")
    assert e17["headline"]["note"] in out and "Who writes the labels (E20)" in out
    # Where the playbook ends comes first, right above Haiku, with its note.
    e21 = json.loads((CACHED / "e21.json").read_text())["headline"]
    assert list(table.index[:2]) == [f"{e21['rows'][0]['label']} (E21)", "Claude Haiku 5.5, best prompt"]
    assert e21["note"] in out


def test_notebook_00_opens_with_where_the_playbook_ends(capsys):
    audit.headline()
    out = " ".join(capsys.readouterr().out.split())
    row = json.loads((CACHED / "e21.json").read_text())["headline"]["rows"][0]
    assert (f"correctly served {row['served']} of the {row['eligible']} callers the bank may help "
            f"({100 * row['served'] / row['eligible']:.1f}%), with the final-test caller") in out
    assert "Claude Haiku 5.5 correctly served 414 of 428 (96.7%)" in out and "times less" in out


@pytest.mark.skipif(not (RUNS / "e18_rungs" / "cells").is_dir(), reason="needs the organisers' runs folder")
def test_the_shipped_results_to_come_recompute_from_their_call_files(tmp_path):
    assert make_rungs.main(["e16", "e17", "e18", "e19", "e20", "e21", "--runs", str(RUNS), "--out", str(tmp_path)]) == 0
    for name in ("e16.json", "e17.json", "e18.json", "e19.json", "e20.json", "e21.json"):
        made, shipped = json.loads((tmp_path / name).read_text()), json.loads((CACHED / name).read_text())
        assert {**made, "date": None} == {**shipped, "date": None}, name


def test_the_refusal_contest_is_found_by_its_experiment_not_the_adapter_name(cached, monkeypatch, capsys):
    no_room(monkeypatch)
    models = json.loads((cached / "models.json").read_text())
    models["baseline"]["adapter"] = "shared/event-r"
    (cached / "models.json").write_text(json.dumps(models))
    audit.ladder_card()
    out = " ".join(capsys.readouterr().out.split())
    assert "Code around the model: the tools (E12)" in out and "to 59 of 60 (with the sentence)" in out


def test_the_room_shows_every_rung_that_shares_the_top_count():
    assert audit._room_first({"count": 153, "counts": {"prompt": 75, "sft": 75, "rl": 3}}) == \
        "tie: prompt, SFT (75 each of 153)"
    assert audit._room_first({"count": 4, "counts": {"rl": 3, "prompt": 1}}) == "RL (3 of 4)"
    assert audit._room_first({}) == ""


def room(answers: dict) -> SimpleNamespace:
    """A room view that records what is posted and answers with what it has."""
    def predictions(q):
        mine = answers.get(q)
        return {"count": 1 if mine is not None else 0, "counts": {str(mine): 1} if mine is not None else {},
                "mean": mine if isinstance(mine, float) else None}
    return SimpleNamespace(predict=lambda q, a: answers.__setitem__(q, a), predictions=predictions)


def test_the_capstone_and_the_ship_vote_take_loose_words_and_never_refuse(monkeypatch, capsys):
    posted: dict = {}
    monkeypatch.setattr(audit, "_ws", lambda: room(posted))
    audit.post_capstone("a check", "refuse a second identical transfer in one call" + " please" * 10, "")
    assert posted["capstone-rung"] == "built-in checks" and len(posted["capstone-fix"]) == audit.ANSWER_CHARS
    assert "capstone-test" not in posted  # blank: nothing posted for it
    audit.post_capstone("", "", "")  # all blank: the room's answers, nothing posted
    for loose, rung in (("tool", "tool design"), ("change the data", "sft"), ("RL", "rl"), ("bigger", "bigger model"),
                        ("prompt", "prompt"), ("workflow", "workflow"), ("something else", "something else"),
                        ("code checks", "built-in checks"), ("fixed steps", "workflow"),
                        ("training on examples", "sft"), ("RL training", "rl")):
        audit.vote_ship_fix(loose, "because")
        assert posted["ship-fix"] == rung and posted["ship-fix-why"] == "because"
    out = capsys.readouterr().out
    assert "kept the first 64 characters" in out and "the test that must still pass: no answers yet" in out
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=lambda *a: 1 / 0, predictions=lambda q: 1 / 0))
    audit.post_capstone("tool", "a", "b")
    assert "not reachable" in capsys.readouterr().out


def test_the_rl_prediction_asks_out_of_the_stored_count_and_posts_a_number(monkeypatch, capsys):
    posted: dict = {}
    monkeypatch.setattr(audit, "_ws", lambda: room(posted))
    of = json.loads((CACHED / "e16.json").read_text())["replay"]["before"]["of"]
    audit.predict_rl_retries(None)
    assert f"Out of {of} calls stopped right after the one-time code was checked and passed" in \
        capsys.readouterr().out and not posted
    audit.predict_rl_retries(of + 1)
    assert not posted and "nothing was posted" in capsys.readouterr().out
    audit.predict_rl_retries(20)
    assert posted == {"rl-retries": 20.0}
    audit.predict_patch_breaks("more hang-ups", SimpleNamespace(arm="narrow"))
    assert posted["patch-breaks-narrow"] == "more hang-ups"


def test_one_failure_on_four_rungs_reads_every_number_from_its_stored_file(monkeypatch, capsys):
    monkeypatch.setattr(audit, "_ws", lambda: room({"rl-retries": 30.0}))
    audit.one_failure_four_rungs()
    out = " ".join(capsys.readouterr().out.split())
    e16 = json.loads((CACHED / "e16.json").read_text())
    rp, first = e16["replay"], e16["code first"]
    assert (f"our relabelled model tried the transfer again in {rp['before']['count']} of {rp['before']['of']} "
            "calls") in out
    for x in rp["after"]:
        assert f"{x['label']} in {x['count']} of {x['of']}" in out
    assert (f"({first['after']['count']} of {first['after']['of']} large transfers; our relabelled model "
            f"{first['before']['count']}") in out
    from bankdesk.data import load_logs

    code, reached = audit._logged_code_first(load_logs())
    assert f"followed in {code} of the {reached} logged large transfers" in out and "The posted predictions average 30" in out
    assert "The test: tell the model at the moment it decides" in out and "- information:" in out and "- habit:" in out


def test_the_prompt_rung_and_who_writes_the_labels_in_notebook_01(capsys):
    table = audit.prompt_rung()
    e19 = json.loads((CACHED / "e19.json").read_text())
    haiku = next(c for c in e19["ladder"] if c["who"] == "Haiku")
    assert table.loc["Claude Haiku 5.5, standard prompt", "served with the line"] == \
        f"{haiku['after']['count']} of {haiku['after']['of']}"
    labels = audit.who_writes_the_labels()
    out = " ".join(capsys.readouterr().out.split())
    e20 = json.loads((CACHED / "e20.json").read_text())["labels"]
    assert list(labels.index) == [r["label"] for r in e20["rows"]] and "Who writes the labels (E20)" in out
    assert f"{e20['agree']} of them the same action as the rule book's" in out
    assert "our relabelled model's other seed" in out


def test_logged_refusals_count_only_a_blocked_transfer_and_a_retry_after_it():
    def call(*steps):
        msgs = []
        for i, (name, result) in enumerate(steps):
            msgs += [{"role": "assistant", "tool_calls": [{"id": f"t{i}", "function": {"name": name}}]},
                     {"role": "tool", "tool_call_id": f"t{i}", "content": result}]
        return {"messages": msgs}

    blocked = '{"error": "BLOCKED by policy check: transfers above $1,000 need the second check"}'
    logs = [call(("transfer_money", blocked), ("check_verification_code", '{"valid": true}'),
                 ("transfer_money", '{"ok": true}')),
            call(("transfer_money", blocked)),
            call(("send_verification_code", '{"error": "no phone on file"}')),
            call(("transfer_money", '{"ok": true}'))]
    assert audit._logged_refusal_retries(logs) == (2, 1)


def test_paired_counts_the_example_date_and_done_without_the_transfer():
    def calls(flags, tag):
        out = []
        for i, f in enumerate(flags):
            c = audit.Call(f"c{i}", "x", None, None, [], "correct", "", True, not f, [], trial=0)
            c.tags = {tag: f}
            out.append(c)
        return out

    for tag, metric in (("example_date", "example date"), ("retry", "refused transfer reported done")):
        d = audit.paired(calls([True] * 10 + [False] * 10, tag), calls([False] * 20, tag), metric)
        assert d["mean"] == -0.5 and d["verdict"] == "lower"
    days = calls([False] * 20, "x")
    for c in days[:10]:
        c.cause = "booked the wrong day"
    assert audit.paired(days, calls([False] * 20, "x"), "wrong day")["mean"] == -0.5
