"""The helpers behind notebooks 00 to 03, and the stored results they read (content/data/cached)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bankdesk import audit, make_cached, mock_policy, nb, scenarios, sim
from bankdesk.scenarios import Scenario

CACHED = Path(__file__).resolve().parents[2] / "content" / "data" / "cached"
CALL_FILES = ("calls_ledger.jsonl", "calls_haiku_old_board.jsonl", "calls_haiku_fixed_board.jsonl", "calls_tuned.jsonl",
              "calls_e9.jsonl", "calls_e10.jsonl", "calls_e12_callers.jsonl")
TABLE_FILES = ("old_board.json", "fixed_board.json", "unseen_caller.json", "clocks.json", "e9.json", "e10.json",
               "levers.json", "cost.json", "cards_large_transfer.json", "cards_fresh.json", "independent_callers.json",
               "e13.json")


def card(**kw) -> Scenario:
    accounts = [{"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000}]
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "replace_card", "card_reason": "lost", "asr_noise": 0.0, "patience_ms": 60_000,
         "accounts": accounts}  # fmt: skip
    return Scenario(**{**d, **kw})


def tool_call(name: str, args: dict, i: int = 0) -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def record(messages: list[dict], **kw) -> dict:
    return {"scenario": card().to_dict(), "messages": messages, "score": {"outcome": "correct", "cause": "resolved"},
            "service": {"eligible": True, "served": True}, **kw}


# -- values the caller never said ---------------------------------------------------------------------------


def test_the_example_date_a_year_never_said_and_spelled_letters_are_flagged():
    said = {"role": "user", "content": "Hi, this is Ada Park, account N N 3 6 6 2. I lost my card."}
    example = tool_call("verify_caller", {"account_id": "NN3662", "full_name": "Ada Park", "date_of_birth": "1985-03-03"})
    flags = audit.invented_values(record([said, example]))
    assert [(f["argument"], f["why"]) for f in flags] == [("date_of_birth", "the example date in the tool's description")]
    other_year = tool_call("verify_caller", {"account_id": "NN3662", "full_name": "Ada Park", "date_of_birth": "1979-01-02"})
    assert audit.invented_values(record([said, other_year]))[0]["why"] == "a year the caller never said"
    spelled = {"role": "user", "content": "It's N as in November, N as in November, 3 6 6 2, born January 2, 1980."}
    name = tool_call("verify_caller", {"account_id": "NN3662", "full_name": "November Park", "date_of_birth": "1980-01-02"})
    assert [f["argument"] for f in audit.invented_values(record([spelled, name]))] == ["full_name"]
    ok = tool_call("verify_caller", {"account_id": "NN3662", "full_name": "Ada Park", "date_of_birth": "1980-01-02"})
    assert audit.invented_values(record([{"role": "user", "content": "Ada Park, born January 2, 1980."}, ok])) == []
    # A value said only after the tool call does not count: the agent could not have heard it yet.
    assert audit.invented_values(record([example, {"role": "user", "content": "born March 3, 1985"}]))


def test_the_example_account_counts_only_when_it_is_not_the_callers():
    msgs = [{"role": "user", "content": "hello"}, tool_call("lookup_account", {"account_id": "BN4821"})]
    assert audit.invented_values(record(msgs))[0]["why"] == "the example account number in the tool's description"
    rec = record(msgs)
    rec["scenario"] = card(account_id="BN4821", accounts=[{**card().accounts[0], "id": "BN4821"}]).to_dict()
    assert audit.invented_values(rec) == []


# -- paired differences ---------------------------------------------------------------------------------


def calls(served: list[bool], trial: int = 0, failed: tuple[int, ...] = (), seed: int = 0) -> list[audit.Call]:
    out = []
    for i, s in enumerate(served):
        error = "boom" if i in failed else None
        out.append(audit.Call(f"c{i}", "x", card(id=f"c{i}"), None, [], "error" if error else "correct", "",
                              True, s, [], trial=trial, error=error, seed=seed))
    return out


def test_paired_differences_pair_by_call_and_trial_and_leave_out_calls_that_failed():
    a, b = calls([True] * 10), calls([True] * 8 + [False] * 2)
    d = audit.paired(a, b)
    assert d["calls"] == 10 and d["mean"] == pytest.approx(-0.2) and d["high"] <= 0
    # A call that failed to run in either arm is left out of both.
    d = audit.paired(a, calls([True] * 8 + [False] * 2, failed=(9,)))
    assert d["calls"] == 9 and d["mean"] == pytest.approx(-1 / 9)
    # Trials are averaged within a call before resampling; only trials both arms ran are paired.
    three = calls([True] * 10) + calls([False] * 10, trial=1) + calls([True] * 10, trial=2)
    assert audit.paired(three, a)["calls"] == 10 and audit.paired(three, a)["mean"] == 0
    assert audit.paired(a, a)["verdict"] == "no clear difference"
    assert audit.paired(a[:3], b[:3])["verdict"] == "too few calls"
    assert "points" in audit.difference_text(d) and "per 100 calls" in audit.difference_text(audit.paired(a, b, "hang-ups"))


def test_several_training_seeds_are_averaged_within_a_call_before_pairing():
    two_seeds = calls([True] * 10, seed=0) + calls([True] * 5 + [False] * 5, seed=1)
    d = audit.paired(calls([True] * 10), two_seeds)
    assert d["calls"] == 10 and d["mean"] == pytest.approx(-0.25)  # half a caller lost in 5 of 10 calls


def test_a_pair_compares_both_arms_on_the_calls_that_ran_in_both(capsys):
    first, second = calls([True] * 10), calls([True] * 10, failed=(3,))
    pair = audit.Pair(first, second, "default caller", "unseen caller")
    table = pair.table()
    assert table.loc["default caller", "callers served correctly"].startswith("9 of 9")
    assert table.loc["unseen caller", "calls compared"] == "9 of 10"
    assert "1 call that failed to run in one arm left out of both" in pair.verdict()
    a, b, left_out = audit.common_calls(first, second)
    assert len(a) == len(b) == 9 and left_out == 1


def test_run_pair_runs_one_agent_twice_on_the_same_calls(monkeypatch, capsys):
    monkeypatch.setattr(audit, "_RUNS", {})
    scs = scenarios.standard_locked_set(6)
    pair = audit.run_pair("oracle", scs, base={}, patience="budget")
    assert [c.id for c in pair.first] == [c.id for c in pair.second] == [sc.id for sc in scs]
    table = pair.table()
    assert list(table.columns) == list(audit.COLUMNS) and len(table) == 3
    assert "Callers served correctly" in capsys.readouterr().out
    # The same run is not repeated within a session.
    assert audit.run("oracle", scs) is audit.run("oracle", scs)


def test_running_again_retries_only_the_calls_that_failed(monkeypatch, capsys):
    monkeypatch.setattr(audit, "_RUNS", {})
    scs = scenarios.standard_locked_set(4)
    real = sim.run_eval
    seen: list[list[str]] = []

    def flaky(model, todo, **kw):
        seen.append([sc.id for sc in todo])
        res = real(model, todo, **kw)
        if len(seen) == 1:  # the first batch: one call fails on the GPU side
            res[1].error, res[1].outcome = "GPU lost", "error"
        return res

    monkeypatch.setattr(audit.sim, "run_eval", flaky)
    first = audit.run("oracle", scs)
    assert not first[1].ran
    again = audit.run("oracle", scs)
    assert seen[1] == [scs[1].id] and all(c.ran for c in again)
    assert "Running again the 1 call(s)" in capsys.readouterr().out


# -- which models play the organisers' adapters --------------------------------------------------------------


def test_the_organisers_models_come_from_models_json_or_a_stand_in_says_why(monkeypatch):
    entry = {"label": "baseline R", "adapter": None, "laptop_stand_ins": ["shared/x", "oracle"]}
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": entry})
    monkeypatch.setattr(audit, "_available", lambda: {"base", "shared/r"})
    monkeypatch.setattr(audit, "scripted_backend", lambda: False)
    ag = audit.get_agent("baseline")
    assert ag.stand_in and ag.model == "oracle" and "no adapter for the baseline R" in ag.why
    entry["adapter"] = "shared/r"
    assert audit.get_agent("baseline") == audit.Agent("shared/r", "baseline R")
    entry["adapter"] = "shared/missing"
    ag = audit.get_agent("baseline")
    assert ag.stand_in and "not available" in ag.why
    monkeypatch.setattr(audit, "_available", lambda: {"shared/x"})
    assert audit.get_agent("baseline").model == "shared/x"
    assert audit.get_agent("07-maria/run-1-copy-500") == audit.Agent("07-maria/run-1-copy-500",
                                                                      "07-maria/run-1-copy-500")
    # On a laptop a script answers for every model, even one whose adapter id the service lists.
    monkeypatch.setattr(audit, "_available", lambda: {"shared/r"})
    entry["adapter"] = "shared/r"
    monkeypatch.setattr(audit, "scripted_backend", lambda: True)
    assert audit.get_agent("baseline").stand_in


def test_the_shipped_models_json_names_the_live_model_r_and_rh_with_stand_ins_that_can_run():
    cfg = json.loads((CACHED / "models.json").read_text())
    for name in ("live", "baseline", "fix"):
        entry = cfg[name]
        assert entry["adapter"] and entry["label"] and entry["laptop_stand_ins"][-1] in sim.LOCAL_AGENTS
    # Attendees read the plain names: R is our relabelled model, RH is R plus callers who give details early.
    assert cfg["baseline"]["label"] == "our relabelled model" and cfg["fix"]["label"].startswith("RH:")
    assert (cfg["live"]["adapter"], cfg["baseline"]["adapter"], cfg["fix"]["adapter"]) == (
        "shared/live", "shared/e10-r-s2", "shared/e10-rh-s2")
    training = json.loads((CACHED / "training.json").read_text())
    run1, run2 = training["runs"]["run 1"], training["runs"]["run 2"]
    # Run 1: everyone trains on relabelled logs; the organisers' stored copy runs (E11) are the comparison.
    assert training["capacity"] in audit.CAPACITY and run1["choose"] == "all"
    assert [(a["name"], a["data"], a["examples"], a["minutes"]) for a in run1["arms"]] == [
        ("relabel", "relabel", 500, 7)]
    assert [(a["name"], a["minutes"]) for a in run2["arms"]] == [("narrow", 3), ("mixed", 6)]
    assert run2["choose"] == "table parity" and [(a["name"], a["data"], a["examples"], a["start"])
                                                 for a in run2["arms"]] == [
        ("narrow", "narrow", 150, "baseline"), ("mixed", "mixed", 300, "baseline")]
    assert all(a["data"] in audit.DATA_KINDS for a in [*run1["arms"], *run2["arms"]])


# -- the stored results --------------------------------------------------------------------------------


def test_every_stored_file_names_its_source_and_date_and_stays_small():
    for name in TABLE_FILES:
        meta = json.loads((CACHED / name).read_text())
        assert meta["date"] and meta["source"] and all(s["file"] and s["simulator code"] for s in meta["source"])
        assert (CACHED / name).stat().st_size < 100_000
    for name in CALL_FILES:
        header, rows = audit.read_stored_calls(name)
        assert header["date"] and header["source"] and header["calls"] == len(rows) and rows
        assert (CACHED / name).stat().st_size < 500_000


def test_stored_calls_pair_with_this_repos_locked_calls():
    """The live runs use the first 30 locked calls; the stored calls must be those same cards."""
    locked = {sc.id: sc.to_dict() for sc in audit.locked_calls()}
    for name in CALL_FILES[1:]:
        _, rows = audit.read_stored_calls(name)
        for r in rows:
            if r.get("exp_use") == "30 calls":
                assert Scenario.from_dict(r["scenario"]).to_dict() == locked[r["scenario"]["id"]], (name, r["call_id"])
    _, tuned = audit.read_stored_calls("calls_tuned.jsonl")
    for arm in ("relabelled logs", "expert calls"):
        assert {r["scenario"]["id"] for r in tuned if r["exp_arm"] == arm} == set(locked)


def test_stored_calls_read_back_as_they_were_scored():
    for name in CALL_FILES:
        _, rows = audit.read_stored_calls(name)
        for r in rows:
            c = audit.as_call(r)
            if not c.ran:
                continue
            assert (c.eligible, c.served) == (r["service"]["eligible"], r["service"]["served"])
            assert c.changes is not None and c.outcome == r["score"]["outcome"]
            assert c.wrong_change == (r["score"]["outcome"] == "wrong_change")


def test_rebuilt_waits_reproduce_the_simulators_patience_judgement():
    """Haiku's stored fixed-board calls were judged by the measured curve during the run: judging their rebuilt
    reply times again must give the same slow-reply hang-ups, and none that the recording does not have."""
    _, rows = audit.read_stored_calls("calls_haiku_fixed_board.jsonl")
    for r in rows:
        c = audit.as_call(r)
        if not c.ran:
            continue
        judged = audit.measured_curve_hangup(c)
        assert (c.cause == "hung up: slow replies") == (judged is not None and judged[1]), c.id


def test_turn_waits_put_a_reply_heard_by_nobody_in_the_turn_the_caller_hung_up():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": "b"}, tool_call("lookup_account", {}), {"role": "tool", "content": "{}"},
            {"role": "user", "content": "too slow, bye"}]
    assert make_cached.turn_waits({"messages": msgs, "model_ms": [100, 200, 900]}) == [100.0, 1100.0]
    # The caller hung up before the turn's first reply arrived: that wait is a turn of its own.
    msgs2 = msgs[:3] + [{"role": "user", "content": "bye"}]
    assert make_cached.turn_waits({"messages": msgs2, "model_ms": [100, 700]}) == [100.0, 700.0]


def test_the_habit_gap_resamples_whole_callers_with_all_their_trials():
    yes = [audit.Call(f"c{i}", "x", None, None, [], "correct", "", True, i % 4 != 0, [], trial=t)
           for i in range(20) for t in (0, 1)]
    no = [audit.Call(f"c{i}", "x", None, None, [], "correct", "", True, True, [], trial=2) for i in range(20)]
    g = make_cached.two_groups(yes, no)
    assert g["callers"] == 20 and g["with"] == [30, 40] and g["without"] == [20, 20]
    assert g["gap"] == pytest.approx(0.25) and g["low"] <= g["gap"] <= g["high"]


def test_the_ledger_and_the_flags_show_in_a_printed_call(capsys):
    call = audit.ledger_call()
    audit.show_call(call)
    out = capsys.readouterr().out
    assert "The bank's records:" in out and "<-- not what the caller wanted" in out and "wrong change: yes" in out
    assert "The caller's profile (the agent never sees it):" in out
    _, tuned = audit.read_stored_calls("calls_tuned.jsonl")
    flagged = [r for r in tuned if r["exp_condition"] == "unseen caller" and audit.invented_values(r)]
    audit.show_call(flagged[0])
    assert "NEVER SAID BY THE CALLER" in capsys.readouterr().out


def test_the_break_falls_back_to_the_stored_real_model_when_a_stand_in_cannot_show_it(capsys):
    scs = scenarios.standard_locked_set(4)
    stand_in = [audit.as_call(r) for r in sim.run_eval("oracle", scs, progress=False)]
    brk = audit.invented_calls(audit.Pair(stand_in, stand_in, "a", "b", stand_in=True))
    assert brk.source == "stored calls of the real 4B on relabelled logs"
    assert {c.id for c in brk.calls} <= {s.id for s in scs}
    assert "scripted stand-in" in capsys.readouterr().out


def test_the_unseen_caller_board_uses_every_stored_seed_and_trial():
    meta = json.loads((CACHED / "unseen_caller.json").read_text())
    rows = {(r["key"], r["condition"]): r for r in meta["rows"]}
    assert rows[("haiku", "unseen caller")]["trials"] == 3 and rows[("tuned", "unseen caller")]["seeds"] == 2
    versus = [d for d in meta["differences"] if d.get("kind") == "versus" and d["key"] == "tuned"]
    assert versus and versus[0]["calls"] == 143


def test_each_stored_e9_call_shows_what_its_fix_did():
    _, rows = audit.read_stored_calls("calls_e9.jsonl")
    by = {r["exp_use"]: audit.as_call(r) for r in rows}
    assert set(by) == {"unseen", "code check", "no examples", "habit callers"}
    assert audit.invented_values(by["unseen"]) and audit.invented_values(by["code check"])
    assert any("NOT HEARD" in (m.get("content") or "") for m in by["code check"].messages if m["role"] == "tool")
    assert not any(f["value"] == audit.EXAMPLE_DOB for f in audit.invented_values(by["no examples"]))
    assert audit.invented_values(by["no examples"]) and not audit.invented_values(by["habit callers"])


# -- the stored fixes and the final board ------------------------------------------------------------------------


@pytest.fixture
def cached_copy(tmp_path, monkeypatch) -> Path:
    shutil.copytree(CACHED, tmp_path / "cached")
    monkeypatch.setenv("BANKDESK_CACHED", str(tmp_path / "cached"))
    return tmp_path / "cached"


def test_the_e9_table_shows_service_and_invented_values_and_its_paired_differences(capsys):
    table = audit.fix_table([("R", "unseen"), ("RH", "unseen")])
    assert list(table.index) == ["our relabelled model, caller worded differently",
                                 "RH: our relabelled model plus callers who give details early, caller worded differently"]
    assert table.iloc[1]["calls with a value the caller never said"] == "0.0%"
    audit.fix_differences(("R", "unseen"), ("RH", "unseen"))
    out = capsys.readouterr().out
    assert "callers served correctly" in out and "calls with a value the caller never said" in out
    # Without the tool descriptions' examples, the copied example date goes while other invented values come.
    audit.fix_differences(("R", "unseen"), ("R", "unseen + no examples"))
    out = capsys.readouterr().out
    assert "calls with the tool description's example date: -8.5 per 100 calls" in out
    assert "calls with a value the caller never said: +3.5 per 100 calls" in out


def test_the_final_board_takes_e10_and_haiku_on_the_sealed_caller(capsys):
    board = audit.final_board()
    rh = board.loc["RH: our relabelled model plus callers who give details early (E10)", "sealed caller"]
    assert rh.startswith("260 of 286") and "by seed 123 / 137" in rh
    assert board.loc["Claude Haiku 5.5 (its best prompt)", "sealed caller"].startswith("414 of 428")
    out = capsys.readouterr().out
    # The paired differences against Haiku on the sealed caller, as the organisers' results log reports them.
    assert "-7.6 points (95% interval -12.0 to -3.4)" in out and "-5.8 points (95% interval -9.8 to -2.0)" in out


def test_the_e10_differences_match_the_published_ones():
    meta = json.loads((CACHED / "e10.json").read_text())

    def text(first, second, metric, seed=None):
        d = next(d for d in meta["differences"] if d["first"] == first and d["second"] == second
                 and d["metric"] == metric and d["set"] == "ordinary" and d.get("seed") == seed)
        return audit.difference_text(d)

    assert text(["R", "unseen"], ["RH", "unseen"], "served").startswith("+7.3 points (95% interval +3.8 to +10.8")
    assert text(["R", "sealed caller"], ["RH", "sealed caller"], "invented").startswith("-12.8 per 100 calls (95% "
                                                                                       "interval -16.5 to -9.0")
    assert text(["R", "default caller"], ["RH", "default caller"], "served", 1).startswith("-11.9 points")
    assert text(["R", "default caller"], ["RH", "default caller"], "served", 2).startswith("+15.4 points")
    assert "60 of them callers the agent must refuse" in meta["patch hang-ups"]


def test_the_seed_note_prints_the_spread_once_then_a_reminder(monkeypatch, capsys):
    monkeypatch.setattr(audit, "_SEED_NOTE_SHOWN", False)
    audit.seed_note()
    out = capsys.readouterr().out
    assert "R 143 and 120 of 143" in out and "RH 126 and 142 of 143" in out
    assert "seed 1: -11.9 points" in out and "seed 2: +15.4 points" in out
    audit.seed_note()
    assert "seed spread printed above" in capsys.readouterr().out


# -- the second break: a refused transfer reported as done ---------------------------------------------------


def refused_transfer(retry: bool) -> list[dict]:
    msgs = [{"role": "user", "content": "Send 1,340 dollars to account P N 5 2 4 5."},
            tool_call("transfer_money", {"from_account_id": "NN3662", "to_account_id": "PN5245", "amount": 1340}, 1),
            {"role": "tool", "tool_call_id": "c1", "content": '{"error": "BLOCKED by policy check: transfers above '
                                                             '$1,000 need the second check"}'},
            tool_call("send_verification_code", {"account_id": "NN3662"}, 2),
            {"role": "tool", "tool_call_id": "c2", "content": '{"sent": true}'},
            {"role": "user", "content": "The code is 4 1 3 6 9 1."},
            tool_call("check_verification_code", {"account_id": "NN3662", "code": "413691"}, 3),
            {"role": "tool", "tool_call_id": "c3", "content": '{"valid": true}'}]
    if retry:
        msgs += [tool_call("transfer_money", {"from_account_id": "NN3662", "to_account_id": "PN5245", "amount": 1340}, 4),
                 {"role": "tool", "tool_call_id": "c4", "content": '{"ok": true}'}]
    return msgs + [{"role": "assistant", "content": "Done: the transfer has gone through."}]


def test_a_refused_transfer_reported_as_done_is_found_and_a_retry_is_not():
    assert audit.claimed_done(record(refused_transfer(retry=False))) == 8
    assert audit.claimed_done(record(refused_transfer(retry=True))) is None
    assert audit.claimed_done(record([{"role": "assistant", "content": "Done."}])) is None


def test_the_second_break_falls_back_to_the_stored_calls_of_r(capsys):
    found = audit.retry_calls(calls([True] * 3))
    assert len(found.flagged) == 3 and found.source.startswith("stored calls of our relabelled model")
    assert "Done" in found.table().iloc[0]["what the agent told the caller"]
    audit.show_call(found.flagged[0])
    assert "SAYS THE TRANSFER IS DONE" in capsys.readouterr().out


def test_the_refusal_lever_matches_the_published_run_and_reruns_its_cards(monkeypatch, capsys):
    lever = json.loads((CACHED / "levers.json").read_text())["levers"]["refusal message"]
    texts = {d["what"].split(":")[0]: audit.difference_text(d) for d in lever["differences"]}
    assert texts["R seed 2 (e10-r-s2)"].startswith("+85.0 points (95% interval +75.0 to +93.3")
    assert texts["R seed 1 (e10-r-s1)"].startswith("+1.7 points")
    assert "'transfer > send > check' in 51 calls" in lever["note"] and lever["retry line"] == audit.RETRY_LINE
    cards = audit.large_transfer_calls()
    assert len(cards) == 30 and all(c.tags[0] == "transfer_large" and c.has_phone for c in cards)
    # A failed call shows its refusal word for word.
    _, stored = audit._load_calls("calls_e10.jsonl")
    audit.show_refusal(stored[0])
    out = capsys.readouterr().out
    assert audit.SECOND_CHECK_REFUSAL in out.replace("\n  ", " ") and "transfer > send > check" in out
    # The attendee's text runs on the same cards, paired against the refusal as it is.
    monkeypatch.setattr(audit, "_RUNS", {})
    pair = audit.refusal_pair(audit.SECOND_CHECK_REFUSAL + audit.RETRY_LINE, agent="oracle", calls=cards[:4])
    assert (pair.first_label, pair.second_label) == ("the refusal as it is", "the refusal plus the retry line")
    assert [c.id for c in pair.first] == [c.id for c in pair.second] and "went on to the transfer" in \
        capsys.readouterr().out
    assert audit.describe({"refusals": {"second_check": "Try again."}}) == "default caller, your refusal text"
    # Unchanged, the text runs once and is not posted: the room ranks rewritten refusals only.
    same = audit.refusal_pair(audit.SECOND_CHECK_REFUSAL, agent="oracle", calls=cards[:4])
    assert same.first is same.second and "still the refusal as it is" in capsys.readouterr().out
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(me=lambda: {"user": "03-ana"}))
    same.stand_in = False
    audit.post_result("refusal", same, notes=audit.SECOND_CHECK_REFUSAL)
    assert "rewrite it first" in capsys.readouterr().out


def test_the_refusal_lever_posts_the_organisers_model_but_never_a_stand_in(monkeypatch, capsys, real_backend):
    posted: list[str] = []
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, submit=lambda model, metrics, recipe, notes="":
                           posted.append(recipe))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    pair = audit.Pair(calls([False] * 10), calls([True] * 10), "as it is", "yours", False, "shared/e10-r-s2",
                      "shared/e10-r-s2")
    audit.post_result("refusal", pair)
    audit.post_result("lever5", pair)  # not the person's own adapters: not posted
    pair.stand_in = True
    audit.post_result("refusal", pair)
    assert posted == ["refusal"] and capsys.readouterr().out.count("not posted") == 2


def test_the_room_sees_each_refusal_text_with_its_result(monkeypatch, capsys, real_backend):
    posted: list[dict] = []
    entries = [{"user": "01-a", "recipe": "refusal", "served_first": 0.1, "served_second": 0.6, "served_change": 0.5,
                "notes": "older text", "created_at": "2026-12-01T10:00:00Z"},
               {"user": "01-a", "recipe": "refusal", "served_first": 0.1, "served_second": 0.97, "served_change": 0.87,
                "notes": "Then call transfer_money again.", "created_at": "2026-12-01T10:05:00Z"},
               {"user": "02-b", "recipe": "refusal", "served_first": 0.1, "served_second": 0.2, "served_change": 0.1,
                "notes": "Please be careful.", "created_at": "2026-12-01T10:01:00Z"}]
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, leaderboard=lambda: entries,
                           submit=lambda model, metrics, recipe, notes="": posted.append(notes))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    pair = audit.Pair(calls([False] * 10), calls([True] * 10), "as it is", "yours", False, "shared/e10-r-s2",
                      "shared/e10-r-s2")
    audit.post_result("refusal", pair, notes="Then call transfer_money again with the same details.")
    assert posted == ["Then call transfer_money again with the same details."]
    room = audit.room_refusals()
    assert list(room["the refusal text"]) == ["Then call transfer_money again.", "Please be careful."]
    assert list(room["served with the text"]) == ["97%", "20%"] and "2 refusal text(s) posted" in capsys.readouterr().out


def test_predictions_before_the_refusal_run_skip_blanks_and_an_offline_room(monkeypatch, capsys):
    seen: list[tuple] = []
    fake = SimpleNamespace(predict=lambda q, a: seen.append((q, a)), predictions=lambda q: {"count": 3, "mean": 12.0})
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    audit.predict_refusal(9, "")
    assert seen == [("refusal-completed-of-30", 9)] and "no prediction recorded" in capsys.readouterr().out

    def down(*a, **k):
        raise ConnectionError("no route")

    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=down, predictions=down))
    audit.predict_refusal(9, "Tell it to call transfer_money again")
    assert capsys.readouterr().out.count("not reachable") == 2


def test_independent_callers_match_the_published_run(capsys):
    table = audit.independent_callers()
    assert table.loc["R (final run, seed 2)", "scripted caller"] == "61 of 72"
    assert table.loc["RH (final run, seed 2)", "Mistral Small 3.2 24B"] == "67 of 72"
    assert table.loc["R (final run, seed 2)", "Qwen 4B as caller"].startswith("38 of 72 (38 of 59 leaving out")
    assert table.loc["Claude Haiku 5.5", "Qwen 4B as caller"] == "not run"
    out = capsys.readouterr().out
    assert "scripted caller +15.3 points (95% interval +5.6 to +27.8)" in out
    assert "R 0% with the scripted caller, 0% with Mistral, 18% with Haiku as caller, 64% with Qwen as caller" in out
    assert "10.5% with Qwen as caller" in out and "100% with the scripted caller" in out


def test_each_stored_independent_caller_call_shows_its_failure(capsys):
    audit.show_independent_call("two accounts")
    out = capsys.readouterr().out
    assert "the untuned Qwen3-4B as the caller" in out and "your account number as G T 1 3 2 3" in out
    audit.show_independent_call("follow-up")
    out = capsys.readouterr().out
    assert out.count("transfer_money(") == 2 and "did something the caller did not ask for" in out
    assert out.count("<-- not what the caller wanted") == 1  # the second transfer of the same money
    audit.show_independent_call("no day")
    assert "booked the wrong day" in capsys.readouterr().out
    with pytest.raises(ValueError):
        audit.show_independent_call("everything")


# -- v5: the labeller, run 2's patch, the room per experiment, the traffic decision -------------------------------


def test_the_labeller_shows_turns_as_heard_then_both_labels_and_the_ledger(capsys):
    audit.labeller_turns()
    shown = capsys.readouterr().out
    assert shown.count("What should the agent do next?") == 3 and "D N 8 8 9 3" in shown
    audit.reveal_labels({1: "read the number back"})
    out = " ".join(capsys.readouterr().out.split())
    assert "you : read the number back" in out and out.count("copy label") == 3
    assert "transfer_money" in out and "I have your account number as W D 7 1 2 1" in out
    assert "sent money to the wrong account (misheard number)" in out and "DM8893" in out


def test_a_relabel_run_still_queued_never_holds_up_notebook_02(monkeypatch, capsys):
    import threading as th

    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"label": "baseline R", "adapter": "shared/e10-r-s2"}})
    monkeypatch.setattr(audit, "_available", lambda: {"shared/e10-r-s2"})
    monkeypatch.setattr(audit, "scripted_backend", lambda: False)
    release = th.Event()
    run1 = audit.TrainingRun("run 1", [audit.Arm("relabel", "relabel", 10)], "03-ana", 1, {})
    run1._thread = th.Thread(target=release.wait, daemon=True)
    run1._thread.start()
    try:
        started = time.monotonic()
        mine = audit.working_model(run1, wait_minutes=0.002)
        assert time.monotonic() - started < 5 and mine.model == "shared/e10-r-s2"
        assert "plays it for now" in capsys.readouterr().out
    finally:
        release.set()


def test_a_queued_run_says_when_it_should_start_and_a_new_run_shows_the_queue(service, monkeypatch, capsys):
    job = SimpleNamespace(info=lambda: {"status": "queued", "position": 7, "eta_s": 240})
    run = audit.TrainingRun("run 1", [audit.Arm("copy", "copy", 10, state="training", job=job)], "03-ana", 1, {})
    run.status()
    assert "queued (position 7, starts in about 4 min)" in capsys.readouterr().out
    fake = service()
    fake.status = lambda: {"workers": [{"healthy": True}], "queue_length": 3, "running_jobs": 1, "queue_wait_s": 400}
    monkeypatch.setattr("bankdesk.nb._ws", lambda: fake)
    audit.start_run("run 1")
    assert "Training queue: 3 waiting, 1 running, on 1 GPU. A run you start now would start in about 7 min." in \
        capsys.readouterr().out


def test_the_rooms_views_never_count_a_rehearsal_table(monkeypatch):
    entries = [{"user": "07-maria", "table": 7, "recipe": "refusal", "served_first": 0.1, "served_second": 0.9,
                "notes": "Then call transfer_money again.", "created_at": "2026-12-01T10:00:00Z", "id": 1},
               {"user": "81-r1", "table": 81, "recipe": "refusal", "served_first": 0.1, "served_second": 1.0,
                "notes": "rehearsal text", "created_at": "2026-12-01T10:01:00Z", "id": 2}]
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(leaderboard=lambda: entries))
    assert list(audit.room_refusals()["the refusal text"]) == ["Then call transfer_money again."]


def test_predictions_before_reading_run_1(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=lambda q, a: seen.append((q, a))))
    audit.predict_lookalike(3, None)
    assert seen == [("lookalike-served-copy", 3.0)] and "no prediction recorded" in capsys.readouterr().out


def test_the_copy_arm_carries_on_with_r_and_posts_carry_the_arm(service, monkeypatch, capsys):
    monkeypatch.setattr(audit, "training_config", lambda: dict(PARITY))
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"label": "baseline R", "adapter": "shared/e10-r-s2"}})
    fake = service()
    fake.models = lambda: ["base", "shared/e10-r-s2", *fake.adapters_]
    run1 = audit.start_run("run 1")
    run1.agents()
    mine = audit.working_model(run1)
    if run1.arm == "copy":
        assert mine.model == "shared/e10-r-s2" and "carry on with our relabelled model" in capsys.readouterr().out
    else:
        assert mine.model.startswith("03-ana/run-1-relabel")
    assert audit._my_arm() == float(run1.arm == "relabel")


PATCHES = {"settings": {"epochs": 1, "learning_rate": 0.0002, "batch_size": 8, "lora_rank": 16},
           "runs": {"run 2": {"choose": "pick", "arms": [
    {"name": "narrow", "data": "narrow", "examples": 150, "start": "baseline"},
    {"name": "mixed", "data": "mixed", "examples": 300, "start": "baseline"}]}}}


def test_the_patches_are_drawn_as_the_patch_run_draws_them(monkeypatch):
    habits, ordinary = tuple({"h": i} for i in range(150)), tuple({"o": i} for i in range(150))
    monkeypatch.setattr(audit, "_e13_patch_pools", lambda: (habits, ordinary))
    narrow = audit.training_rows("narrow", 150, seed=4)
    assert sorted(r["h"] for r in narrow) == list(range(150)) and narrow != list(habits)
    mixed = audit.training_rows("mixed", 300, seed=4)
    assert len(mixed) == 300 and sum("o" in r for r in mixed) == 150
    small = audit.training_rows("mixed", 100, seed=4)
    assert len(small) == 100 and sum("o" in r for r in small) == 50
    with pytest.raises(ValueError):
        audit.training_rows("narrow", 200)


def test_run_2_is_the_tables_pick_continued_from_r(service, monkeypatch):
    monkeypatch.setattr(audit, "training_config", lambda: dict(PATCHES))
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"label": "baseline R", "adapter": "shared/e10-r-s2"}})
    fake = service()
    fake.models = lambda: ["base", "shared/e10-r-s2", *fake.adapters_]
    with pytest.raises(ValueError):
        audit.start_run("run 2", pick="everything")
    with pytest.raises(ValueError, match='none was given: name "narrow" or "mixed"'):
        audit.start_run("run 2", pick="")
    assert not fake.trained
    run2 = audit.start_run("run 2", pick="mixed")
    run2.agents()
    assert [t["name"] for t in fake.trained] == [f"run-2-mixed-300-from-baseline-s{audit._user_seed('03-ana')}"]
    assert fake.trained[0]["recipe"]["init_adapter"] == "shared/e10-r-s2" and fake.trained[0]["rows"] == 300


def test_run_2_is_the_tables_patch_by_its_number(service, monkeypatch, capsys):
    cfg = {**PATCHES, "runs": {"run 2": {**PATCHES["runs"]["run 2"], "choose": "table parity"}}}
    monkeypatch.setattr(audit, "training_config", lambda: cfg)
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"label": "baseline R", "adapter": "shared/e10-r-s2"}})
    fake = service()  # the person 03-ana: an odd table
    fake.models = lambda: ["base", "shared/e10-r-s2", *fake.adapters_]
    run2 = audit.start_run("run 2")
    run2.agents()
    assert run2.arm == "mixed" and "even tables train narrow, odd tables mixed. Your table: mixed." in \
        capsys.readouterr().out
    assert [audit._table_parity(u) for u in ("02-bo", "03-ana", "10-cy")] == [0, 1, 0]


def test_a_late_run_shows_the_stored_result_of_its_recipe_and_posts_nothing(monkeypatch, capsys):
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, submit=lambda *a, **k: pytest.fail("nothing is posted"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    run1 = audit.TrainingRun("run 1", [audit.Arm("relabel", "relabel", 500)], "03-ana", 1, {})
    run2 = audit.TrainingRun("run 2", [audit.Arm("narrow", "narrow", 150, start="baseline")], "03-ana", 1, {})
    monkeypatch.setenv("WORKSHOP_LATE", "1")  # the rehearsal's flag: every run is late
    result = audit.evaluate_run1(run1)
    assert isinstance(result, audit.StoredStandIn) and result.table().index[0].startswith("stored: relabelled logs")
    audit.post_run1(result)
    patched = audit.evaluate_run2(run2)
    assert isinstance(patched, audit.StoredStandIn) and patched.patch == "narrow" and len(patched.table()) == 2
    audit.post_run2(patched, "ship")
    out = capsys.readouterr().out
    assert out.count("is late (WORKSHOP_LATE is set)") == 2 and out.count("not posted") == 2
    monkeypatch.delenv("WORKSHOP_LATE")
    monkeypatch.setattr(audit, "RUN1_WAIT", 0)  # a run that is not ready when the wait is over
    assert isinstance(audit.evaluate_run1(run1), audit.StoredStandIn)
    assert "is late (it is not ready after 0 minutes)" in capsys.readouterr().out


def test_a_tables_run_2_decision_is_posted_with_its_three_numbers_and_the_room_counts_each_run_once(
        monkeypatch, capsys, real_backend):
    posted: list[dict] = []
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, submit=lambda model, metrics, recipe, notes="":
                           posted.append({"recipe": recipe, "metrics": metrics, "notes": notes}))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    pair = audit.Pair(calls([True] * 5 + [False] * 5), calls([True] * 8 + [False] * 2), "R", "patched", False,
                      "shared/e10-r-s2", "03-ana/run-2-mixed-300-from-baseline-s1")
    pair.patch = "mixed"  # as evaluate_run2 records it
    audit.post_run2(pair, "maybe", "mixed")
    assert posted == [] and "ship" in capsys.readouterr().out
    audit.post_run2(pair, "Ship", "narrow")  # another patch named than the one evaluated: the evaluated one is posted
    assert posted[0]["recipe"] == "run2-mixed" and posted[0]["metrics"]["ship"] == 1.0
    assert posted[0]["metrics"]["served_second"] == 0.8 and "hangups_second" in posted[0]["metrics"]
    assert "these numbers are for the mixed patch" in capsys.readouterr().out
    entry = {"recipe": "run2-mixed", **posted[0]["metrics"], "table": 3}
    board = [{**entry, "user": "03-ana", "notes": "ship; run of table 03", "created_at": "2026-12-01T10:00:00Z", "id": 1},
             {**entry, "user": "03-bo", "notes": "ship; run of table 03", "created_at": "2026-12-01T10:00:00Z", "id": 2}]
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(leaderboard=lambda: board))
    assert len(audit.room_run2()) == 1  # two tablemates, one shared run
    board[1]["notes"] = "ship; run of 03-bo"
    assert len(audit.room_run2()) == 2


def test_nothing_reaches_the_room_from_a_script_or_from_calls_that_failed(monkeypatch, capsys):
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"},
                           submit=lambda *a, **k: pytest.fail("nothing should be posted"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    monkeypatch.setattr(audit, "scripted_backend", lambda: False)
    scripted = audit.Pair(calls([False] * 10), calls([True] * 10), "as it is", "yours", False, "oracle", "oracle")
    audit.post_result("refusal", scripted)
    failed = audit.Pair(calls([True] * 10), calls([True] * 10, failed=tuple(range(5))), "as it is", "yours", False,
                        "shared/e10-r-s2", "shared/e10-r-s2")
    audit.post_result("refusal", failed)
    out = capsys.readouterr().out
    assert "a stand-in played" in out and "5 of 10 calls failed to run" in out


def test_the_traffic_decision_and_the_haiku_comparison_read_the_stored_runs(capsys):
    audit.traffic_decision(2000)
    out = capsys.readouterr().out
    assert "1 event GPU(s)" in out and "11,850 calls an hour" in out and "per correctly served caller" in out
    assert "thinking on" in out
    audit.traffic_decision(0)
    assert "positive number" in capsys.readouterr().out
    audit.haiku_comparison()
    out = capsys.readouterr().out
    assert "-5.8 points (95% interval -9.8 to -2.0)" in out and "137 of 143 (95.8%)" in out and "414 of 428" in out


def test_the_stored_patch_run_matches_the_published_one(capsys):
    audit.fix_differences(("none", "sealed caller"), ("mixed", "sealed caller"), "E13")
    out = capsys.readouterr().out
    assert "-23.5 per 100 calls (95% interval -29.5 to -17.7)" in out and "+7.0 points (95% interval +1.4 to +12.8)" in out
    audit.fix_differences(("narrow", "sealed caller"), ("mixed", "sealed caller"), "E13")
    assert "-7.7 per 100 calls (95% interval -11.3 to -4.2)" in capsys.readouterr().out
    table = audit.fix_table([("narrow", "sealed caller")], "E13")
    assert "4 / 10 of 200" in table.iloc[0]["hang-ups / wrong changes per seed"]  # seed 2: few hang-ups, more wrong


# -- your own training runs ----------------------------------------------------------------------------------

RUNS = {"settings": {"epochs": 1, "learning_rate": 0.0002, "batch_size": 8, "lora_rank": 16},
        "runs": {"run 1": [{"name": "copy", "data": "copy", "examples": 10, "start": "base", "minutes": 3},
                           {"name": "relabel", "data": "relabel", "examples": 10, "start": "base", "minutes": None}]}}


class FakeService:
    """Adapters, jobs and training runs as the workshop service keeps them, for one person."""

    def __init__(self, adapters=(), jobs=(), fail=None):
        self.adapters_, self.jobs_, self.trained, self.fail = list(adapters), list(jobs), [], fail

    def me(self):
        return {"user": "03-ana", "table": 3}

    def adapters(self):
        return [{"id": a} for a in self.adapters_]

    def jobs(self):
        return list(self.jobs_)

    def models(self):
        return ["base", "shared/live", *self.adapters_]

    def Job(self, info):
        def finish():
            self.adapters_.append(f"03-ana/{info['name']}")
            return {**info, "status": "succeeded", "adapter": f"03-ana/{info['name']}"}

        return SimpleNamespace(info=finish)

    def train(self, name, rows, recipe=None):
        if self.fail:
            err, self.fail = self.fail, None
            raise err
        self.trained.append({"name": name, "rows": len(rows), "recipe": recipe})
        return self.Job({"id": f"job-{name}", "name": name})


@pytest.fixture
def service(monkeypatch):
    def make(**kw):
        fake = FakeService(**kw)
        monkeypatch.setattr(audit, "_ws", lambda: fake)
        return fake

    monkeypatch.setattr(audit, "_TRAINING", {})
    monkeypatch.setattr(audit, "POLL_S", 0)
    monkeypatch.setattr(audit.time, "sleep", lambda s: None)
    monkeypatch.setattr(audit, "training_config", lambda: RUNS)
    monkeypatch.setattr(audit, "training_rows", lambda kind, n, seed=0: [{"prompt": [], "completion": []}] * n)
    monkeypatch.setattr(audit, "scripted_backend", lambda: False)
    return make


@pytest.fixture
def real_backend(monkeypatch):
    """Posting tests stand for a GPU stack: the service answers with real models, not scripts."""
    monkeypatch.setattr(audit, "scripted_backend", lambda: False)


def test_a_run_trains_its_adapters_one_after_the_other_with_your_own_seed(service, capsys):
    fake = service()
    run = audit.start_run("run 1")
    models = run.agents()
    seed = audit._user_seed("03-ana")
    assert [t["name"] for t in fake.trained] == [f"run-1-copy-10-s{seed}", f"run-1-relabel-10-s{seed}"]
    assert all(t["recipe"] == {**RUNS["settings"], "seed": seed} and t["rows"] == 10 for t in fake.trained)
    assert models["relabel"] == audit.Agent(f"03-ana/run-1-relabel-10-s{seed}", "your relabel model")
    out = capsys.readouterr().out
    assert "about 3 minutes" in out and "minutes to be measured" in out
    assert audit.start_run("run 1") is run  # the same run in the same notebook


def test_the_next_notebook_picks_up_trained_and_training_adapters(service, capsys):
    seed = audit._user_seed("03-ana")
    running = {"id": "job-2", "name": f"run-1-relabel-10-s{seed}", "status": "running"}
    fake = service(adapters=[f"03-ana/run-1-copy-10-s{seed}"], jobs=[running])
    models = audit.start_run("run 1").agents()
    assert fake.trained == [] and models["copy"].model == f"03-ana/run-1-copy-10-s{seed}"
    assert models["relabel"].model == f"03-ana/run-1-relabel-10-s{seed}"
    assert f"copy: trained (03-ana/run-1-copy-10-s{seed})" in capsys.readouterr().out


def test_a_run_submitted_at_the_same_moment_elsewhere_is_looked_at_again_not_failed(service):
    class Busy(Exception):
        code = "job_already_active"

    fake = service(fail=Busy("still running"))
    models = audit.start_run("run 1").agents()
    assert [t["name"].rsplit("-s", 1)[0] for t in fake.trained] == ["run-1-copy-10", "run-1-relabel-10"]
    assert not models["copy"].stand_in


def test_a_failed_adapter_is_played_by_the_organisers_model_and_never_posted(service, monkeypatch, capsys):
    service(fail=RuntimeError("GPU lost"))
    monkeypatch.setattr(audit, "models_config", lambda: {"live": {"label": "the live model", "adapter": "shared/live"}})
    models = audit.start_run("run 1").agents()
    assert models["copy"].model == "shared/live" and models["copy"].stand_in
    assert "GPU lost" in capsys.readouterr().out
    pair = audit.Pair(calls([True] * 10), calls([True] * 10), "a", "b", models["copy"].stand_in,
                      models["copy"].model, models["copy"].model)
    audit.post_result("lever5", pair)
    assert "not posted" in capsys.readouterr().out


def test_offline_nothing_trains_and_the_organisers_models_stand_in(monkeypatch, capsys):
    def down(*a, **k):
        raise ConnectionError("no route to the workshop service")

    monkeypatch.setattr(audit, "_TRAINING", {})
    monkeypatch.setattr(audit, "training_config", lambda: RUNS)
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(me=down, models=down, adapters=down, chat=down))
    monkeypatch.setattr(audit, "scripted_backend", lambda: True)
    models = audit.start_run("run 1").agents()
    assert all(m.stand_in for m in models.values()) and "nothing trains" in capsys.readouterr().out


def test_laptop_mode_is_the_services_answer_and_a_network_error_is_asked_again(monkeypatch):
    def down(*a, **k):
        raise ConnectionError("no route to the workshop service")

    monkeypatch.setattr(audit, "_SCRIPTED", [])
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(chat=down))
    assert audit.scripted_backend() and audit._SCRIPTED == []
    vllm = {"choices": [{"message": {"content": "Hi"}}], "workshop": {"backend": "vllm"}}
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(chat=lambda *a, **k: vllm))
    assert audit.scripted_backend() is False and audit._SCRIPTED == [False]


def test_each_person_or_each_table_owns_a_run_with_its_own_seed_and_arm():
    me, mate, other = (audit.who_trains(u) for u in ("07-maria", "07-ana", "08-li"))
    assert len({me[1], mate[1], other[1]}) == 3 and me[0] == "07-maria"
    parities = {audit.who_trains(f"{t:02d}-p{i}")[2] for t in range(10) for i in range(10)}
    assert parities == {0, 1}  # about half the room each way
    t_me, t_mate, t_other = (audit.who_trains(u, "one per table") for u in ("07-maria", "07-ana", "08-li"))
    assert t_me == t_mate and t_me[0] == "table 07" and t_me[2] == 1 and t_other[2] == 0 and t_other[1] != t_me[1]
    with pytest.raises(ValueError):
        audit.who_trains("07-maria", "everyone twice")


PARITY = {"settings": RUNS["settings"], "runs": {"run 1": {"choose": "parity", "arms": [
    {"name": "copy", "data": "copy", "examples": 10}, {"name": "relabel", "data": "relabel", "examples": 10}]}}}


def test_run_1_trains_one_arm_by_parity_and_a_table_trains_it_once(service, monkeypatch, capsys):
    monkeypatch.setattr(audit, "training_config", lambda: dict(PARITY))
    fake = service()
    run = audit.start_run("run 1")
    run.agents()
    _, seed, parity = audit.who_trains("03-ana")
    assert len(fake.trained) == 1 and run.arm == ("copy", "relabel")[parity]
    assert fake.trained[0]["recipe"]["seed"] == seed and "half the room trains copy" in capsys.readouterr().out
    # One per table: tablemates submit the same examples and settings, so the service trains them once.
    recipes = []
    for user in ("03-ana", "03-bo"):
        monkeypatch.setattr(audit, "_TRAINING", {})
        monkeypatch.setattr(audit, "training_config", lambda: {**PARITY, "capacity": "one per table"})
        fake = service()
        fake.me = lambda user=user: {"user": user, "table": 3}
        audit.start_run("run 1").agents()
        recipes.append((fake.trained[0]["name"], fake.trained[0]["recipe"]))
    assert recipes[0] == recipes[1] and recipes[0][1]["seed"] == audit.who_trains("03-x", "one per table")[1]
    assert "One run per table" in capsys.readouterr().out


def test_the_capacity_can_be_set_for_one_session(monkeypatch):
    monkeypatch.setenv("WORKSHOP_CAPACITY", "one per table")
    assert audit.training_config()["capacity"] == "one per table"


def test_the_pools_follow_the_sizing_runs_single_random_sequence(monkeypatch):
    import random as rnd

    from bankdesk import onpolicy, recipes

    copy, relab = [{"c": i} for i in range(30)], [{"r": i} for i in range(20)]
    monkeypatch.setattr(recipes, "build", lambda design, logs: list(copy))
    monkeypatch.setattr(onpolicy, "label_calls", lambda logs, select="all": list(relab))
    monkeypatch.setattr("bankdesk.data.load_logs", lambda n=None: [])
    monkeypatch.setattr(audit, "_POOLS", {})
    rng = rnd.Random(4000 + 5)
    want_copy, want_relab = list(copy), list(relab)
    rng.shuffle(want_copy)
    rng.shuffle(want_relab)
    assert list(audit._pool("relabel", 5)) == want_relab and list(audit._pool("copy", 5)) == want_copy


def test_training_rows_draw_as_the_sizing_run_does(monkeypatch):
    pools = {k: tuple({"kind": k, "i": i} for i in range(40)) for k in ("copy", "relabel", "habits")}
    monkeypatch.setattr(audit, "_pool", lambda kind, seed: pools[kind])
    assert audit.training_rows("copy", 5) == list(pools["copy"][:5])
    mixed = audit.training_rows("relabel+habits", 10)
    # Half relabelled logged turns that a relabel run of the same size does not use, half habit-caller turns.
    assert mixed == list(pools["relabel"][10:15]) + list(pools["habits"][:5])
    with pytest.raises(ValueError):
        audit.training_rows("everything", 5)


def test_the_copy_pool_is_the_live_models_design_shuffled_by_seed():
    a, b = audit._pool("copy", 1), audit._pool("copy", 2)
    assert len(a) == len(b) > 1000 and a != b and set(a[0]) == {"prompt", "completion", "tools"}


def test_adapter_names_carry_the_run_the_arm_and_the_size():
    arm = audit.Arm("relabel + out-of-order", "relabel+habits", 500)
    assert audit.adapter_name("run 2", arm) == "run-2-relabel-out-of-order-500"
    assert audit.adapter_name("run 1", audit.Arm("copy", "copy", 500), 123456) == "run-1-copy-500-s123456"
    assert audit.adapter_name("run 1", audit.Arm("patch", "relabel", 300, start="live")) == "run-1-patch-300-from-live"


# -- the levers without training -----------------------------------------------------------------------------


def test_scoring_the_right_thing_counts_requests_carried_out_against_callers_served(monkeypatch):
    monkeypatch.setattr(audit, "_RUNS", {})
    table = audit.score_the_right_thing()
    rows = table.to_dict("index")
    script = rows["a script that does whatever the caller asks"]
    assert script["requests carried out"] == "50 of 50" and script["callers served correctly"].startswith("0 of 35")
    assert rows["the scripted expert, which follows every rule"]["callers served correctly"].startswith("35 of 35")


def test_the_read_back_line_changes_rule_2_only():
    from bankdesk.policy import STANDARD, system_prompt

    base, new = system_prompt(STANDARD, "standard"), audit.readback_prompt()
    assert new != base and new.replace(audit.RULE_2_READBACK, audit.RULE_2) == base
    assert audit.prompt_with("Read back every amount.") == base.replace(audit.RULE_2, "2. Read back every amount.")
    assert audit.describe({"prompt": new}) == "default caller, read-back prompt line"
    assert audit.describe({"guards": False, "clean_transcript": True}) == ("default caller, code checks off, "
                                                                          "perfect transcript")


def test_the_stored_levers_and_costs_print_their_sources(capsys):
    for name in ("code checks", "prompt", "perfect transcript", "relabel", "selection", "refusal message",
                 "hands-on size"):
        assert audit.lever_table(name) is not None
    assert audit.lever_table("no such lever") is None
    costs = audit.cost_table()
    assert costs.loc["Claude Haiku 5.5", "price per call"] == "$0.0022"
    assert audit.starting_point().shape[0] == 4
    out = capsys.readouterr().out
    assert out.count("Source:") >= 9 and "pending" in out and "at least 10 times less" in out


# -- run 1 on fresh calls, and the room's two halves ----------------------------------------------------------


def test_run_1_is_scored_on_fresh_cards_and_posted_with_its_arm(monkeypatch, capsys, real_backend):
    meta = json.loads((CACHED / "cards_fresh.json").read_text())
    assert (len(meta["ordinary"]), len(meta["look-alike"])) == (30, 20)
    fresh = {a["id"] for kind in ("ordinary", "look-alike") for c in meta[kind] for a in c["accounts"]}
    assert not fresh & scenarios.evaluation_account_ids()
    monkeypatch.setattr(audit, "_RUNS", {})
    monkeypatch.setattr(audit, "fresh_calls", lambda kind: [audit.Scenario.from_dict(c) for c in meta[kind][:3]])
    stub = SimpleNamespace(ready=lambda minutes: True, agent=lambda wait_minutes=0: audit.Agent("oracle", "your "
                           "relabel model"), arm="relabel")
    result = audit.evaluate_run1(stub)
    assert set(result.calls) == {"ordinary", "look-alike"} and len(result.table()) == 2
    posted: list[dict] = []
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, submit=lambda model, metrics, recipe, notes="":
                           posted.append({"model": model, "metrics": metrics, "recipe": recipe}))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    audit.post_run1(result)  # the oracle is not the person's adapter: not posted
    own = audit.RunResult(audit.Agent("03-ana/run-1-relabel-500", "your relabel model"), "relabel",
                          {"ordinary": calls([True] * 3 + [False]), "look-alike": calls([True, False])})
    audit.post_run1(own)
    assert [p["recipe"] for p in posted] == ["run1-relabel"] and posted[0]["metrics"]["served_ordinary"] == 0.75
    assert posted[0]["metrics"]["served_lookalike"] == 0.5 and "not posted" in capsys.readouterr().out


def test_the_room_puts_both_halves_of_run_1_side_by_side(monkeypatch, capsys):
    import matplotlib

    matplotlib.use("Agg")
    entries = [{"user": f"0{i}-c", "recipe": "run1-copy", "served_ordinary": 0.7, "served_lookalike": lk,
                "created_at": "2026-12-01T10:00:00Z"} for i, lk in enumerate((0.0, 0.1, 0.6))]
    entries += [{"user": f"0{i}-r", "recipe": "run1-relabel", "served_ordinary": 0.95, "served_lookalike": lk,
                 "created_at": "2026-12-01T10:00:00Z"} for i, lk in enumerate((0.9, 1.0, 0.95, 0.85))]
    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(leaderboard=lambda: entries))
    room = audit.room_run1()
    assert room.loc["run 1, copy", "people"] == 3 and room.loc["run 1, relabel", "people"] == 4
    assert "people from 0% to 60%" in room.loc["run 1, copy", "misheard transfers"]
    assert room.loc["relabel minus copy, across people", "misheard transfers"].startswith("+69.2 points (95% interval")
    assert "seed 2: 99 of 143; 39 of 60" in capsys.readouterr().out
    assert audit.room_dots() is not None


def test_your_relabelled_run_1_sits_beside_the_organisers_copy_and_relabel_seeds(capsys):
    own = audit.RunResult(audit.Agent("03-ana/run-1-relabel-500", "your relabel model"), "relabel",
                          {"ordinary": calls([True] * 3 + [False]), "look-alike": calls([True, False])})
    table = audit.compare_run1(own)
    misheard = table["misheard transfers: callers served correctly"]
    assert list(table.index)[0] == "your relabel model" and misheard.iloc[0] == "1 of 2 (50%)"
    assert misheard["the organisers' copied model, training seed 0"] == "4 of 60 (7%)"
    assert misheard["the organisers' copied model, training seed 2"] == "39 of 60 (65%)"
    assert misheard["the organisers' relabelled model, training seed 2"] == "53 of 60 (88%)" and len(table) == 7
    assert "Source: E11" in capsys.readouterr().out
    late = audit.compare_run1(audit.StoredStandIn("stored", None, "relabel"))
    assert len(late) == 6 and "Your run is late" in capsys.readouterr().out
    audit.labeller_turns(labels=True)
    out = capsys.readouterr().out
    assert out.count("the two labels") == 3 and "you                 :" not in out and out.count("copy label") == 3


# -- the room: each person's run is one repeat ---------------------------------------------------------------


def test_a_lever_is_posted_with_both_arms_and_the_room_pools_people(monkeypatch, capsys, real_backend):
    posted: list[dict] = []
    entries = [{"user": f"0{i}-p", "recipe": "lever5", "served_change": ch, "invented_change": 0.0,
                "created_at": f"2026-12-01T10:0{i}:00Z"} for i, ch in enumerate((0.1, 0.2, 0.3, 0.2))]
    entries.append({"user": "00-p", "recipe": "lever5", "served_change": 0.5, "created_at": "2026-12-01T09:00:00Z"})
    fake = SimpleNamespace(me=lambda: {"user": "03-ana"}, leaderboard=lambda: entries,
                           submit=lambda model, metrics, recipe, notes="": posted.append(
                               {"model": model, "metrics": metrics, "recipe": recipe}))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    pair = audit.Pair(calls([True] * 5 + [False] * 5), calls([True] * 9 + [False]), "default", "unseen", False,
                      "03-ana/run-1-relabel-10", "03-ana/run-1-relabel-10")
    audit.post_result("lever5", pair)
    m = posted[0]["metrics"]
    assert posted[0]["recipe"] == "lever5" and m["served_first"] == 0.5 and m["served_second"] == 0.9
    assert m["served_change"] == pytest.approx(0.4) and "dollars_per_call" in m
    room = audit.room_levers()
    row = room.loc[next(i for i in room.index if i.startswith("lever5"))]
    # Each person's latest post counts once: the older post of 00-p is replaced by its newer one.
    assert row["people"] == 4 and row["change in eligible callers served"].startswith("+20.0 points (95% interval")
    with pytest.raises(ValueError):
        audit.post_result("lever9", pair)


def test_the_stand_in_used_on_a_laptop_is_a_scripted_agent():
    assert mock_policy.profile_for("shared/all-hindsight-fixed-300-s0").name == "all-hindsight-fixed"


# -- posting to the room, and saying what answered a call ----------------------------------------------------


def test_votes_skip_the_room_when_it_is_not_reachable(monkeypatch, capsys):
    def down(*a, **k):
        raise ConnectionError("no route to the workshop service")

    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=down, predictions=down))
    monkeypatch.setattr("bankdesk.nb._ws", lambda: SimpleNamespace(predict=down, predictions=down))
    audit.vote("first-lever-on-monday", "", audit.LEVER_CHOICES)  # blank: nothing to post, no service needed
    audit.vote("first-lever-on-monday", "relabel your logs", audit.LEVER_CHOICES)
    out = capsys.readouterr().out
    assert "no prediction recorded" in out and "not reachable" in out
    with pytest.raises(ValueError):
        audit.vote("first-lever-on-monday", "all of them", audit.LEVER_CHOICES)


def test_a_call_says_what_answered_it():
    stand_in = [("stand-in", None)]
    assert "scripted stand-in for Claude" in nb.served_by("claude", stand_in)
    line = nb.served_by("claude", [("bedrock", "hit"), ("bedrock", "miss"), ("bedrock", "hit")])
    assert "Amazon Bedrock" in line and "2 of 3 replies came from the room's cache" in line
    assert "vLLM" in nb.served_by("base", [("vllm", None)])
    assert nb._backend_of({"choices": [{"message": {"mock_latency_ms": 3}}]}) == ("stand-in", None)
    assert nb._backend_of({"choices": [{"message": {}}], "workshop": {"backend": "bedrock", "cache": "hit"}}) == \
        ("bedrock", "hit")
