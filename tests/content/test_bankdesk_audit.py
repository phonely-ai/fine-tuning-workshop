"""The audit helpers behind notebooks 00 to 02, and the stored results they read (content/data/cached)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from bankdesk import audit, make_cached, mock_policy, nb, scenarios, sim
from bankdesk.scenarios import Scenario

CACHED = Path(__file__).resolve().parents[2] / "content" / "data" / "cached"
CALL_FILES = ("calls_ledger.jsonl", "calls_haiku_old_board.jsonl", "calls_haiku_fixed_board.jsonl", "calls_tuned.jsonl",
              "calls_e9.jsonl")
TABLE_FILES = ("old_board.json", "fixed_board.json", "unseen_caller.json", "clocks.json", "e9.json")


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
    assert table.loc["default caller", "eligible callers served"].startswith("9 of 9")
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
    assert "Eligible callers served" in capsys.readouterr().out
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
    ag = audit.get_agent("baseline")
    assert ag.stand_in and ag.model == "oracle" and "no adapter for the baseline R" in ag.why
    entry["adapter"] = "shared/r"
    assert audit.get_agent("baseline") == audit.Agent("shared/r", "baseline R")
    entry["adapter"] = "shared/missing"
    ag = audit.get_agent("baseline")
    assert ag.stand_in and "not available" in ag.why
    monkeypatch.setattr(audit, "_available", lambda: {"shared/x"})
    assert audit.get_agent("baseline").model == "shared/x"
    assert audit.get_agent("07-maria/table-patch") == audit.Agent("07-maria/table-patch", "07-maria/table-patch")


def test_the_shipped_models_json_names_r_and_rh_with_placeholders_and_stand_ins_that_can_run():
    cfg = json.loads((CACHED / "models.json").read_text())
    for name in ("baseline", "fix"):
        entry = cfg[name]
        assert "adapter" in entry and entry["label"] and entry["laptop_stand_ins"][-1] in sim.LOCAL_AGENTS
    assert "R" in cfg["baseline"]["label"] and "RH" in cfg["fix"]["label"]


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
    assert "Ledger:" in out and "<-- not what the caller wanted" in out and "wrong change: yes" in out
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
    assert list(table.index) == ["baseline R (relabelled logs), unseen caller",
                                 "RH (plus callers who give details early), unseen caller"]
    assert table.iloc[1]["calls with a value the caller never said"] == "0.0%"
    audit.fix_differences(("R", "unseen"), ("RH", "unseen"))
    out = capsys.readouterr().out
    assert "eligible callers served" in out and "calls with a value the caller never said" in out


def test_the_final_board_waits_for_e10_and_then_takes_its_three_callers(cached_copy, capsys):
    board = audit.final_board()
    assert board.loc["RH (plus callers who give details early) (E9)", "sealed caller"] == "pending (E10)"
    assert board.loc["Claude Haiku 5.5 (its best prompt)", "unseen caller"].startswith("408 of 427")
    assert audit.fix_table(run_name="E10") is None and "pending" in capsys.readouterr().out
    rows = [{"arm": arm, "condition": cond, "set": "ordinary",
             "pooled": {"calls": 600, "eligible": 429, "served": 420, "wrong changes": 0, "hang-ups": 3, "invented": 6,
                        "seeds": [0, 1, 2], "trials": [0]},
             "by_seed": {}} for arm in ("R", "RH", "R+patch") for cond in ("default caller", "unseen", "sealed caller")]
    (cached_copy / "e10.json").write_text(json.dumps({"date": "2026-11-29", "source": [], "rows": rows}))
    board = audit.final_board()
    assert board.loc["RH (plus callers who give details early) (E10)", "sealed caller"].startswith("420 of 429")


# -- the table patch -----------------------------------------------------------------------------------------


def fake_ws(adapters: list, jobs: list, train) -> SimpleNamespace:
    return SimpleNamespace(me=lambda: {"user": "03-ana", "table": 3}, adapters=lambda: list(adapters),
                           jobs=lambda: list(jobs), train=train, models=lambda: ["shared/r"],
                           Job=lambda info: SimpleNamespace(info=lambda: info, wait=lambda: info["adapter"]))


def test_a_table_patch_is_its_tables_own_set_trained_once_from_r(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 40)  # fewer logged calls to label: the same logic, faster
    a, b = audit.patch_examples(3, n=40), audit.patch_examples(3, n=40)
    assert [x["completion"] for x in a] == [x["completion"] for x in b] and len(a) == 40
    assert [x["completion"] for x in audit.patch_examples(4, n=40)] != [x["completion"] for x in a]
    trained: list[dict] = []
    adapters: list[dict] = []

    def train(name, rows, recipe=None):
        trained.append({"name": name, "rows": rows, "recipe": recipe})
        adapters.append({"id": f"03-ana/{name}", "owner": "03-ana", "table": 3, "parent": recipe["init_adapter"]})
        return SimpleNamespace(wait=lambda: f"03-ana/{name}")

    fake = fake_ws(adapters, [], train)
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    monkeypatch.setattr("bankdesk.nb._ws", lambda: fake)
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"adapter": "shared/r", "label": "baseline R"}})
    run = audit.train_patch(n=40)
    assert trained[0]["recipe"] == {**audit.PATCH_TRAINING, "init_adapter": "shared/r"} and len(trained[0]["rows"]) == 40
    patched = run.wait()
    assert patched == audit.Agent("03-ana/table-patch", "R plus your table's patch")
    assert "continued training shared/r" in capsys.readouterr().out
    again = audit.train_patch(n=40)  # a tablemate (or a rerun) gets the table's patch without a new run
    assert len(trained) == 1 and again.adapter == "03-ana/table-patch"


def test_a_rerun_reattaches_to_the_patch_while_it_is_queued(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 20)
    queued = {"id": "job-1", "name": "table-patch", "status": "queued", "position": 9, "adapter": "03-ana/table-patch"}
    fake = fake_ws([], [queued], lambda *a, **k: pytest.fail("a second run must not be submitted"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"adapter": "shared/r"}})
    run = audit.train_patch(n=20)
    run.status()
    out = capsys.readouterr().out
    assert run.job is not None and "reattached" in out and "Queued: position 9" in out
    # The service refuses a second active run (409 job_already_active): reattach to the patch it names.

    class Busy(Exception):
        code = "job_already_active"

    def refuse(*a, **k):
        err = Busy("still queued")
        err.body = {"job": queued}
        raise err

    fake2 = fake_ws([], [], refuse)
    monkeypatch.setattr(audit, "_ws", lambda: fake2)
    monkeypatch.setattr("bankdesk.nb._ws", lambda: fake2)
    run = audit.train_patch(n=20)
    assert run.job is not None and "already queued" in capsys.readouterr().out


def test_another_active_run_of_yours_is_named_and_nothing_new_is_submitted(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 20)
    other = {"id": "job-2", "name": "my-own-run", "status": "running"}
    fake = fake_ws([], [other], lambda *a, **k: pytest.fail("nothing should be submitted"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    monkeypatch.setattr(audit, "models_config", lambda: {"baseline": {"adapter": "shared/r"}})
    run = audit.train_patch(n=20)
    assert run.job is None and "my-own-run is still running" in capsys.readouterr().out


def test_a_scripted_stand_in_has_no_weights_to_train(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 20)
    fake = SimpleNamespace(me=lambda: {"user": "03-ana", "table": 3}, models=list, adapters=list,
                           train=lambda *a, **k: pytest.fail("nothing should train"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    run = audit.train_patch(n=20)
    assert run.job is None and run.wait() is None and "nothing trains here" in capsys.readouterr().out


def test_an_offline_laptop_reads_the_patch_but_trains_nothing(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 20)

    def down(*a, **k):
        raise ConnectionError("no route to the workshop service")

    offline = SimpleNamespace(me=down, models=down, adapters=down, jobs=down, status=down, train=down)
    monkeypatch.setattr(audit, "_ws", lambda: offline)
    monkeypatch.setattr("bankdesk.nb._ws", lambda: offline)
    nb.show_queue()
    run = audit.train_patch(n=20)
    assert run.job is None and len(run.examples) == 20 and run.wait() is None
    out = capsys.readouterr().out
    assert "queue is not reachable" in out and "nothing trains" in out


def test_the_stand_in_used_on_a_laptop_is_a_scripted_agent():
    assert mock_policy.profile_for("shared/all-hindsight-fixed-300-s0").name == "all-hindsight-fixed"


# -- posting to the room, and saying what answered a call ----------------------------------------------------


def test_votes_skip_the_room_when_it_is_not_reachable(monkeypatch, capsys):
    def down(*a, **k):
        raise ConnectionError("no route to the workshop service")

    monkeypatch.setattr(audit, "_ws", lambda: SimpleNamespace(predict=down, predictions=down))
    monkeypatch.setattr("bankdesk.nb._ws", lambda: SimpleNamespace(predict=down, predictions=down))
    audit.vote("table-patch", "", audit.PATCH_VERDICTS)  # blank: nothing to post, no service needed
    audit.vote("table-patch", "keep the baseline", audit.PATCH_VERDICTS)
    out = capsys.readouterr().out
    assert "no prediction recorded" in out and "not reachable" in out
    with pytest.raises(ValueError):
        audit.vote("table-patch", "ship it all", audit.PATCH_VERDICTS)


def test_a_call_says_what_answered_it():
    stand_in = [("stand-in", None)]
    assert "scripted stand-in for Claude" in nb.served_by("claude", stand_in)
    line = nb.served_by("claude", [("bedrock", "hit"), ("bedrock", "miss"), ("bedrock", "hit")])
    assert "Amazon Bedrock" in line and "2 of 3 replies came from the room's cache" in line
    assert "vLLM" in nb.served_by("base", [("vllm", None)])
    assert nb._backend_of({"choices": [{"message": {"mock_latency_ms": 3}}]}) == ("stand-in", None)
    assert nb._backend_of({"choices": [{"message": {}}], "workshop": {"backend": "bedrock", "cache": "hit"}}) == \
        ("bedrock", "hit")
