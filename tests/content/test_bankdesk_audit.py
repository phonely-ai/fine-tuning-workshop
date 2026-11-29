"""The audit helpers behind notebooks 01 and 02, and the stored results they read (content/data/cached)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from bankdesk import audit, make_cached, mock_policy, scenarios, sim
from bankdesk.scenarios import Scenario

CACHED = Path(__file__).resolve().parents[2] / "content" / "data" / "cached"
CALL_FILES = ("calls_ledger.jsonl", "calls_haiku_old_board.jsonl", "calls_haiku_fixed_board.jsonl", "calls_tuned.jsonl")
TABLE_FILES = ("old_board.json", "fixed_board.json", "unseen_caller.json", "clocks.json")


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


def calls(served: list[bool], trial: int = 0, failed: tuple[int, ...] = ()) -> list[audit.Call]:
    out = []
    for i, s in enumerate(served):
        error = "boom" if i in failed else None
        out.append(audit.Call(f"c{i}", "x", card(id=f"c{i}"), None, [], "error" if error else "correct", "",
                              True, s, [], trial=trial, error=error))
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


# -- which model plays the fine-tuned model ---------------------------------------------------------------


def test_the_fine_tuned_model_comes_from_models_json_or_a_stand_in_says_why(monkeypatch):
    entry = {"label": "fine-tuned model", "adapter": None, "laptop_stand_ins": ["shared/x", "oracle"]}
    monkeypatch.setattr(audit, "models_config", lambda: {"fine_tuned": entry})
    monkeypatch.setattr(audit, "_available", lambda: {"base", "shared/real"})
    ag = audit.get_agent("fine_tuned")
    assert ag.stand_in and ag.model == "oracle" and "no adapter" in ag.why
    entry["adapter"] = "shared/real"
    assert audit.get_agent("fine_tuned") == audit.Agent("shared/real", "fine-tuned model")
    entry["adapter"] = "shared/missing"
    ag = audit.get_agent("fine_tuned")
    assert ag.stand_in and "not available" in ag.why
    monkeypatch.setattr(audit, "_available", lambda: {"shared/x"})
    assert audit.get_agent("fine_tuned").model == "shared/x"
    assert audit.get_agent("07-maria/table-patch") == audit.Agent("07-maria/table-patch", "07-maria/table-patch")


def test_the_shipped_models_json_has_a_placeholder_and_stand_ins_that_can_run():
    cfg = json.loads((CACHED / "models.json").read_text())
    entry = cfg["fine_tuned"]
    assert "adapter" in entry and entry["laptop_stand_ins"][-1] in sim.LOCAL_AGENTS


# -- the stored results --------------------------------------------------------------------------------


def test_every_stored_file_names_its_source_and_date_and_stays_small():
    for name in TABLE_FILES:
        meta = json.loads((CACHED / name).read_text())
        assert meta["date"] and meta["source"] and all(s["file"] and s["simulator code"] for s in meta["source"])
        assert (CACHED / name).stat().st_size < 50_000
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
    assert {r["scenario"]["id"] for r in tuned} == set(locked)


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
    reply times again must give the same slow-reply hang-ups."""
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
    assert brk.source == "stored calls of the real fine-tuned model" and {c.id for c in brk.calls} <= {s.id for s in scs}
    assert "scripted stand-in" in capsys.readouterr().out


# -- results still to come ---------------------------------------------------------------------------------


@pytest.fixture
def cached_copy(tmp_path, monkeypatch) -> Path:
    shutil.copytree(CACHED, tmp_path / "cached")
    monkeypatch.setenv("BANKDESK_CACHED", str(tmp_path / "cached"))
    return tmp_path / "cached"


def test_e9_and_the_sealed_caller_say_pending_until_their_files_arrive(cached_copy, capsys):
    assert audit.e9_table() is None and "pending" in capsys.readouterr().out
    board = audit.final_board()
    assert (board["sealed caller"] == "pending").all() and board.loc["the fixes (run E9)"].eq("pending").all()
    rows = [{"arm": arm, "condition": cond, "set": "standard", "seed": seed, "eligible": 143, "eligible_served": 140}
            for arm in ("R", "R+patch") for cond in ("default caller", "unseen", "unseen + code check") for seed in (0, 1, 2)]
    (cached_copy / "e9_summary.json").write_text(json.dumps(rows))
    table = audit.e9_table()
    assert table.loc[audit.E9_ARMS["R"], "unseen"].startswith("420 of 429") and table["seeds"].eq(3).all()
    board = audit.final_board()
    assert board.loc["E9: baseline plus a 150-turn patch + code check", "unseen caller"].startswith("420 of 429")
    audit.e9_compare("unseen + code check")
    assert "420 of 429" in capsys.readouterr().out


# -- the table patch -----------------------------------------------------------------------------------------


def test_a_table_patch_is_its_tables_own_set_trained_once_from_the_fine_tuned_model(monkeypatch):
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

    fake = SimpleNamespace(me=lambda: {"user": "03-ana", "table": 3}, adapters=lambda: list(adapters),
                           jobs=list, train=train, models=lambda: ["shared/ft"])
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    monkeypatch.setattr("bankdesk.nb._ws", lambda: fake)
    monkeypatch.setattr(audit, "models_config", lambda: {"fine_tuned": {"adapter": "shared/ft"}})
    run = audit.train_patch(n=40)
    assert trained[0]["recipe"] == {**audit.PATCH_TRAINING, "init_adapter": "shared/ft"} and len(trained[0]["rows"]) == 40
    patched = run.wait()
    assert patched == audit.Agent("03-ana/table-patch", "fine-tuned model + table patch")
    again = audit.train_patch(n=40)  # a tablemate (or a rerun) gets the table's patch without a new run
    assert len(trained) == 1 and again.adapter == "03-ana/table-patch"


def test_a_scripted_stand_in_has_no_weights_to_train(monkeypatch, capsys):
    monkeypatch.setattr(audit, "PATCH_CALLS", 20)
    fake = SimpleNamespace(me=lambda: {"user": "03-ana", "table": 3}, models=list, adapters=list,
                           train=lambda *a, **k: pytest.fail("nothing should train"))
    monkeypatch.setattr(audit, "_ws", lambda: fake)
    run = audit.train_patch(n=20)
    assert run.job is None and run.wait() is None and "nothing trains here" in capsys.readouterr().out


def test_the_stand_in_used_on_a_laptop_is_a_scripted_agent():
    assert mock_policy.profile_for("shared/all-hindsight-fixed-300-s0").name == "all-hindsight-fixed"
