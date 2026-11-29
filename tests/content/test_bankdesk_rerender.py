"""Saying a logged call's caller turns again in another wording: every caller turn is noted as rendered,
the same call comes back word for word in its own wording, another wording changes only the caller's
words (the same numbers heard the same way, the same labels), turns that cannot be said faithfully are
refused, and wording tables can be merged."""

from __future__ import annotations

import json

import pytest

from bankdesk import data, make_data, mock_policy, noise, onpolicy, recipes, scenarios, sim, wording
from bankdesk.caller import ids_in
from bankdesk.rerender import check, rerender, rerender_examples
from bankdesk.sim import Switches


@pytest.fixture(scope="module")
def logs() -> list[dict]:
    return json.loads(json.dumps(make_data.simulate_logs(2000)))  # as read back from the file


def _users(call: dict) -> list[str]:
    return [m["content"] for m in call["messages"] if m["role"] == "user"]


# -- notes -------------------------------------------------------------------------------------------------


def test_every_caller_turn_is_noted_and_the_shipped_text_is_unchanged(logs):
    shipped = data.read_jsonl(data.REPO_DATA / data.LOGS_FILE)
    assert [lg["messages"] for lg in logs] == [lg["messages"] for lg in shipped]  # the text, byte for byte
    for lg in logs:
        notes = lg["caller_notes"]
        assert notes["wording"] == "default" and len(notes["turns"]) == len(_users(lg)), lg["call_id"]
        assert all(turn["items"] and not turn.get("unannotated") for turn in notes["turns"]), lg["call_id"]
    heard = [
        it["heard"] for lg in logs for t in lg["caller_notes"]["turns"] for it in t["items"] if "heard" in it
    ]
    assert any("account" in h for h in heard) and any("amount" in h for h in heard)


def test_played_records_keep_the_notes():
    run_one = onpolicy.runner("logged-agent", chat=mock_policy.chat)
    for rec in onpolicy.play(run_one, scenarios.training_scenarios(4), concurrency=1):
        assert len(rec["caller_notes"]["turns"]) == len(_users(rec)) > 0


# -- saying a call again ------------------------------------------------------------------------------------


def test_the_same_wording_gives_back_every_call_word_for_word(logs):
    again = [rerender(lg, "default") for lg in logs]
    assert all(r is not None and r["messages"] == lg["messages"] for r, lg in zip(again, logs, strict=True))


def test_another_wording_changes_only_the_callers_words(logs):
    said = [(lg, rerender(lg, "alt-dev", seed=0)) for lg in logs[:400]]
    kept = [(lg, r) for lg, r in said if r is not None]
    assert len(kept) >= 0.95 * len(said)
    changed = 0
    for lg, r in kept:
        assert check(lg, r) == [], lg["call_id"]
        for a, b in zip(lg["messages"], r["messages"], strict=True):
            if a["role"] != "user":
                assert a == b  # agent turns, tool calls and tool results untouched
            else:
                assert ids_in(a["content"]) == ids_in(b["content"])  # the same numbers, heard the same way
                changed += a["content"] != b["content"]
        assert (r["score"], r["mistakes"]) == (lg["score"], lg["mistakes"])
    assert changed > 0.9 * sum(len(_users(lg)) for lg, _ in kept)
    assert rerender(logs[0], "alt-dev", seed=0) == rerender(logs[0], "alt-dev", seed=0)  # repeatable
    assert (
        rerender(logs[0], "alt-dev", seed=1)["messages"] != rerender(logs[0], "alt-dev", seed=0)["messages"]
    )


def test_an_example_keeps_its_label_and_shares_its_calls_words(logs):
    calls = logs[:150]
    examples = recipes.build_design("all-hindsight-varied", calls)
    said = rerender_examples(examples, calls, "alt-dev")
    info = said.rerender_info
    assert info["said again"] + info["refused"] == info["examples"] == len(examples)
    assert info["said again"] >= 0.95 * info["examples"]
    by_turn = {(m["call_id"], m["turn"]): ex for ex, m in zip(examples, examples.meta, strict=True)}
    prompts: dict[str, list] = {}
    for ex, m in zip(said, said.meta, strict=True):
        old = by_turn[m["call_id"], m["turn"]]
        assert ex["completion"] == old["completion"] and ex["tools"] == old["tools"]  # the label stays
        assert ex["prompt"][0] == old["prompt"][0] and len(ex["prompt"]) == len(old["prompt"])
        prompts.setdefault(m["call_id"], []).append(ex["prompt"])
    for cut in prompts.values():  # every example of a call is a cut of the same re-worded call
        longest = max(cut, key=len)
        assert all(p == longest[: len(p)] for p in cut)


# -- refusing what cannot be said faithfully ----------------------------------------------------------------


def test_a_turn_that_lost_a_word_that_matters_is_refused_where_the_words_change(logs):
    lost = next(
        lg for lg in logs
        if any(noise.is_key_word(w) for t in lg["caller_notes"]["turns"] for it in t["items"]
               for _, _, w in it.get("dropped", []))
    )  # fmt: skip
    assert rerender(lost, "alt-dev") is None  # "right" lost from "Yes, that's right.": not in other words
    assert rerender(lost, "default")["messages"] == lost["messages"]  # the same sentence: the same loss


def _one_turn_call(heard_id: str) -> dict:
    """A call whose caller gave its account number once, heard as ``heard_id``."""
    note = {"kind": "give_account_number", "slots": {"account": "WF7190"}, "heard": {"account": heard_id}}
    return {"call_id": "t", "messages": [{"role": "user", "content": f"My account number is {noise.spoken_id(heard_id)}."}],
            "caller_notes": {"wording": "default", "turns": [{"items": [note]}]}}  # fmt: skip


def test_a_turn_the_agent_would_hear_differently_is_refused():
    oh = wording.from_dict(
        {"name": "oh", "phrasings": {"give_account_number": ["{account}, oh, that's mine."]}}
    )
    plain = wording.from_dict({"name": "plain", "phrasings": {"give_account_number": ["That's {account}."]}})
    dropped_digit = _one_turn_call("WF719")
    assert rerender(dropped_digit, plain)["messages"][0]["content"] == "That's W F 7 1 9."
    assert rerender(dropped_digit, oh) is None  # "W F 7 1 9, oh," reads as W F 7 1 9 0
    assert rerender(_one_turn_call("WF7190"), oh) is not None
    assert rerender({**dropped_digit, "caller_notes": None}, plain) is None  # no notes: nothing to go on


def test_check_names_what_the_agent_would_see_differently(logs):
    lg = logs[3]
    good = rerender(lg, "alt-dev")
    assert check(lg, good) == []
    bad = json.loads(json.dumps(good))
    user = next(m for m in bad["messages"] if m["role"] == "user" and ids_in(m["content"]))
    user["content"] = user["content"].replace(
        ids_in(user["content"])[0][-1], "0" if ids_in(user["content"])[0][-1] != "0" else "1"
    )
    agent = next(m for m in bad["messages"] if m["role"] == "assistant")
    agent["content"] = (agent["content"] or "") + " Extra words."
    problems = check(lg, bad)
    assert any("account numbers" in p for p in problems) and any("(assistant) changed" in p for p in problems)
    example = recipes.build_design("all-logged-fixed", [lg])[2]
    moved = {**example, "completion": [{"role": "assistant", "content": "Something else."}]}
    assert "the completion changed" in check(example, moved, lg)


# -- merging tables ------------------------------------------------------------------------------------------


def test_wording_tables_merge_for_a_training_mix():
    dev, locked = wording.load("alt-dev"), wording.load("alt-locked")
    both = wording.load("alt-dev+alt-locked")
    assert both.name == "alt-dev+alt-locked"
    for kind in wording.DEFAULT:
        assert set(both.phrasings[kind]) == set(dev.phrasings[kind]) | set(locked.phrasings[kind])
    assert both.habits == {h: (dev.habits.get(h, 0) + locked.habits.get(h, 0)) / 2 for h in wording.HABITS}
    with_default = wording.merge([wording.DEFAULT_WORDING, dev])
    assert wording.DEFAULT_TEXT["give_dob"] in with_default.phrasings["give_dob"]
    sw = Switches(caller_wording="alt-dev+alt-locked")
    assert sw.label().endswith("caller wording alt-dev+alt-locked")
    res = sim.run_call("logged-agent", scenarios.standard_set()[0], chat=mock_policy.chat, switches=sw)
    assert res.caller_notes["wording"] == "alt-dev+alt-locked" and not res.error
