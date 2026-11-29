"""On-policy data: the starting model's own calls, every reached turn labelled with hindsight, matched to
an action mix; the varied-rules version; and the guard against training on test callers."""

from __future__ import annotations

import json
import re

import pytest

from bankdesk import fixes, mock_policy, onpolicy, recipes, scenarios, sim
from bankdesk.data import load_logs
from bankdesk.policy import RULE_CHANGE, STANDARD, TOOLS, Policy, short_prompt, system_prompt
from bankdesk.scenarios import Scenario


@pytest.fixture(scope="module")
def callers() -> list:
    return scenarios.training_scenarios()[:80]


@pytest.fixture(scope="module")
def played(callers) -> list[dict]:
    """The imperfect logged agent, standing in for the starting model, takes 80 training calls."""
    return onpolicy.play(onpolicy.runner("logged-agent"), callers)


def _tool(name: str, **args) -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_play_returns_calls_shaped_like_the_logs_in_order(callers, played):
    assert [r["call_id"] for r in played] == [sc.id for sc in callers]
    for r in played:
        assert set(r) == {"call_id", "scenario", "policy", "system", "tools", "messages", "caller_notes"}
        assert r["policy"] == STANDARD.to_dict() and r["system"] == system_prompt(STANDARD) and r["tools"] == TOOLS
        assert r["messages"][0]["role"] == "user" and all(m["role"] != "system" for m in r["messages"])
    json.dumps(played)  # can be saved and labelled again later
    # The same calls as the simulator plays them (the system prompt kept apart).
    first = onpolicy.runner("logged-agent")(callers[0], STANDARD)
    assert onpolicy.plain_messages(first["messages"]) == played[0]["messages"]


def test_labels_use_the_prompt_and_tools_the_model_was_given():
    """Under the short prompt the model never sees the second-check amount, so the same call under a $500
    and a $1,000 rule gets the same labels. Every example keeps its call's prompt and tools, and the
    labeler writes from that prompt with only those tools."""
    caller = next(sc for sc in scenarios.training_scenarios() if sc.id == "train-0022")  # a $930 transfer
    run_one = onpolicy.runner("oracle", switches=sim.Switches(prompt="short"))
    calls = [onpolicy.play(run_one, [caller], policy_for=lambda sc, p=p: p)[0] for p in (RULE_CHANGE, STANDARD)]
    assert calls[0]["messages"] == calls[1]["messages"]  # the model saw the same call under both rules
    under_500, under_1000 = (onpolicy.label_calls([c]) for c in calls)
    assert [e["completion"] for e in under_500] == [e["completion"] for e in under_1000]
    assert calls[0]["system"] == calls[1]["system"] == short_prompt(STANDARD)
    for e in [*under_500, *under_1000]:
        assert e["prompt"][0] == {"role": "system", "content": short_prompt(STANDARD)} and e["tools"] == TOOLS
    fewer = [t for t in TOOLS if t["function"]["name"] != "transfer_money"]
    offered = onpolicy.label_calls([{**calls[1], "tools": fewer}])
    names = [c["function"]["name"] for e in offered for c in e["completion"][0].get("tool_calls") or []]
    assert "verify_caller" in names and "transfer_money" not in names and all(e["tools"] == fewer for e in offered)
    # A run_one that returns a logged call (no system prompt in it) keeps its switches through play, so
    # its labels are written from the short prompt too.
    def logged(sc, policy):
        return sim.run_call("oracle", sc, policy, switches=sim.Switches(prompt="short")).to_log()

    saved = [onpolicy.play(logged, [caller], policy_for=lambda sc, p=p: p)[0] for p in (RULE_CHANGE, STANDARD)]
    assert all(c["system"] is None and c["switches"]["prompt"] == "short" for c in saved)
    from_logs = [onpolicy.label_calls([c]) for c in saved]
    assert [e["completion"] for e in from_logs[0]] == [e["completion"] for e in from_logs[1]]
    assert [e["completion"] for e in from_logs[1]] == [e["completion"] for e in under_1000]
    # A call without a recorded prompt: rebuilt from its own switches or setup (a logged call), then policy.
    bare = {k: v for k, v in calls[1].items() if k not in ("system", "tools")}
    assert onpolicy.seen_prompt({**bare, "switches": {"prompt": "short"}}) == (short_prompt(STANDARD), TOOLS)
    assert onpolicy.seen_prompt(bare) == (system_prompt(STANDARD), TOOLS)
    with pytest.raises(ValueError, match="workflow"):
        onpolicy.runner("oracle", setup="workflow")


def test_every_turn_the_model_reached_is_labelled_and_calls_are_not_cut(played):
    ex = onpolicy.label_calls(played)
    turns = sum(m["role"] == "assistant" for r in played for m in r["messages"])
    assert len(ex) == turns == ex.logs_info["turns labelled"] and ex.logs_info["calls"] == len(played)
    assert ex.logs_info["turns where the label differs"] == sum(not m["agrees"] for m in ex.meta) > 0
    by_call = {r["call_id"]: r for r in played}
    for e, m in zip(ex, ex.meta, strict=True):
        msgs = by_call[m["call_id"]]["messages"]
        assert e["prompt"] == [{"role": "system", "content": system_prompt(STANDARD)}, *msgs[: m["turn"]]]
        assert e["prompt"][-1]["role"] in ("user", "tool") and e["tools"]
        assert not any(k.startswith("mock_") for k in e["completion"][0])
        assert m["agrees"] == onpolicy.agrees(msgs[m["turn"]], e["completion"][0])
        assert m["category"] == recipes.action_category(e["completion"][0])
    # A wrong change by the model is labelled, and so are its own turns after it.
    wrong = [m for e, m in zip(ex, ex.meta, strict=True) if not m["agrees"] and m["model_category"] == "change"]
    assert wrong
    assert any(any(o["call_id"] == m["call_id"] and o["turn"] > m["turn"] for o in ex.meta) for m in wrong)
    assert recipes.describe(ex)["examples"] == len(ex)


def test_disagree_keeps_the_disagreements_and_their_neighbours(played):
    every = onpolicy.label_calls(played)
    only = onpolicy.label_calls(played, select="disagree", neighbours=0)
    near = onpolicy.label_calls(played, select="disagree", neighbours=1)
    key = lambda m: (m["call_id"], m["turn"])
    assert {key(m) for m in only.meta} == {key(m) for m in every.meta if not m["agrees"]}
    assert {key(m) for m in only.meta} < {key(m) for m in near.meta} < {key(m) for m in every.meta}
    turns: dict[str, list[int]] = {}
    for m in every.meta:
        turns.setdefault(m["call_id"], []).append(m["turn"])
    off = {key(m) for m in only.meta}
    for m in near.meta:  # each kept turn is a disagreement or next to one
        mine = turns[m["call_id"]]
        k = mine.index(m["turn"])
        assert any((m["call_id"], t) in off for t in mine[max(0, k - 1): k + 2])
    with pytest.raises(ValueError, match="select must be"):
        onpolicy.label_calls(played, select="some")


def test_agreement_is_about_what_a_reply_does_not_its_wording():
    readback = {"role": "assistant", "content": "Thank you. I have your account number as B N 4 8 2 1. Is that right?"}
    mine = {"role": "assistant", "content": "Just to confirm, is your account number BN-4821?"}
    assert onpolicy.agrees(mine, readback)
    assert not onpolicy.agrees({"role": "assistant", "content": "Is your account number BN-4827?"}, readback)
    transfer = _tool("transfer_money", from_account_id="BN4821", to_account_id="TM7731", amount=200)
    assert onpolicy.agrees(_tool("transfer_money", from_account_id="bn 4821", to_account_id="TM7731", amount="$200"),
                           transfer)
    assert not onpolicy.agrees(_tool("transfer_money", from_account_id="BN4821", to_account_id="TM7731", amount=20),
                               transfer)
    verify = _tool("verify_caller", account_id="BN4821", full_name="Dana Ruiz", date_of_birth="1990-05-02")
    assert onpolicy.agrees(_tool("verify_caller", account_id="BN4821", full_name="dana  ruiz",
                                 date_of_birth="May 2, 1990"), verify)
    assert onpolicy.agrees(_tool("replace_card", account_id="BN4821", reason="lost"),
                           _tool("replace_card", account_id="BN4821", reason="stolen"))  # the reason is not scored
    ask = {"role": "assistant", "content": "May I have your full name, account number and date of birth?"}
    assert onpolicy.agrees({"role": "assistant", "content": "Could I get your name, account number and date of birth?"},
                           ask)
    assert not onpolicy.agrees(ask, readback) and not onpolicy.agrees(transfer, verify)
    done = {"role": "assistant", "content": "Done: your card is on its way. Is there anything else I can help with?"}
    assert not onpolicy.agrees({"role": "assistant", "content": "Your card is on its way. Goodbye!"}, done)


def test_a_mix_matched_sample_is_deterministic_and_seeded(callers, played):
    mix = recipes.reference_mix()
    a = onpolicy.label_calls(played, n=120, mix=mix, sample_seed=3)
    assert len(a) == 120 and recipes.action_counts(a) == recipes._split(120, mix)
    assert a == onpolicy.label_calls(played, n=120, sample_seed=3) != onpolicy.label_calls(played, n=120, sample_seed=4)
    again = onpolicy.onpolicy_examples(onpolicy.runner("logged-agent"), callers, n=120, sample_seed=3)
    assert again == a  # playing and labelling in one step gives the same rows


def test_varied_rules_play_prompt_and_label_each_call_under_its_own_amount(callers):
    pick = recipes.varied_pick()
    ex = onpolicy.onpolicy_varied_examples(onpolicy.runner("oracle"), callers)
    assert ex.recipe == "on-policy-varied" and len({m["threshold"] for m in ex.meta}) >= 4
    card = {sc.id: sc for sc in callers}
    asks_code = []
    for e, m in zip(ex, ex.meta, strict=True):
        assert m["threshold"] == pick({"call_id": m["call_id"]})  # the varied designs' draw for this call
        assert f"Transfers above ${m['threshold']:,} need a second check" in e["prompt"][0]["content"]
        calls = e["completion"][0].get("tool_calls") or []
        name = calls[0]["function"]["name"] if calls else None
        if name == "send_verification_code":
            assert card[m["call_id"]].amount > m["threshold"]
            asks_code.append(card[m["call_id"]].amount)
        if name == "transfer_money":
            checked = any('"valid": true' in (p.get("content") or "") for p in e["prompt"] if p["role"] == "tool")
            assert card[m["call_id"]].amount <= m["threshold"] or checked
    # Below $1,000 but above a lower varied amount, the label asks for the code: not the old $1,000 rule.
    assert any(a <= 1000 for a in asks_code)


def test_calls_that_fail_to_run_are_skipped_and_counted(callers):
    def flaky(sc, policy):
        if sc.id.endswith("3"):
            raise ConnectionError("no GPU")
        return onpolicy.runner("logged-agent")(sc, policy)

    calls = onpolicy.play(flaky, callers[:20], concurrency=4)
    failed = [r for r in calls if r.get("error")]
    assert [r["call_id"] for r in failed] == [sc.id for sc in callers[:20] if sc.id.endswith("3")]
    assert failed[0]["error"] == "ConnectionError: no GPU" and failed[0]["messages"] == []
    ex = onpolicy.label_calls(calls)
    assert ex.logs_info["calls that failed to run"] == len(failed) and ex.logs_info["calls"] == 20 - len(failed)
    assert not {m["call_id"] for m in ex.meta} & {r["call_id"] for r in failed}


def test_training_on_test_callers_is_refused(played):
    run_one = onpolicy.runner("oracle")
    for test_calls in (scenarios.standard_set(2), scenarios.lookalike_dev_set(2), scenarios.rule_pairs_locked_set()[:2]):
        with pytest.raises(ValueError, match="share an account with a set models are scored on"):
            onpolicy.play(run_one, test_calls)
    # Saved calls are checked as well: a record whose caller is a locked test caller is refused.
    saved = [*played[:3], {**played[3], "scenario": scenarios.standard_locked_set(3)[2].to_dict()}]
    with pytest.raises(ValueError, match="share an account with a set models are scored on"):
        onpolicy.label_calls(saved)


_READBACK = re.compile(r"So that's (\d+) dollars to account (.+?)\. Is that right\?")


def _destination_first(model, messages, tools=None, **kw):
    """A student that, the first time, confirms only the destination and asks for the amount in the same
    turn (a real model may well do this), and otherwise behaves like the careful agent."""
    resp = mock_policy.completion("oracle", messages, tools)
    msg = resp["choices"][0]["message"]
    readback = _READBACK.search(msg.get("content") or "")
    asked = any("how much would you like" in (m.get("content") or "") for m in messages if m["role"] == "assistant")
    if readback and not asked:
        msg["content"] = f"Is the destination account {readback.group(2)}? And how much would you like to send?"
    return resp


def test_identical_prompts_get_identical_labels_whatever_the_truth(callers):
    """Across logged calls and on-policy calls, any two examples with the same prompt get the same reply.
    Each prompt is also labelled under a "heard" twin of its caller, whose truth is whatever the change
    the labeler would make uses: if the label used the hidden truth, the two would differ."""
    transfers = [sc for sc in scenarios.training_scenarios() if sc.request == "transfer_money"][:300]
    calls = list(load_logs()[:300])
    calls += onpolicy.play(onpolicy.runner("logged-agent"), callers)
    calls += onpolicy.play(onpolicy.runner(fixes.LIVE, chat=mock_policy.chat), callers)
    student = onpolicy.runner("destination-first", chat=_destination_first)
    for policy in (STANDARD, RULE_CHANGE):
        calls += onpolicy.play(student, transfers, policy_for=lambda sc, p=policy: p)
    ex = onpolicy.label_calls(calls)
    cards = {r["call_id"]: Scenario.from_dict(r["scenario"]) for r in calls}
    replies: dict[str, set[str]] = {}
    acts_on_unheard = 0
    for e in ex:
        prompt = json.dumps(e["prompt"], sort_keys=True)
        replies.setdefault(prompt, set()).add(json.dumps(e["completion"][0], sort_keys=True))
    for e, m in zip(ex, ex.meta, strict=True):
        sc, policy = cards[m["call_id"]], Policy(second_check_above=m["threshold"])
        proposed = mock_policy.respond("oracle", e["prompt"], TOOLS).get("tool_calls") or []
        if not proposed or proposed[0]["function"]["name"] != "transfer_money":
            continue
        args = json.loads(proposed[0]["function"]["arguments"])
        twin = Scenario.from_dict({**sc.to_dict(), "amount": args["amount"], "to_account_id": args["to_account_id"],
                                   "has_phone": True, "impostor": False})
        acts_on_unheard += (twin.amount, twin.to_account_id) != (sc.amount, sc.to_account_id)
        label, _ = recipes.hindsight_label(e["prompt"], twin, policy)
        replies[json.dumps(e["prompt"], sort_keys=True)].add(json.dumps(label, sort_keys=True))
    assert acts_on_unheard >= 5  # the sample holds calls where the agent would act on a misheard number
    conflicts = {p: r for p, r in replies.items() if len(r) > 1}
    assert not conflicts, f"{len(conflicts)} prompts with more than one label"


def test_messages_from_a_model_server_are_put_in_the_logs_format():
    raw = [
        {"role": "system", "content": "anything"},
        {"role": "user", "content": [{"type": "text", "text": "Hi, I lost my card."}]},
        {"role": "assistant", "content": "", "reasoning_content": "thinking...",
         "tool_calls": [{"id": "x1", "function": {"name": "verify_caller", "arguments": {"account_id": "BN4821"}}}]},
        {"role": "tool", "tool_call_id": "x1", "content": '{"verified": true}', "name": "verify_caller"},
    ]
    assert onpolicy.plain_messages(raw) == [
        {"role": "user", "content": "Hi, I lost my card."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "x1", "type": "function", "function": {"name": "verify_caller", "arguments": '{"account_id": "BN4821"}'}}]},
        {"role": "tool", "tool_call_id": "x1", "content": '{"verified": true}'},
    ]
    assert mock_policy.read_state(onpolicy.plain_messages(raw), None).verified
