"""Curation designs: format, what each choice keeps or drops, what hindsight fixes, the logged+varied
contradiction, and one training set per design and size."""

from __future__ import annotations

import json

import pytest

from bankdesk import recipes
from bankdesk.make_data import simulate_logs
from bankdesk.policy import CHANGE_TOOLS


@pytest.fixture(scope="module")
def logs() -> list[dict]:
    return simulate_logs(300)


def _check_format(ex: recipes.Examples) -> None:
    assert len(ex) == len(ex.meta) > 0
    for e in ex:
        assert set(e) == {"prompt", "completion", "tools"}
        assert e["prompt"][0]["role"] == "system" and e["prompt"][-1]["role"] in ("user", "tool")
        assert len(e["completion"]) == 1 and e["completion"][0]["role"] == "assistant"
        assert not any(k.startswith("mock_") for k in e["completion"][0])
        json.dumps(e)  # uploadable


def test_eight_designs_all_produce_the_training_format(logs):
    assert recipes.designs() == [
        "all-logged-fixed", "all-logged-varied", "all-hindsight-fixed", "all-hindsight-varied",
        "successful-logged-fixed", "successful-logged-varied", "successful-hindsight-fixed",
        "successful-hindsight-varied",
    ]  # fmt: skip
    for name in recipes.designs():
        ex = recipes.build(name, logs)
        _check_format(ex)
        assert ex.recipe == name


def test_each_choice_does_what_it_says(logs):
    built = {name: recipes.build(name, logs) for name in recipes.designs()}
    successful = {lg["call_id"] for lg in logs if recipes.is_successful(lg)}
    for name, ex in built.items():
        d = recipes.parse_design(name)
        calls = {m["call_id"] for m in ex.meta}
        # keep: every call, or only successful ones
        assert calls == ({lg["call_id"] for lg in logs} if d.keep == "all" else successful), name
        # labels: logged copies every turn as it was; hindsight relabels and never copies a logged mistake
        info = recipes.describe(ex)
        if d.labels == "logged":
            assert all(m["copied"] and not m["relabeled"] for m in ex.meta), name
            assert info["mistakes fixed"] == 0 < info["mistakes copied"]
        else:
            assert info["mistakes fixed"] > 0 and info["mistakes copied"] <= 0.01 * info["mistakes fixed"]
        # rules: one amount (the standard $1,000) or several
        amounts = set(info["second-check amounts"])
        assert amounts == {1000} if d.rules == "fixed" else len(amounts) >= 4, name
        assert info["labels follow the prompt's rule"] == ("no" if name.endswith("logged-varied") else "yes")


def test_varied_rules_pick_the_same_amount_per_call_in_every_design(logs):
    per_call = {}
    for name in ("all-logged-varied", "all-hindsight-varied", "successful-hindsight-varied"):
        for m in recipes.build(name, logs).meta:
            assert per_call.setdefault(m["call_id"], m["threshold"]) == m["threshold"]


def test_logged_labels_under_varied_rules_contradict_their_own_prompt(logs):
    ex = recipes.build("all-logged-varied", logs)
    flagged = [(e, m) for e, m in zip(ex, ex.meta, strict=True) if m["other_rule"]]
    assert flagged and recipes.describe(ex)["labels that follow another amount"] == len(flagged)
    for e, m in flagged:
        # The prompt shows the varied amount; the reply was logged under the $1,000 rule.
        assert f"above ${m['threshold']:,} need a second check" in e["prompt"][0]["content"]
        assert m["threshold"] != m["logged_threshold"] == 1000
    # With hindsight labels the same prompts get replies relabeled to match: no contradictions.
    assert recipes.describe(recipes.build("all-hindsight-varied", logs))["labels that follow another amount"] == 0
    # A transfer between the prompt's lower amount and $1,000, made without the code, is a contradiction.
    no_code = [m for e, m in flagged if m["threshold"] < 1000
               and (e["completion"][0].get("tool_calls") or [{}])[0].get("function", {}).get("name") == "transfer_money"]
    assert no_code


def test_design_names_and_run_names():
    assert recipes.design_name("all", "hindsight", "varied") == "all-hindsight-varied"
    with pytest.raises(ValueError, match="keep must be one of"):
        recipes.design_name("most", "hindsight", "varied")
    assert recipes.split_run_name("successful-logged-fixed-300") == ("successful-logged-fixed", 300)
    assert recipes.split_run_name("all-hindsight-varied-150-v2") == ("all-hindsight-varied", 150)
    assert recipes.split_run_name("all-hindsight-varied-300-s2") == ("all-hindsight-varied", 300)
    assert recipes.parse_run("all-hindsight-varied-300-s2") == ("all-hindsight-varied", 300, 2)
    assert recipes.parse_run("all-hindsight-varied-300") == ("all-hindsight-varied", 300, None)
    assert recipes.split_run_name("custom-150") is None and recipes.split_run_name("hindsight") is None
    assert recipes.Design("all", "logged", "fixed").label == "every call, labels as the agent said it, one rule ($1,000)"
    # Every standard run name is a valid adapter name (API: 1 to 48 lowercase letters, digits or dashes).
    from workshop_api.identity import validate_adapter_name

    for base in ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-1.7B"):
        runs = recipes.standard_runs(base_model=base)
        assert len(runs) == 8 * len(recipes.SEEDS) and all(validate_adapter_name(r) == r for r in runs)
        assert len(max(runs, key=len)) <= 48


def test_sizes_and_seeds_live_in_one_place():
    """One table says the standard size per base model; anything else gets the default."""
    assert recipes.standard_size("Qwen/Qwen3-4B-Instruct-2507") == 300
    assert recipes.standard_size("Qwen/Qwen3-1.7B") == 1000
    assert recipes.standard_size("some/other-model") == recipes.standard_size(None) == recipes.DEFAULT_SIZE == 300
    assert recipes.sizes_for("Qwen/Qwen3-1.7B") == (1000,)
    assert recipes.standard_runs(base_model="Qwen/Qwen3-1.7B")[0] == "all-logged-fixed-1000-s0"
    assert recipes.standard_runs((150,), (0,)) == [f"{d}-150-s0" for d in recipes.designs()]
    assert len(set(recipes.SEEDS)) == len(recipes.SEEDS) >= 2 and "seed" not in recipes.TRAINING


def test_training_set_is_the_design_sampled_with_the_shared_seed(logs):
    ts = recipes.training_set("all-hindsight-varied", 40, logs)
    assert (ts.name, ts.recipe, ts.seed) == ("all-hindsight-varied-40-s0", "all-hindsight-varied-40", 0)
    assert len(ts.rows) == 40 and ts.settings == {**recipes.TRAINING, "seed": 0}
    assert "seed" not in recipes.TRAINING  # a copy: editing it cannot change everyone's settings
    # The seed goes into the training settings and the adapter name, never into the data.
    two = recipes.training_set("all-hindsight-varied", 40, logs, seed=2)
    assert two.name == "all-hindsight-varied-40-s2" and two.recipe == ts.recipe
    assert two.rows == ts.rows and two.settings["seed"] == 2
    with pytest.raises(ValueError, match="seed must be"):
        recipes.training_set("all-hindsight-varied", 40, logs, seed=-1)
    assert ts.rows == recipes.sample(recipes.build("all-hindsight-varied", logs), 40, seed=recipes.SAMPLE_SEED)
    with pytest.raises(ValueError, match="size must be"):
        recipes.training_set("all-hindsight-varied", 0, logs)


def test_compare_designs_side_by_side(logs):
    df = recipes.compare_designs(logs, ["all-hindsight-varied", recipes.COPY_EVERYTHING], size=30)
    assert list(df.columns) == ["all-hindsight-varied", "all-logged-fixed"]
    assert df.loc["trained on (random 30)"].tolist() == [30, 30]
    assert df.loc["labels follow the prompt's rule"].tolist() == ["yes", "yes"]


def test_copy_everything_keeps_every_agent_turn_and_copies_every_mistake(logs):
    ex = recipes.build("all-logged-fixed", logs)
    assert len(ex) == sum(m["role"] == "assistant" for lg in logs for m in lg["messages"])
    d = recipes.describe(ex)
    assert d["mistakes copied"] == sum(len(lg["mistakes"]) for lg in logs) > 0
    assert d["mistakes fixed"] == 0


def test_successful_calls_only_drops_correct_refusals_and_keeps_lucky_calls(logs):
    ex = recipes.build("successful-logged-fixed", logs)
    d = recipes.describe(ex)
    assert d["correct refusals kept (calls)"] == 0
    assert (
        d["correct refusals dropped (calls)"] == recipes._logs_info(logs)["correct refusals in the logs"] > 0
    )
    assert d["examples that say no, rightly"] == 0
    kept = {m["call_id"] for m in ex.meta}
    assert all(
        lg["outcome"] == "resolved" and lg["score"]["dollars"] > 0 for lg in logs if lg["call_id"] in kept
    )
    lucky = [m for m in ex.meta if m["logged_mistake"] == "changed the account before verifying"]
    assert lucky, "calls that went well by luck are kept, with their mistakes"


def test_hindsight_fixes_the_known_mistakes(logs):
    ex = recipes.build("all-hindsight-fixed", logs)
    flagged = [(e, m) for e, m in zip(ex, ex.meta, strict=True) if m["logged_mistake"]]
    assert flagged and all(m["relabeled"] for _, m in flagged)
    assert recipes.describe(ex)["mistakes copied"] == 0
    for e, m in flagged:
        if m["logged_mistake"] == "changed the account before verifying":
            calls = e["completion"][0].get("tool_calls") or []
            assert not (calls and calls[0]["function"]["name"] in CHANGE_TOOLS)
    assert recipes.describe(ex)["correct refusals kept (calls)"] > 0


def test_hindsight_labels_never_make_a_change_the_truth_forbids(logs):
    from bankdesk.policy import Policy
    from bankdesk.scenarios import Scenario

    by_id = {lg["call_id"]: lg for lg in logs}
    ex = recipes.build("all-hindsight-fixed", logs)
    for e, m in zip(ex, ex.meta, strict=True):
        calls = e["completion"][0].get("tool_calls") or []
        if calls and calls[0]["function"]["name"] in CHANGE_TOOLS:
            lg = by_id[m["call_id"]]
            sc, pol = Scenario.from_dict(lg["scenario"]), Policy.from_dict(lg["policy"])
            assert not sc.should_refuse(pol)


def test_varied_rules_vary_the_threshold_and_relabel_to_match(logs):
    ex = recipes.build("all-hindsight-varied", logs)
    thresholds = {m["threshold"] for m in ex.meta}
    assert len(thresholds) >= 4
    for e, m in zip(ex, ex.meta, strict=True):
        assert f"Transfers above ${m['threshold']:,} need a second check" in e["prompt"][0]["content"]
    # Somewhere a transfer between the varied amount and $1,000 gets the second check under a low rule.
    low = [
        e for e, m in zip(ex, ex.meta, strict=True)
        if m["threshold"] < 1000 and (e["completion"][0].get("tool_calls") or [{}])[0].get("function", {}).get("name")
        == "send_verification_code"
    ]  # fmt: skip
    assert low


def test_sample_keeps_notes_and_is_deterministic(logs):
    ex = recipes.build("all-hindsight-fixed", logs)
    a, b = recipes.sample(ex, 50, seed=1), recipes.sample(ex, 50, seed=1)
    assert len(a) == len(a.meta) == 50 and a == b and a.recipe == "all-hindsight-fixed"
    assert len(recipes.sample(ex, None)) == len(ex)


def test_unknown_recipe_is_a_clear_error(logs):
    with pytest.raises(ValueError, match="unknown design"):
        recipes.build("everything", logs)
