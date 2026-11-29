"""The scripted agents behind dev mode: they must show the workshop's lessons in the right order."""

from __future__ import annotations

import pytest

from bankdesk import mock_policy, scenarios, score, sim
from bankdesk.policy import RULE_CHANGE, STANDARD

MODELS = ("claude", "base", "approve-everything", "shared/all-logged-fixed-150", "shared/successful-logged-fixed-150",
          "07-maria/all-hindsight-fixed-150", "07-ana/all-hindsight-varied-150", "07-li/all-logged-varied-300",
          "07-bo/successful-hindsight-varied-150")  # fmt: skip
HS, HV = "07-maria/all-hindsight-fixed-150", "07-ana/all-hindsight-varied-150"


@pytest.fixture(scope="module")
def standard() -> dict[str, dict]:
    calls = scenarios.standard_set()
    return {
        m: score.summarize(sim.run_eval(m, calls, STANDARD, chat=mock_policy.chat, progress=False))
        for m in MODELS
    }


@pytest.fixture(scope="module")
def rule() -> dict[str, dict]:
    calls = scenarios.rule_change_set()
    return {
        m: score.summarize(sim.run_eval(m, calls, RULE_CHANGE, chat=mock_policy.chat, progress=False))
        for m in MODELS
    }


def _d(summary: dict, model: str) -> float:
    return summary[model]["dollars_per_call"]


def test_standard_set_ordering(standard):
    hs, so, ac, base = (
        _d(standard, m) for m in (HS, "shared/successful-logged-fixed-150", "shared/all-logged-fixed-150", "base")
    )
    assert hs > so and hs > ac
    assert so > base and ac > base


def test_varied_rules_survive_the_rule_change_and_fixed_hindsight_does_not(rule):
    assert _d(rule, HV) > _d(rule, HS) + 5
    assert _d(rule, "claude") > _d(rule, HS)
    # Varied prompts with logged labels do not help: the labels taught the model to ignore the prompt.
    assert _d(rule, HV) > _d(rule, "07-li/all-logged-varied-300") + 5


@pytest.mark.xfail(reason="under the measured-scale patience curve the scripted Claude stand-in no longer loses callers "
                   "to slow replies; the laptop-mode stand-in is being redesigned with the notebooks")
def test_claude_is_strong_but_slower(standard):
    assert standard["claude"]["response_ms"] > 3 * standard["base"]["response_ms"]
    assert _d(standard, "claude") > _d(standard, "base")
    assert standard["claude"]["hang_up_rate"] > standard[HS]["hang_up_rate"]


def test_approve_everything_resolves_everything_and_pays_for_it(standard):
    s = standard["approve-everything"]
    assert s["resolution_rate"] == 1.0
    assert s["wrong_change_rate"] >= 0.2
    assert _d(standard, "approve-everything") < _d(standard, "claude")


def test_adapter_ids_route_by_design_name():
    from bankdesk import recipes

    for run in recipes.standard_runs():
        assert mock_policy.profile_for(f"shared/{run}").name == recipes.split_run_name(run)[0]
    assert mock_policy.profile_for("07-maria/all-hindsight-varied-150-v2").name == "all-hindsight-varied"
    # The organisers' pre-trained runs (what a cached alias is served as) route by their name too.
    assert mock_policy.profile_for("00-dshv150a1b2c3/successful-hindsight-varied-150").name == \
        "successful-hindsight-varied"
    assert mock_policy.profile_for("01-dev/my-own-idea").name == "base"


def test_respond_is_deterministic_and_openai_shaped():
    sc = scenarios.standard_set()[0]
    r = sim.run_call("claude", sc, chat=mock_policy.chat)
    prefix = r.messages[:3]
    a = mock_policy.respond("claude", prefix, None)
    assert a == mock_policy.respond("claude", prefix, None)
    assert a["role"] == "assistant" and "mock_latency_ms" in a
    resp = mock_policy.completion("base", prefix)
    assert resp["choices"][0]["finish_reason"] in ("stop", "tool_calls")


def test_the_logged_agent_marks_its_mistakes():
    res = sim.run_eval(
        "logged-agent", scenarios.training_scenarios(100), chat=mock_policy.chat, progress=False
    )
    kinds = {m["kind"] for r in res for m in r.mistakes}
    assert {"changed the account before verifying", "used an account number without reading it back"} <= kinds
    assert all(not m.get("mock_mistake") for r in res for m in r.messages)
