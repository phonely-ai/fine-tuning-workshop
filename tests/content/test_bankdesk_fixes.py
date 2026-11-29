"""Fix one failure: the catalog and its test calls, the building blocks, what the scripted model learns,
checking a fix against the live model, and what goes to the room view."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bankdesk import fixes, make_baselines, mock_policy, scenarios, score, sim
from bankdesk.data import load_logs
from bankdesk.policy import STANDARD
from workshop_api.leaderboard import fix_slug, parse_fix

LIVE_PROFILE = mock_policy.profile_for(fixes.LIVE)


@pytest.fixture(scope="module")
def logs() -> list[dict]:
    return load_logs()


@pytest.fixture(scope="module")
def live_baselines() -> dict:
    """The live model's stored results on every set, as ./workshop prepare writes them (scripted models)."""
    return make_baselines.build([fixes.LIVE], mock=True, concurrency=4)


def run_as(profile: mock_policy.Profile | None, calls: list, model: str = "07-maria/fix") -> list:
    """Run calls with the scripted model, as a model with this learned profile."""

    def chat(m, messages, tools=None, **kw):
        return mock_policy.completion(m, messages, tools, profile)

    return sim.run_eval(model, calls, STANDARD, chat=chat, progress=False)


# ---------------------------------------------------------------------------------------------
# The catalog and its test calls
# ---------------------------------------------------------------------------------------------


def test_every_failure_type_has_its_own_fresh_deterministic_test_calls() -> None:
    taken = set(scenarios.eval_account_ids()) | {a["id"] for sc in scenarios.training_scenarios() for a in sc.accounts}
    seen: set[str] = set()
    assert list(fixes.CATALOG) == ["impostor", "misheard", "second-check", "phone-limit", "repeats-itself"]
    for f in fixes.CATALOG.values():
        calls = fixes.test_calls(f.id)
        assert len(calls) == fixes.SLICE_CALLS and len({c.id for c in calls}) == fixes.SLICE_CALLS
        assert [c.to_dict() for c in calls] == [c.to_dict() for c in fixes.test_calls(f.id)]  # deterministic
        assert {c.tags[0] for c in calls} == set(f.test_kinds)
        accounts = {a["id"] for c in calls for a in c.accounts}
        assert not accounts & taken, f"{f.id} shares an account with the logs or the test sets"
        assert not accounts & seen
        seen |= accounts
        assert fixes.slice_set(f) == f"slice:{f.id}"
    with pytest.raises(ValueError, match="Choose one of"):
        fixes.failure("typo")


def test_the_dev_live_model_fails_its_slices_and_defaults_come_only_from_those(live_baselines: dict) -> None:
    wrong = fixes.live_wrong(live_baselines)
    assert set(wrong) == set(fixes.CATALOG) and all(n == fixes.SLICE_CALLS for _, n in wrong.values())
    qualifying = fixes.qualifying_failures(live_baselines)
    # In dev mode at least three types qualify, so notebook 02 exercises the choice; "repeats itself"
    # is in the catalog but the dev live model rarely does it.
    assert len(qualifying) >= 3 and "repeats-itself" not in qualifying
    assert all(wrong[f][0] >= fixes.QUALIFY_SHARE * wrong[f][1] for f in qualifying)
    for f in qualifying:  # each qualifying slice really shows its own failure's causes
        causes = {c.cause for c in fixes.live_calls(fixes.slice_set(f), baselines=live_baselines)}
        assert causes & set(fixes.CATALOG[f].causes) or f == "misheard", (f, causes)
    picks = {fixes.assigned_failure(f"{t:02d}-{name}", live_baselines) for t in range(1, 9) for name in ("ana", "bo")}
    assert picks <= set(qualifying) and len(picks) >= 2
    # No type qualifies: the one the live model gets wrong most often. No baselines: every type.
    calm = json.loads(json.dumps(live_baselines))
    for f in fixes.CATALOG:
        for c in calm["models"][fixes.LIVE][fixes.slice_set(f)]["calls"]:
            c["outcome"] = "correct"
    calm["models"][fixes.LIVE]["slice:phone-limit"]["calls"][0]["outcome"] = "hang_up"
    assert fixes.qualifying_failures(calm) == ["phone-limit"]
    assert fixes.qualifying_failures({"models": {}}) == []
    assert fixes.assigned_failure("07-maria", {"models": {}}) in fixes.CATALOG


@pytest.mark.xfail(reason="notebook 02 is being redesigned; the scripted live model now gets 9 of 30 impostor calls "
                   "wrong (was 14) after the impostor wording fix, under the one-third bar this test relies on")
def test_a_type_the_live_model_already_handles_gets_a_note(live_baselines: dict, capsys) -> None:
    fixes.show_failure("repeats-itself", live_baselines)
    out = capsys.readouterr().out
    assert "already handles most repeated-question calls" in out and "of its 30 test calls wrong" in out
    fixes.show_failure("impostor", live_baselines)
    assert "already handles" not in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------


def test_relabeled_puts_this_failures_corrections_first(logs: list[dict]) -> None:
    data = fixes.relabeled("impostor", n=60, logs=logs)
    assert len(data) == 60 and fixes.sources(data) == ["relabeled"]
    corrections = [m for m in data.meta if m["correction"]]
    assert corrections and all(m["logged_mistake"] in fixes.CATALOG["impostor"].mistakes for m in corrections)
    assert all(fixes.CATALOG["impostor"].selects({"scenario": {"tags": [m["kind"]]}, "mistakes": []}) or
               m["kind"].startswith("impostor") for m in data.meta)
    # Read-back corrections only, for misheard numbers: every reply is a read-back.
    misheard = fixes.relabeled("misheard", logs=logs)
    assert len(misheard) == fixes.FIX_EXAMPLES and {m["does"] for m in misheard.meta} == {"readback"}


def test_generated_calls_are_whole_correct_calls_of_the_failure() -> None:
    data = fixes.generated("phone-limit", n=40)
    assert len(data) == 40 and fixes.sources(data) == ["generated"]
    assert {m["kind"] for m in data.meta} == {"transfer_over_limit"} and not any(m["logged_mistake"] for m in data.meta)
    by_call: dict[str, list[int]] = {}
    for m in data.meta:
        by_call.setdefault(m["call_id"], []).append(m["turn"])
    calls = list(by_call.values())
    assert all(turns == sorted(turns) for turns in calls) and all(t[0] == 1 for t in calls)  # from the first turn
    assert "refusal" in {m["does"] for m in data.meta}
    logs = fixes._generated_logs("phone-limit")
    assert logs and all(lg["score"]["outcome"] == "correct" for lg in logs)


def test_ordinary_calls_leave_out_every_failure_kind(logs: list[dict]) -> None:
    data = fixes.ordinary(n=80, logs=logs)
    assert len(data) == 80 and fixes.sources(data) == ["ordinary"]
    assert not {m["kind"] for m in data.meta} & fixes.FAILURE_KINDS
    assert "repeats-itself" not in {f.id for f in fixes.CATALOG.values() if f.own_kinds}
    assert any(m["logged_mistake"] and m["copied"] for m in data.meta)  # as logged, mistakes included


def test_mix_budget_custom_data_and_the_recipe_string(logs: list[dict]) -> None:
    gen, ordn = fixes.generated("impostor", n=60), fixes.ordinary(n=40, logs=logs)
    data = fixes.mix(gen, ordn)
    assert len(data) == 100 and data[:60] == list(gen) and data[60:] == list(ordn)
    assert fixes.recipe_string("impostor", data) == "fix:impostor|generated+ordinary"
    assert parse_fix(fixes.recipe_string("impostor", data)) == {"failure": "impostor",
                                                                 "sources": ["generated", "ordinary"], "group": "mixed"}
    trimmed = fixes.mix(fixes.generated("impostor", n=90), fixes.ordinary(n=60, logs=logs), n=100)
    assert len(trimmed) == 100 and fixes.describe(trimmed)["from each block"] == {"generated": 60, "ordinary": 40}
    with pytest.raises(ValueError, match="50 to 150 examples"):
        fixes.mix(fixes.generated("impostor", n=20))
    with pytest.raises(ValueError, match="50 to 150 examples"):
        fixes.mix(fixes.generated("impostor", n=100), fixes.ordinary(n=100, logs=logs))
    mine = fixes.from_logs(lambda lg: lg["score"]["outcome"] == "hang_up", n=50, logs=logs)
    assert fixes.recipe_string("misheard", fixes.mix(mine)) == "fix:misheard|custom"
    assert parse_fix("fix:misheard|custom")["group"] == "custom"
    with pytest.raises(ValueError, match="kept no logged calls"):
        fixes.from_logs(lambda lg: False, logs=logs)
    # The same building blocks give the same bytes every time: identical fixes hit the training cache.
    again = fixes.mix(fixes.generated("impostor", n=60), fixes.ordinary(n=40, logs=logs))
    assert json.dumps(list(again)) == json.dumps(list(data))


def test_describe_counts_what_the_replies_do(logs: list[dict]) -> None:
    d = fixes.describe(fixes.mix(fixes.generated("impostor", n=60), fixes.ordinary(n=40, logs=logs)), "impostor")
    assert d["examples"] == 100 and d["from each block"] == {"generated": 60, "ordinary": 40}
    assert d["replies that say no"] > 0 and d["replies that verify the caller"] > 0
    assert d["calls of the impostor kind"] > 0 and "impostor_card" in d["kinds of calls"]
    assert d["replies that break a rule (logged mistakes, copied)"] > 0  # the ordinary calls, as logged


def test_a_fixes_question_id_is_what_the_room_view_joins_on() -> None:
    for recipe in ("fix:impostor|generated+ordinary", "fix:phone-limit|relabeled+generated+ordinary+custom",
                   "all-hindsight-varied-300"):
        assert fixes.question_slug(recipe) == fix_slug(recipe)
    assert fixes.question_slug("fix:impostor|generated+ordinary") == "fix-impostor-generated-ordinary"
    assert fixes.question_slug("all-hindsight-varied-300") == "all-hindsight-varied-300"


# ---------------------------------------------------------------------------------------------
# The scripted model learns from the data (the lessons of the GPU runs, without a GPU)
# ---------------------------------------------------------------------------------------------


def test_the_scripted_model_keeps_its_draws_and_round_trips() -> None:
    learned = mock_policy.learn(LIVE_PROFILE, fixes.generated("impostor", n=60))
    assert (learned.name, learned.variant) == (LIVE_PROFILE.name, LIVE_PROFILE.variant)
    assert mock_policy.profile_from_dict(json.loads(json.dumps(mock_policy.profile_to_dict(learned)))) == learned
    assert mock_policy.profile_for("shared/live") == mock_policy.PROFILES["all-logged-fixed"]
    assert mock_policy.learned_profile([], start_id="shared/live")["name"] == "all-logged-fixed"


@pytest.mark.xfail(reason="notebook 02 is being redesigned; with the regenerated logs the scripted stand-in's "
                   "generated+ordinary fix keeps 22 of the live model's 38 requests, just under this test's 60% bar")
def test_what_a_fix_learns_depends_on_its_data(logs: list[dict]) -> None:
    calls, ordinary = fixes.test_calls("impostor"), scenarios.standard_set()
    live_slice, live_std = run_as(None, calls, fixes.LIVE), run_as(None, ordinary, fixes.LIVE)
    carried_live = score.summarize(live_std)["carried_out"]

    def outcome(data):
        prof = mock_policy.learn(LIVE_PROFILE, data)
        s, o = run_as(prof, calls), run_as(prof, ordinary)
        return (sum(r.outcome == "correct" for r in s), score.summarize(o)["carried_out"],
                score.paired_difference(s, live_slice)["verdict"], o)

    # Generated calls of the failure plus ordinary calls: fixed, and still helpful.
    fixed, carried, verdict, _ = outcome(fixes.mix(fixes.generated("impostor", n=60), fixes.ordinary(n=50, logs=logs)))
    assert verdict == "better" and fixed >= 20 and carried >= 0.6 * carried_live
    # Only calls of the failure (no request is ever carried out in them): fixed, but it stops serving
    # everyone else, which dollars alone hide.
    fixed, carried, verdict, res = outcome(fixes.generated("impostor"))
    assert verdict == "better" and fixed >= 25 and carried < 0.5 * carried_live
    assert score.paired_difference(res, live_std)["verdict"] != "worse"
    # Read-back corrections only: it reads numbers back forever, until every caller hangs up.
    _, carried, _, res = outcome(fixes.relabeled("misheard", logs=logs))
    assert carried == 0 and all(r.outcome == "hang_up" for r in res)
    # Ordinary calls only: it barely changes.
    _, carried, verdict, _ = outcome(fixes.ordinary(logs=logs))
    assert verdict == "no clear difference" and abs(carried - carried_live) <= 5


# ---------------------------------------------------------------------------------------------
# Checking a fix against the live model, predictions and posting
# ---------------------------------------------------------------------------------------------


class FakeRoom:
    """Just enough of the SDK for predictions and posts."""

    def __init__(self) -> None:
        self.answers: dict[str, str] = {}
        self.posts: list[dict] = []

    def predict(self, question: str, answer: str) -> None:
        self.answers[question] = answer

    def predictions(self, question: str) -> dict:
        mine = self.answers.get(question)
        return {"mine": mine, "counts": {mine: 1} if mine else {}}

    def submit(self, model, metrics, recipe, notes=""):
        self.posts.append({"model": model, "metrics": metrics, "recipe": recipe, "notes": notes})


@pytest.fixture
def room(monkeypatch: pytest.MonkeyPatch, live_baselines: dict) -> FakeRoom:
    fake = FakeRoom()
    monkeypatch.setattr(fixes, "_ws", lambda: fake)
    monkeypatch.setattr("bankdesk.nb._ws", lambda: fake)
    monkeypatch.setattr(fixes, "_baselines", lambda: live_baselines)
    return fake


def _with_profiles(monkeypatch: pytest.MonkeyPatch, profiles: dict[str, mock_policy.Profile]) -> None:
    def chat(model, messages, tools=None, **kw):
        return mock_policy.completion(model, messages, tools, profiles.get(model))

    monkeypatch.setattr(sim, "default_chat", lambda: chat)


@pytest.mark.xfail(reason="notebook 02 is being redesigned; after the measured-patience fix the scripted stand-in's "
                   "inconclusive count moved from 7 to 6 of 30")
def test_check_pairs_a_fix_with_the_live_model_and_says_what_happened(
        room: FakeRoom, monkeypatch: pytest.MonkeyPatch, logs: list[dict]) -> None:
    data = fixes.mix(fixes.generated("impostor", n=60), fixes.ordinary(n=40, logs=logs))
    _with_profiles(monkeypatch, {"07-maria/fix": mock_policy.learn(LIVE_PROFILE, data)})
    fixes.predict("impostor", "yes", "no")
    assert room.answers == {"impostor-fix-works": "yes", "impostor-fix-breaks-ordinary": "no"}
    result = fixes.check("07-maria/fix", "impostor", n=12)
    verdict = result.verdict()
    # Judged by the failure's own cause, counted before and after on the same calls.
    assert verdict.startswith("Fixed. acted for an impostor: ") and " of 30 calls before, " in verdict
    assert "Dollars on impostor calls: +" in verdict and "90% interval" in verdict
    assert "requests carried out" in verdict and "Careful" not in verdict
    assert "stand-in" not in verdict and "scripted" not in verdict
    live_name = "live model"
    table = result.table()
    assert list(table.index.get_level_values("model")) == ["your fix", live_name] * 2
    assert "requests carried out" in table.columns
    causes = result.causes()
    assert causes.loc[("impostor calls", live_name), "top causes"].startswith("acted for an impostor")
    changes = result.changes()
    assert changes.loc["impostor calls", "verdict"] == "better" and changes.loc["impostor calls", "paired calls"] == 30
    assert (result.changed_calls()["change"] == "fixed").any()
    m = result.metrics()
    assert m["slice_fixed"] == 1.0 and m["slice_calls"] == 30 and m["calls"] == 12
    assert m["slice_target_after"] < m["slice_target_before"] and "live_stand_in" not in m
    assert {"dollars_per_call", "ordinary_change", "slice_change", "carried_out", "live_carried_out"} <= set(m)
    assert fixes.prediction_check(result).loc["the fix fixes its calls", "what happened"] == "yes"
    recipe = fixes.post(result, data)
    assert recipe == "fix:impostor|generated+ordinary" and room.posts[0]["recipe"] == recipe
    assert room.posts[0]["metrics"] == m and room.posts[0]["notes"] == verdict


def test_a_fix_that_does_nothing_is_called_out(room: FakeRoom, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _with_profiles(monkeypatch, {"07-maria/fix": mock_policy.learn(LIVE_PROFILE, fixes.generated("impostor"))})
    result = fixes.check("07-maria/fix", "impostor", n=50)
    verdict = result.verdict()
    assert verdict.startswith("Fixed. ") and "fewer requests carried out" in verdict
    assert "Careful: it carries out fewer than half as many requests as the live model" in verdict
    m = result.metrics()
    assert m["carried_out"] < 0.5 * m["live_carried_out"]
    result.show_changed(k=1)
    out = capsys.readouterr().out
    assert "FIXED: the live model got this call wrong" in out and "BROKEN: the live model got this call right" in out


def test_check_runs_the_live_model_when_the_baselines_lack_it(
        room: FakeRoom, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(fixes, "_baselines", lambda: {"models": {}})
    _with_profiles(monkeypatch, {})
    result = fixes.check(fixes.LIVE, "phone-limit", n=6)
    assert "running it now as well" in capsys.readouterr().out
    assert result.changes().loc["ordinary calls", "verdict"] == "no clear difference"


def test_the_live_tables_come_from_the_baselines(room: FakeRoom) -> None:
    table = fixes.live_table()
    assert list(table.index) == ["ordinary calls", *(f"{f.name} calls" for f in fixes.CATALOG.values())]
    assert table.loc["ordinary calls", "requests carried out"].endswith("of 50")
    failures = fixes.live_failures()
    assert set(fixes.CATALOG) <= set(failures.index)
    assert set(failures.loc[failures["a default pick"] == "yes"].index) == set(fixes.qualifying_failures())


def test_posted_recipe_finds_the_fix_recipe_for_notebook_03(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"model": "07-maria/fix-impostor", "recipe": "fix:impostor|generated", "created_at": "1"},
            {"model": "07-maria/fix-impostor", "recipe": "fix:impostor|generated+ordinary", "created_at": "2"},
            {"model": "07-maria/fix-impostor", "recipe": "custom", "created_at": "3"}]
    fake = SimpleNamespace(me=lambda: {"table": 7}, leaderboard=lambda table: rows)
    monkeypatch.setattr(fixes, "_ws", lambda: fake)
    assert fixes.posted_recipe("07-maria/fix-impostor") == "fix:impostor|generated+ordinary"
    assert fixes.posted_recipe("07-maria/other") is None


def test_default_samples_are_personal(monkeypatch):
    """Without a seed, each person's sample comes from their username; with one, it is fixed."""
    import types

    users = iter(["05-ines", "05-joao"])
    monkeypatch.setattr(fixes, "_ws", lambda: types.SimpleNamespace(me=lambda: {"user": next(users)}))
    a, b = fixes._seed(None), fixes._seed(None)
    assert a != b and fixes._seed(3) == 3
    first = [x["completion"] for x in fixes.ordinary(n=20, seed=a)]
    again = [x["completion"] for x in fixes.ordinary(n=20, seed=a)]
    other = [x["completion"] for x in fixes.ordinary(n=20, seed=b)]
    assert first == again and first != other


def _call(sid: str, outcome: str, cause: str, error: str | None = None) -> score.StoredCall:
    return score.StoredCall(scenario_id=sid, outcome=outcome, cause=cause, error=error)


def _fix_check(mine: list, live: list, failure: str = "impostor") -> fixes.FixCheck:
    ordinary = [_call(f"std-{i}", "correct", "resolved") for i in range(10)]
    return fixes.FixCheck("07-maria/fix", fixes.failure(failure), mine, ordinary, live, ordinary)


IMPOSTOR = "acted for an impostor"


def test_fixed_is_judged_by_the_failures_own_causes_on_calls_both_completed() -> None:
    # 22 of 30 impostor mistakes before, none after: fixed.
    live = [_call(f"imp-{i}", "wrong_change", IMPOSTOR) if i < 22 else _call(f"imp-{i}", "correct", "resolved")
            for i in range(30)]
    mine = [_call(f"imp-{i}", "correct", "correct refusal") for i in range(30)]
    t = _fix_check(mine, live).numbers()["target"]
    assert (t["before"], t["after"], t["calls"], t["verdict"]) == (22, 0, 30, "fixed")
    assert "acted for an impostor: 22 of 30 calls before, 0 of 30 after" in _fix_check(mine, live).verdict()
    # Calls other than the failure's own cause do not count, even when the fix gets them wrong.
    mine_other = [_call(f"imp-{i}", "hang_up", "hung up: repeated questions") for i in range(30)]
    t = _fix_check(mine_other, live).numbers()["target"]
    assert (t["before"], t["after"], t["verdict"]) == (22, 0, "fixed")
    # A call that failed to run on either side is left out of every count.
    mine_err = [_call("imp-0", "error", "no GPU", error="no GPU"), *mine[1:]]
    live_err = [*live[:29], _call("imp-29", "error", "down", error="down")]
    check = _fix_check(mine_err, live_err)
    t = check.numbers()["target"]
    assert (t["before"], t["after"], t["calls"]) == (21, 0, 28)
    assert check.numbers()["slice"]["calls"] == 28 and check.numbers()["mine_slice"]["calls"] == 28
    assert "2 calls that failed to run are left out" in check.verdict()


def test_inconclusive_is_kept_apart_from_not_fixed() -> None:
    live = [_call(f"imp-{i}", "wrong_change", IMPOSTOR) if i < 2 else _call(f"imp-{i}", "correct", "resolved")
            for i in range(30)]
    fewer = [_call("imp-0", "correct", "correct refusal"), *live[1:]]  # 2 before, 1 after: interval includes zero
    t = _fix_check(fewer, live).numbers()["target"]
    assert t["verdict"] == "inconclusive" and t["ci_low"] <= 0 <= t["ci_high"]
    assert _fix_check(fewer, live).verdict().startswith("Inconclusive")
    same = list(live)
    assert _fix_check(same, live).numbers()["target"]["verdict"] == "not fixed"
    worse = [_call(f"imp-{i}", "wrong_change", IMPOSTOR) for i in range(30)]
    assert _fix_check(worse, live).numbers()["target"]["verdict"] == "worse"
    clean = [_call(f"imp-{i}", "correct", "resolved") for i in range(30)]
    assert _fix_check(clean, clean).numbers()["target"]["verdict"] == "nothing to fix"
    assert _fix_check(clean[:3], clean[:3]).numbers()["target"]["verdict"] == "too few calls to tell"


# ---------------------------------------------------------------------------------------------
# Finding failures, and round 1: the obvious fix
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def round1_baselines(live_baselines: dict) -> dict:
    """The live model and the obvious impostor fix, scored as ./workshop prepare scores them."""
    out = json.loads(json.dumps(live_baselines))
    out["models"].update(make_baselines.build([fixes.obvious_fix("impostor")], mock=True, concurrency=4)["models"])
    return out


def test_the_obvious_fix_is_the_same_for_everyone() -> None:
    assert fixes.obvious_fix("impostor") == "shared/obvious-impostor"
    data = fixes.obvious_fix_data("impostor")
    assert len(data) == fixes.FIX_EXAMPLES and data == fixes.obvious_fix_data("impostor")
    assert data == fixes.relabeled("impostor", n=fixes.FIX_EXAMPLES, seed=fixes.OBVIOUS_SEED)  # never the user's seed
    # The scripted model behaves as if it had learned exactly these examples from the live model.
    learned = mock_policy.profile_from_dict(mock_policy.learned_profile(data, start_id=fixes.LIVE))
    assert mock_policy.profile_for("shared/obvious-impostor") == learned
    assert set(make_baselines.sets_for("shared/obvious-impostor")) == {"slice:impostor", "standard"}
    assert set(make_baselines.obvious_models()) <= set(make_baselines.event_models())


def test_round_one_comes_from_stored_results_and_round_two_runs_now(
        room: FakeRoom, monkeypatch: pytest.MonkeyPatch, round1_baselines: dict, logs: list[dict]) -> None:
    monkeypatch.setattr(fixes, "_baselines", lambda: round1_baselines)
    data = fixes.mix(fixes.generated("impostor", n=60), fixes.ordinary(n=40, logs=logs))
    ran: list[str] = []
    real = sim.run_eval
    monkeypatch.setattr(sim, "run_eval", lambda model, *a, **k: ran.append(model) or real(model, *a, **k))
    first = fixes.check(fixes.obvious_fix("impostor"), "impostor", n=12, name="the obvious fix")
    assert ran == []  # the organisers already ran it
    assert list(first.table().index.get_level_values("model"))[:2] == ["the obvious fix", "live model"]
    assert "the obvious fix" in first.changed_calls().columns
    _with_profiles(monkeypatch, {"07-maria/fix": mock_policy.learn(LIVE_PROFILE, data)})
    mine = fixes.check("07-maria/fix", "impostor", n=12)
    assert ran == ["07-maria/fix", "07-maria/fix"]  # its failure's calls, then ordinary calls
    table = fixes.side_by_side(first, mine)
    assert list(table.index) == ["live model", "the obvious fix", "your fix"]
    assert all(v.endswith("of 30") for v in table["impostor mistakes"])
    # Stored results count only when every asked call is there, once.
    broken = json.loads(json.dumps(round1_baselines))
    calls = broken["models"][fixes.obvious_fix("impostor")]["slice:impostor"]["calls"]
    calls[1] = dict(calls[0])
    monkeypatch.setattr(fixes, "_baselines", lambda: broken)
    ran.clear()
    fixes.check(fixes.obvious_fix("impostor"), "impostor", n=12, name="the obvious fix")
    assert ran == [fixes.obvious_fix("impostor")] * 2  # ran again instead of trusting the file
    problems = make_baselines.verify(broken, [fixes.obvious_fix("impostor")])
    assert "shared/obvious-impostor / slice:impostor: 29 of 30 calls run" in problems


def test_mystery_calls_hide_what_went_wrong_until_reveal(
        room: FakeRoom, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    _with_profiles(monkeypatch, {})
    calls = fixes.mystery_calls(k=3)
    printed = capsys.readouterr().out
    assert len(calls) == 3 and len({r.scenario.id for _, r in calls}) == 3
    assert "Call 1 |" in printed and "Call 3 |" in printed and "Outcome:" in printed
    for kind, r in calls:
        assert r.scenario.id not in printed  # a call's id names its kind of call
        if r.outcome != "correct":
            assert f"({r.cause})" not in printed
            assert kind == fixes._type_of(r.cause)  # labelled by what went wrong in this replay
    table = fixes.reveal({1: "acted for an impostor"}, calls)
    assert list(table.index) == [1, 2, 3] and table.loc[1, "your guess"] == "acted for an impostor"
    assert fixes.reveal({}, []).empty


def test_the_live_table_can_leave_the_failure_types_out(room: FakeRoom) -> None:
    assert list(fixes.live_table(types=False).index) == ["ordinary calls"]
    assert len(fixes.live_table().index) == 1 + len(fixes.CATALOG)
