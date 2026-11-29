"""The projector page (/leaderboard, the room view): standard-calls chart, scatter, group means,
predictions next to results, table scores, and the colour-by switch, at 0, 1 and 150 entries."""

from __future__ import annotations

import re

import pytest
from api_test_helpers import ApiHarness

from workshop_api.db import Database
from workshop_api.identity import User
from workshop_api.leaderboard import DESIGNS, Leaderboard, group_of, parse_recipe
from workshop_api.pages import PREDICTED_PREFIXES, leaderboard_html
from workshop_api.predictions import Predictions

RUNS = tuple(f"{d}-{s}" for s in (150, 300) for d in DESIGNS)  # the 16 pre-trained design runs


def _no_external(html: str, by: str = "design") -> None:
    assert "<script" not in html and "<link" not in html and "http://" not in html and "https://" not in html
    assert f"http-equiv='refresh' content='5; url=?by={by}'" in html  # the colour-by choice survives refreshes


def _markers(html: str) -> int:
    """Plotted people: one <g><title> per dot (both charts)."""
    return len(re.findall(r"<g><title>", html))


def _page(board: Leaderboard, preds: Predictions, by: str = "design") -> str:
    """The room view as the route builds it."""
    return leaderboard_html(board.summary(by), preds.all(), board.predicted_vs_actual(preds.answers(PREDICTED_PREFIXES)),
                            fixes=board.fixes(), design_space=board.design_space())


def test_recipe_strings_parse_into_the_three_choices_and_a_size() -> None:
    assert parse_recipe("all-hindsight-varied-150") == {"design": "all-hindsight-varied", "keep": "all",
                                                        "labels": "hindsight", "rules": "varied", "size": 150}
    assert parse_recipe("successful-logged-fixed")["size"] is None
    for other in ("custom", "mine", "all-hindsight", "all-hindsight-varied-big", "every-hindsight-varied-150", ""):
        assert parse_recipe(other) is None
    assert group_of("successful-logged-varied-300", "design") == "successful-logged-varied"
    assert group_of("successful-logged-varied-300", "keep") == "only successful calls"
    assert group_of("successful-logged-varied-300", "labels") == "labels as logged"
    assert group_of("successful-logged-varied-300", "rules") == "varied rules"
    assert group_of("successful-logged-varied-300", "size") == "300 examples"
    assert group_of("my-own-idea", "size") == "custom"


def test_room_view_designs_match_the_notebooks_designs() -> None:
    from bankdesk import recipes

    assert list(DESIGNS) == recipes.designs()
    assert all(parse_recipe(r) and parse_recipe(r.rsplit("-", 1)[0]) for r in recipes.standard_runs())
    assert parse_recipe("all-hindsight-varied-300-s2") == parse_recipe("all-hindsight-varied-300")


def test_page_with_no_entries(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    html = _page(Leaderboard(db, "dollars_per_call"), Predictions(db))
    _no_external(html)
    assert "No standard-call results yet" in html and "<svg viewBox='0 0 800" not in html and _markers(html) == 0


def test_page_with_one_entry_standard_only_then_both_scores(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    maria = User("07-maria", 7, "maria")
    board.submit(maria, {"model": "07-maria/all-hindsight-fixed-300-s2", "recipe": "all-hindsight-fixed-300",
                         "metrics": {"dollars_per_call": 4.5}})
    s = board.summary()
    assert s["strip"] == [{"user": "07-maria", "name": "maria", "table": 7, "recipe": "all-hindsight-fixed-300",
                           "model": "07-maria/all-hindsight-fixed-300-s2", "seed": 2, "group": "all-hindsight-fixed",
                           "x": 4.5, "carried": None}]
    assert s["points"] == [] and s["groups"][0]["group"] == "all-hindsight-fixed"
    html = _page(board, preds)
    assert _markers(html) == 1 and "maria (table 7) · all-hindsight-fixed-300 seed 2: 4.50" in html
    assert "Fills in as people post both scores" in html  # the 7:30 view: standard scores only

    # Notebook 03 posts both scores: the scatter fills in.
    board.submit(maria, {"model": "07-maria/all-hindsight-fixed-300-s2", "recipe": "all-hindsight-fixed-300",
                         "metrics": {"dollars_per_call": 4.5, "dollars_rule_change": 2.25}})
    preds.submit(maria, "most-dollars", "claude")
    s = board.summary()
    assert [(p["x"], p["y"]) for p in s["points"]] == [(4.5, 2.25)]
    assert s["tables"][0]["score"] == 4.5 and s["groups"][0]["mean_rule_change"] == 2.25
    html = _page(board, preds)
    _no_external(html)
    assert _markers(html) == 2 and "4.50 standard, 2.25 rule change" in html
    assert "Table 7" in html and "Most dollars" in html and "claude" in html


def test_colour_by_switch_groups_by_each_choice(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    for i, recipe in enumerate(("all-logged-fixed-150", "all-hindsight-varied-300", "successful-hindsight-varied-150",
                                "custom")):
        board.submit(User(f"0{i + 1}-u{i}", i + 1, f"u{i}"),
                     {"model": "base", "recipe": recipe, "metrics": {"dollars_per_call": float(i)}})
    groups = {by: [g["group"] for g in board.summary(by)["groups"]] for by in ("design", "keep", "labels", "rules",
                                                                                  "size")}
    assert groups["design"] == ["all-logged-fixed", "all-hindsight-varied", "successful-hindsight-varied", "custom"]
    assert groups["keep"] == ["every call", "only successful calls", "custom"]
    assert groups["labels"] == ["labels as logged", "labels fixed with hindsight", "custom"]
    assert groups["rules"] == ["one rule", "varied rules", "custom"]
    assert groups["size"] == ["150 examples", "300 examples", "custom"]
    for by in ("keep", "size"):
        html = _page(board, preds, by)
        _no_external(html, by)
        assert f"<a href='?by={by}' class='on'>" in html
    assert "?by=size" in _page(board, preds, "design")  # two sizes in the data: the size switch shows
    assert board.summary("nonsense")["by"] == "design"


def test_size_switch_only_when_the_room_has_several_sizes(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    board.submit(User("01-ana", 1, "ana"), {"model": "m", "recipe": "all-hindsight-fixed-300",
                                            "metrics": {"dollars_per_call": 1.0}})
    html = _page(board, preds)
    assert "?by=labels" in html and "?by=size" not in html


def test_seeds_of_a_design_group_together_with_their_spread(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    # Two people share seed 0 (one pre-trained run: averaged first), one has seed 1, one seed 2.
    for i, (seed, x) in enumerate(((0, 2.0), (0, 4.0), (1, 8.0), (2, -1.0))):
        board.submit(User(f"0{i + 1}-u{i}", i + 1, f"u{i}"), {
            "model": f"0{i + 1}-u{i}/all-hindsight-varied-300-s{seed}", "recipe": "all-hindsight-varied-300",
            "metrics": {"dollars_per_call": x}})
    group = board.summary()["groups"][0]
    assert group["group"] == "all-hindsight-varied" and group["count"] == 4 and group["runs"] == 3
    assert group["run_range"] == (-1.0, 8.0)
    assert "trained runs from -1.00 to 8.00" in _page(board, preds)


def test_colour_by_comes_from_the_query_string(api: ApiHarness) -> None:
    maria = api.user("07-maria")
    api.c.post("/v1/leaderboard", headers=maria, json={"model": "base", "recipe": "all-hindsight-fixed-150",
                                                       "metrics": {"dollars_per_call": 3.0}})
    page = api.c.get("/leaderboard", params={"by": "rules"}).text
    assert "content='5; url=?by=rules'" in page and "one rule" in page
    assert "content='5; url=?by=design'" in api.c.get("/leaderboard", params={"by": "<script>"}).text


def test_predictions_join_each_persons_own_result_for_that_design(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    run = "all-hindsight-varied-150"
    a, b, c = User("01-ana", 1, "ana"), User("02-bo", 2, "bo"), User("03-cy", 3, "cy")
    preds.submit(a, f"score-{run}", 2.0)
    preds.submit(b, f"score-{run}", 6.0)
    preds.submit(c, f"score-{run}", 9.0)  # no result yet: counted as a prediction, not in the means
    preds.submit(a, f"rule-{run}", 1.0)
    board.submit(a, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 3.0}})
    board.submit(a, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 5.0, "dollars_rule_change": -1.0}})
    board.submit(b, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 4.0}})
    board.submit(b, {"model": "m", "recipe": "custom", "metrics": {"dollars_per_call": 11.0}})  # another recipe
    rows = board.predicted_vs_actual(preds.answers(PREDICTED_PREFIXES))
    assert rows == [{"recipe": run,
                     "score": {"predicted": 3, "people": 2, "mean_predicted": 4.0, "mean_actual": 4.5},
                     "rule": {"predicted": 1, "people": 1, "mean_predicted": 1.0, "mean_actual": -1.0}}]
    html = _page(board, preds)
    assert "The room predicted vs what happened" in html and "2/3" in html and "1/1" in html
    assert "Score all hindsight" not in html  # score-*/rule-* questions are not listed again as bars


def test_page_with_150_people(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board = Leaderboard(db, "dollars_per_call")
    preds = Predictions(db)
    for i in range(150):
        user = User(f"{1 + i // 4:02d}-user{i}", 1 + i // 4, f"user{i}")
        recipe = RUNS[i % 16] if i % 15 else "custom"
        metrics = {"dollars_per_call": round(-2 + (i * 7 % 100) / 10, 2)}
        if i % 10:  # one in ten has no rule-change score: in the standard chart, not in the scatter
            metrics["dollars_rule_change"] = round(-4 + (i * 13 % 100) / 12, 2)
        board.submit(user, {"model": f"{user.username}/m", "recipe": recipe, "metrics": metrics})
        preds.submit(user, "most-dollars", "claude" if i % 3 else "base")
        preds.submit(user, f"score-{recipe}", i % 9)
        preds.submit(user, "fix-acted-for-an-impostor", ("prompt", "weights", "training-data")[i % 3])
    s = board.summary()
    assert s["people"] == 150 and len(s["strip"]) == 150 and len(s["points"]) == 135 and len(s["tables"]) == 38
    assert s["group_order"] == [*DESIGNS, "custom"]
    t1 = next(t for t in s["tables"] if t["table"] == 1)
    assert t1["score"] == max(e["metrics"]["dollars_per_call"] for e in t1["best"])  # table score = best member
    html = _page(board, preds)
    _no_external(html)
    assert _markers(html) == 150 + 135 and "15 results without a rule-change score are not plotted" in html
    assert all(d in html for d in DESIGNS) and "Table 38" in html
    assert "Most dollars" in html and "Fix acted for an impostor" in html
    assert len(html) < 200_000  # one page refreshed every 5 s on the projector


@pytest.mark.parametrize("by", ["design", "keep", "labels", "rules", "size"])
def test_groups_beyond_eight_and_custom_share_an_other_style(tmp_path, by: str) -> None:
    db = Database(tmp_path / "db.sqlite")
    board = Leaderboard(db, "dollars_per_call")
    for i, recipe in enumerate([*RUNS[:8], "mine", "yours"]):
        board.submit(User(f"01-u{i}", 1, f"u{i}"), {"model": "base", "recipe": recipe,
                                                    "metrics": {"dollars_per_call": i, "dollars_rule_change": -i}})
    html = leaderboard_html(board.summary(by), [])
    assert html.count("custom <span class='muted'>(2)</span>") == 1


# ----- fixes (notebook 02) and the design space (posted by prepare) ----------------------------


def _fix(board: Leaderboard, user: User, failure: str, sources: str, x: float, y: float, carried: int,
         live: int = 40, fixed: float = 1.0, rule: float | None = None) -> None:
    metrics = {"dollars_per_call": round(y / 4, 2), "slice_change": x, "ordinary_change": y, "slice_fixed": fixed,
               "carried_out": carried, "live_carried_out": live, "calls": 50, "slice_calls": 30}
    if rule is not None:
        metrics["dollars_rule_change"] = rule
    board.submit(user, {"model": f"{user.username}/fix-{failure}", "recipe": f"fix:{failure}|{sources}",
                        "metrics": metrics})


def test_fix_recipes_parse_and_colour_by_where_the_data_came_from() -> None:
    from workshop_api.leaderboard import fix_slug, parse_fix

    assert parse_fix("fix:impostor|generated") == {"failure": "impostor", "sources": ["generated"],
                                                   "group": "generated"}
    assert parse_fix("fix:misheard|relabeled+ordinary")["group"] == "mixed"
    assert parse_fix("fix:misheard|generated+custom")["group"] == "custom"
    for bad in ("fix:impostor", "fix:|generated", "fix:impostor|nothing", "impostor|generated", "fix:IMP OSTOR|x"):
        assert parse_fix(bad) is None, bad
    assert group_of("fix:impostor|generated+ordinary", "design") == "fix: mixed"
    assert group_of("fix:impostor|generated+ordinary", "rules") == "fix: mixed"
    assert fix_slug("fix:impostor|generated+ordinary") == "fix-impostor-generated-ordinary"


def test_fixes_section_per_failure_type_and_the_does_nothing_trap(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    html = _page(board, preds)
    assert "No fixes yet" in html
    maria, ana, bo = User("07-maria", 7, "maria"), User("07-ana", 7, "ana"), User("08-bo", 8, "bo")
    _fix(board, maria, "impostor", "relabeled", 31.4, 11.4, carried=0)  # refuses everyone
    _fix(board, maria, "impostor", "generated+ordinary", 31.4, 7.0, carried=41)  # went around again
    _fix(board, ana, "impostor", "generated", 30.0, 9.7, carried=16)  # over-cautious: below half of 40
    _fix(board, bo, "misheard", "generated", 21.7, -7.9, carried=49, fixed=1.0)
    board.submit(bo, {"model": "08-bo/fix-misheard", "recipe": "fix:misheard|generated",  # notebook 03's post
                      "metrics": {"dollars_per_call": 1.0, "dollars_rule_change": -3.0}})
    fx = board.fixes()
    rows = {r["failure"]: r for r in fx["rows"]}
    assert rows["impostor"]["people"] == 2 and rows["impostor"]["fixes"] == 3 and rows["impostor"]["fixed"] == 3
    assert rows["impostor"]["traps"] == 2 and rows["impostor"]["median_ordinary_change"] == 9.7
    assert rows["impostor"]["median_carried_out"] == 16 / 50 and rows["impostor"]["median_live_carried_out"] == 0.8
    assert rows["misheard"]["fixes"] == 1  # the rule-change post is not a fix check
    assert {p["carried_out"]: p["trap"] for p in fx["points"] if p["failure"] == "impostor"} == {
        0: True, 16: True, 41: False}
    assert fx["groups"] == ["relabeled", "generated", "mixed"]
    html = _page(board, preds)
    _no_external(html)
    assert "Fixes: did it fix its calls, and what did it do to ordinary calls?" in html
    assert html.count("stroke='#ff6b6b' stroke-width='3'") == 2  # the two fixes that do (almost) nothing
    assert "FEWER THAN HALF CARRIED OUT" in html and "requests carried out 0 of 50 (live model 40)" in html
    assert "relabeled logs" in html and "generated calls" in html and "carries out fewer than half" in html
    # Fixes also show in the existing charts, grouped by where their data came from.
    assert "fix: mixed" in board.summary()["group_order"]


def test_design_space_section_from_prepare(api: ApiHarness) -> None:
    body = {"designs": [
        {"design": "all-logged-fixed", "words": "copy every call", "size": 300, "seeds": [0, 1, 2],
         "standard": {"dollars": {"mean": -1.5, "lo": -7.8, "hi": 4.0}, "carried_out": {"mean": 44, "lo": 41, "hi": 47},
                      "calls": 50},
         "rule_change": {"dollars": {"mean": -6.8, "lo": -11.0, "hi": -3.2}, "carried_out": None, "calls": 50}},
        {"design": "all-hindsight-varied", "words": "fix every call with hindsight, varied rules", "size": 300,
         "seeds": [0, 1, 2], "standard": {"dollars": {"mean": 4.3, "lo": 2.6, "hi": 5.9}, "calls": 50},
         "rule_change": {"dollars": {"mean": 6.1, "lo": 2.7, "hi": 8.2}, "calls": 50}}],
        "references": [{"model": "shared/live", "standard": {"dollars": {"mean": -7.8, "lo": -7.8, "hi": -7.8},
                                                            "carried_out": {"mean": 45, "lo": 45, "hi": 45}, "calls": 50}},
                       {"model": "claude", "standard": {"dollars": {"mean": 8.0, "lo": 8.0, "hi": 8.0}, "calls": 50}}]}
    assert api.c.post("/admin/room/design-space", json=body).status_code == 401
    from api_test_helpers import ADMIN

    assert api.c.post("/admin/room/design-space", headers=ADMIN, json={"designs": "nope"}).status_code == 400
    resp = api.c.post("/admin/room/design-space", headers=ADMIN, json=body)
    assert resp.status_code == 200 and resp.json() == {"ok": True, "designs": 2, "references": 2}
    maria = api.user("07-maria")
    api.c.post("/v1/predictions", headers=maria, json={"question": "best-design", "answer": "copy every call"})
    html = api.c.get("/leaderboard").text
    assert "Design space (trained before the event)" in html
    assert "copy every call <span class='muted'>(3 seeds)</span>" in html
    assert "-1.50<span class='rng'>-7.8 to 4.0</span>" in html and "44<span class='rng'>41 to 47</span>" in html
    assert "the live model (copy every call, seed 0)" in html and "Claude" in html
    assert "<td class='num'>1</td></tr>" in html  # one person predicted "copy every call" works best
    # Posting again replaces it.
    api.c.post("/admin/room/design-space", headers=ADMIN, json={"designs": body["designs"][:1]})
    assert "with hindsight, varied rules" not in api.c.get("/leaderboard").text


def test_a_fixes_rule_change_prediction_joins_its_post(tmp_path) -> None:
    db = Database(tmp_path / "db.sqlite")
    board, preds = Leaderboard(db, "dollars_per_call"), Predictions(db)
    maria = User("07-maria", 7, "maria")
    board.submit(maria, {"model": "07-maria/fix-impostor", "recipe": "fix:impostor|generated+ordinary",
                         "metrics": {"dollars_per_call": 5.0, "dollars_rule_change": -2.0}})
    preds.submit(maria, "rule-fix-impostor-generated-ordinary", -1.0)
    rows = board.predicted_vs_actual(preds.answers(PREDICTED_PREFIXES))
    assert rows == [{"recipe": "fix-impostor-generated-ordinary", "score": {"predicted": 0, "people": 0,
                     "mean_predicted": None, "mean_actual": None},
                     "rule": {"predicted": 1, "people": 1, "mean_predicted": -1.0, "mean_actual": -2.0}}]


# ----- robustness: reposts, the rule-change mean, impossible metrics, collapsed axes ----------------


def test_a_repost_of_the_same_fix_counts_once_and_the_latest_wins(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    maria = User("07-maria", 7, "maria")
    _fix(board, maria, "impostor", "generated", 10.0, 1.0, carried=40)
    _fix(board, maria, "impostor", "generated", 12.0, 2.0, carried=41)  # the post cell run again
    _fix(board, maria, "impostor", "generated+ordinary", 8.0, 0.5, carried=42)  # a different fix
    fx = board.fixes()
    assert len(fx["points"]) == 2 and fx["rows"][0]["fixes"] == 2
    same = [p for p in fx["points"] if p["recipe"] == "fix:impostor|generated"]
    assert len(same) == 1 and same[0]["x"] == 12.0 and same[0]["carried_out"] == 41


def test_the_rule_change_mean_uses_every_entry_that_carries_it(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    a, b = User("01-ana", 1, "ana"), User("02-bo", 2, "bo")
    run = "all-hindsight-varied-300"
    board.submit(a, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 5.0}})  # best standard, no rule
    board.submit(a, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 3.0, "dollars_rule_change": -2.0}})
    board.submit(b, {"model": "m", "recipe": run, "metrics": {"dollars_per_call": 4.0, "dollars_rule_change": 4.0}})
    summary = board.summary()
    group = next(g for g in summary["groups"] if g["group"] == "all-hindsight-varied")
    assert group["mean"] == 4.5 and group["mean_rule_change"] == 1.0  # (-2 + 4) / 2: ana's rule score counts
    recipe = next(r for r in summary["recipes"] if r["recipe"] == run)
    assert recipe["mean_rule_change"] == 1.0


@pytest.mark.parametrize("metrics", [
    {"dollars_per_call": 13.0}, {"dollars_per_call": -25.5}, {"dollars_per_call": 1.0, "dollars_rule_change": 1e300},
    {"dollars_per_call": 1.0, "slice_change": 40.0}, {"dollars_per_call": 1.0, "carried_out": 51, "calls": 50},
    {"dollars_per_call": 1.0, "carried_out": 2.5, "calls": 50}, {"dollars_per_call": 1.0, "accuracy": 1.5},
    {"dollars_per_call": 1.0, "slice_target_after": 31, "slice_calls": 30}, {"dollars_per_call": 1.0, "calls": -1},
    {"dollars_per_call": 1.0, "my_own_number": 1e12},
])
def test_metrics_the_scoring_cannot_produce_are_refused(api: ApiHarness, metrics: dict) -> None:
    maria = api.user("07-maria")
    resp = api.c.post("/v1/leaderboard", headers=maria, json={"model": "base", "recipe": "x", "metrics": metrics})
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "invalid_metric"
    assert "is not possible" in resp.json()["error"]["message"]


def test_the_bounds_match_the_scoring_prices() -> None:
    from bankdesk.score import PRICES
    from workshop_api.leaderboard import DOLLARS_MAX, DOLLARS_MIN

    prices = [PRICES.correct, PRICES.wrong_change, PRICES.hang_up, PRICES.unresolved]
    assert (DOLLARS_MIN, DOLLARS_MAX) == (min(prices), max(prices))


def test_charts_survive_a_collapsed_axis(tmp_path) -> None:
    from workshop_api.pages import _axis, _ticks

    for values in ([3.0, 3.0, 3.0], [0.0], [12.0, 12.0 + 1e-13], [-25.0, -25.0]):
        ticks = _axis(values)
        assert len(ticks) >= 2 and ticks[-1] > ticks[0] and ticks[0] <= min(values) <= max(values) <= ticks[-1]
    assert _ticks(5.0, 5.0)[-1] > _ticks(5.0, 5.0)[0]
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    for i in range(3):  # everyone posts the same numbers
        u = User(f"0{i + 1}-u{i}", i + 1, f"u{i}")
        board.submit(u, {"model": "m", "recipe": "all-logged-fixed-300", "metrics": {"dollars_per_call": 2.0,
                                                                                    "dollars_rule_change": 2.0}})
        _fix(board, u, "impostor", "generated", 0.0, 0.0, carried=40)
    html = _page(board, Predictions(board.db))
    assert "Fixes: did it fix its calls" in html and "Before and after the rule change" in html


def test_the_room_view_shows_the_numbers_without_provenance_tags(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    preds = Predictions(board.db)
    board.set_design_space({"designs": [{"design": "all-logged-fixed", "words": "copy every call", "seeds": [0]}],
                            "references": []})
    maria = User("07-maria", 7, "maria")
    board.submit(maria, {"model": "07-maria/fix-impostor", "recipe": "fix:impostor|generated", "metrics": {
        "dollars_per_call": 1.0, "slice_change": 5.0, "ordinary_change": 0.0}})
    html = _page(board, preds)
    assert "Design space (trained before the event)</h2>" in html
    assert "stand-in" not in html and "not real results" not in html
