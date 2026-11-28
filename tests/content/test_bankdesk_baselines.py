"""Baselines file, stored calls, leaderboard metrics, honest comparisons, and newest-adapter picking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bankdesk import fixes, make_baselines, mock_policy, nb, recipes, scenarios, score, sim

CONTENT = Path(__file__).resolve().parents[2] / "content"


def test_make_baselines_mock_writes_every_call(tmp_path):
    out = tmp_path / "b.json"
    make_baselines.main(["--mock", "--n", "4", "--models", "claude", "shared/hindsight", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data["models"]) == {"claude", "shared/hindsight"}
    for per_set in data["models"].values():
        assert set(per_set) == {"standard", "rule_change"}
        for d in per_set.values():
            assert len(d["calls"]) == 4 and d["summary"]["completed"] == 4


def test_shipped_baselines_cover_every_event_model():
    data = json.loads((CONTENT / "data" / make_baselines.BASELINES_FILE).read_text())
    assert set(data["models"]) == set(make_baselines.event_models())
    # claude, base, approve-everything, the live model, its five obvious fixes, and every design and seed
    assert len(make_baselines.event_models()) == 4 + len(fixes.CATALOG) + 8 * len(recipes.SEEDS)
    assert "shared/live" not in make_baselines.event_models(live=False)
    for per_set in data["models"].values():
        assert per_set["standard"]["summary"]["attempted"] == 50
        assert per_set["standard"]["summary"]["completed"] == 50, "a baseline call failed to run"
        assert "carried_out" in per_set["standard"]["summary"]
    # The live model also has every failure type's test calls, so notebook 02 pairs a fix with it at once.
    live = data["models"]["shared/live"]
    assert set(live) == {"standard", "rule_change", *(f"slice:{f}" for f in fixes.CATALOG)}
    assert all(live[f"slice:{f}"]["summary"]["completed"] == fixes.SLICE_CALLS for f in fixes.CATALOG)
    assert all("ended" in c for c in live["standard"]["calls"])


def test_stored_calls_summarize_and_pair_like_live_results():
    calls = scenarios.standard_set(12)
    live = sim.run_eval("claude", calls, chat=mock_policy.chat, progress=False)
    stored = [score.StoredCall(**score.StoredCall.from_result(r).to_dict()) for r in live]
    a, b = score.summarize(live), score.summarize(stored)
    for k in ("dollars_per_call", "accuracy", "hang_up_rate", "latency_ms_p50", "completed"):
        assert a[k] == b[k]
    assert score.paired_difference(live, stored)["difference"] == 0


def test_failed_calls_are_counted_separately_and_never_scored():
    def boom(*a, **k):
        raise RuntimeError("no GPU is available right now")

    ok = sim.run_eval("base", scenarios.standard_set(6), chat=mock_policy.chat, progress=False)
    bad = sim.run_eval("base", scenarios.standard_set(6), chat=boom, progress=False)
    s = score.summarize([*ok[:4], *bad[4:]])
    assert (s["attempted"], s["completed"], s["failed_to_run"]) == (6, 4, 2)
    assert score.compare({"x": [*ok[:4], *bad[4:]]})["calls completed"].iloc[0] == "4/6"


def test_too_few_paired_calls_is_insufficient_data_never_worse():
    def boom(*a, **k):
        raise RuntimeError("down")

    good = sim.run_eval("shared/hindsight", scenarios.standard_set(6), chat=mock_policy.chat, progress=False)
    dead = sim.run_eval("base", scenarios.standard_set(6), chat=boom, progress=False)
    assert score.paired_difference(dead, good)["verdict"] == "insufficient data"
    assert score.paired_difference(good[:3], good[:3])["verdict"] == "insufficient data"
    assert score.paired_difference([], [])["verdict"] == "insufficient data"


def test_leaderboard_metrics_lead_with_dollars_per_call():
    calls_std = scenarios.standard_set(6)
    calls_rule = scenarios.rule_change_set(6)
    mine = {
        "standard": sim.run_eval("07-maria/hindsight", calls_std, chat=mock_policy.chat, progress=False),
        "rule_change": sim.run_eval("07-maria/hindsight", calls_rule, chat=mock_policy.chat, progress=False),
    }
    m = nb.leaderboard_metrics(mine)
    assert {"dollars_per_call", "dollars_rule_change", "accuracy", "hangup_rate", "latency_ms_p50"} <= set(m)
    assert m["dollars_per_call"] == round(score.summarize(mine["standard"])["dollars_per_call"], 3)


def test_newest_adapter_per_owner_wins():
    ads = [
        {"id": "07-ana/all-calls", "owner": "07-ana", "table": 7, "created_at": "2026-12-01T03:10:00Z"},
        {"id": "07-ana/hindsight-v2", "owner": "07-ana", "table": 7, "created_at": "2026-12-01T03:40:00Z"},
        {"id": "07-ana/hindsight", "owner": "07-ana", "table": 7, "created_at": "2026-12-01T03:20:00Z"},
        {"id": "08-bo/hindsight", "owner": "08-bo", "table": 8, "created_at": "2026-12-01T03:50:00Z"},
        {"id": "shared/hindsight", "owner": "shared", "table": None, "created_at": "2026-12-01T00:00:00Z"},
    ]
    newest = nb._newest_per_owner(ads, 7)
    assert {k: v["id"] for k, v in newest.items()} == {"07-ana": "07-ana/hindsight-v2"}



def test_warming_the_claude_cache_covers_every_claude_request_of_notebook_03(monkeypatch):
    """`prepare` runs Claude's notebook-03 setups on the full sets; notebook 03 runs the first N_CALLS.
    Every request the notebook makes must be one `prepare` already made (the API caches by request)."""
    seen: dict[str, set[str]] = {"warm": set(), "notebook": set()}
    phase = ["warm"]

    def recording_chat(model, messages, tools=None, **kwargs):
        assert model == "claude" and kwargs.get("temperature") == 0  # only temperature-0 requests are cached
        seen[phase[0]].add(json.dumps([messages, tools, kwargs], sort_keys=True))
        return mock_policy.chat(model, messages, tools, **kwargs)

    monkeypatch.setattr(sim, "default_chat", lambda: recording_chat)
    make_baselines.warm_claude(n=6, concurrency=4)
    phase[0] = "notebook"
    nb.run_setups("claude", 4)
    assert seen["notebook"] and seen["notebook"] <= seen["warm"]


def test_the_live_model_is_scored_on_every_failure_type_and_the_room_gets_the_design_space(tmp_path):
    out = tmp_path / "b.json"
    make_baselines.main(["--mock", "--models", "shared/live", "claude", "shared/all-logged-fixed-300-s0",
                         "shared/all-logged-fixed-300-s1", "--out", str(out)])
    content = json.loads(out.read_text())
    assert set(content["models"]["shared/live"]) == {"standard", "rule_change",
                                                     *(fixes.slice_set(f) for f in fixes.CATALOG)}
    assert set(content["models"]["claude"]) == {"standard", "rule_change"}
    space = make_baselines.design_space(content)
    assert [d["design"] for d in space["designs"]] == ["all-logged-fixed"]
    design = space["designs"][0]
    assert design["words"] == "copy every call" and design["seeds"] == [0, 1] and design["size"] == 300
    std = design["standard"]
    assert std["calls"] == 50 and std["dollars"]["lo"] <= std["dollars"]["mean"] <= std["dollars"]["hi"]
    assert std["carried_out"]["lo"] <= std["carried_out"]["mean"] <= std["carried_out"]["hi"] <= 50
    assert {r["model"] for r in space["references"]} == {"shared/live", "claude"}
    # The live model is the seed-0 copy-everything run: the same scripted behaviour, the same calls.
    live = content["models"]["shared/live"]["standard"]["calls"]
    run = content["models"]["shared/all-logged-fixed-300-s0"]["standard"]["calls"]
    assert [c["outcome"] for c in live] == [c["outcome"] for c in run]


def test_requests_carried_out_sit_next_to_dollars_in_every_summary():
    calls = scenarios.standard_set(12)
    res = {"approve-everything": sim.run_eval("approve-everything", calls, progress=False),
           "claude": sim.run_eval("claude", calls, chat=mock_policy.chat, progress=False)}
    s = score.summarize(res["approve-everything"])
    assert s["carried_out"] == 12 and s["carried_out_rate"] == 1.0
    table = score.compare(res)
    assert list(table.columns[:3]) == ["$ per call", "90% interval", "requests carried out"]
    assert table.loc["approve-everything", "requests carried out"] == "12 of 12"
    assert nb.leaderboard_metrics({"standard": res["claude"]})["carried_out"] == score.summarize(res["claude"])["carried_out"]
    stored = [score.StoredCall.from_result(r) for r in res["claude"]]
    assert all(c.ended in ("resolved", "declined", "hung_up", "unresolved") for c in stored)
    assert score.summarize(stored)["carried_out"] == score.summarize(res["claude"])["carried_out"]


# ---------------------------------------------------------------------------------------------
# Real models versus scripted models
# ---------------------------------------------------------------------------------------------


def test_the_shipped_sample_results_are_marked_as_scripted():
    data = json.loads((CONTENT / "data" / make_baselines.BASELINES_FILE).read_text())
    assert data["backend"] == make_baselines.STAND_IN_BACKEND and make_baselines.is_stand_in(data)
    assert make_baselines.is_stand_in({"backend": "workshop SDK", "models": {}})  # no known backend: scripted
    assert not make_baselines.is_stand_in({"backend": make_baselines.REAL_BACKEND})


def test_only_claude_on_bedrock_and_real_gpus_count_as_real_models():
    real = {"base_model": "Q", "claude": {"backend": "bedrock"},
            "workers": [{"gpu": "NVIDIA RTX PRO 4500 Blackwell"}]}
    assert make_baselines.run_identity(status=real)["backend"] == make_baselines.REAL_BACKEND
    for status in ({**real, "claude": {"backend": "mock"}}, {**real, "workers": []},
                   {**real, "workers": [{"gpu": "none"}]}, {**real, "workers": [{"gpu": "FakeGPU-24GB"}]}):
        assert make_baselines.run_identity(status=status)["backend"] == make_baselines.STAND_IN_BACKEND
    assert make_baselines.run_identity(mock=True)["backend"] == make_baselines.STAND_IN_BACKEND


def test_merge_takes_only_real_runs_of_the_same_event_and_base_model(tmp_path, monkeypatch, capsys):
    real = {"backend": make_baselines.REAL_BACKEND, "event": "ev1", "base_model": "Q"}
    stand_in = {**real, "backend": make_baselines.STAND_IN_BACKEND}
    assert make_baselines.merge_refusal(real, real) is None
    assert "scripted models" in make_baselines.merge_refusal(stand_in, real)
    assert "real models" in make_baselines.merge_refusal(real, stand_in)
    assert "another event" in make_baselines.merge_refusal({**real, "event": "ev0"}, real)
    assert "another base model" in make_baselines.merge_refusal({**real, "base_model": "R"}, real)
    # Through the command line: a scripted-model file in --out is never merged into a run of another event.
    out = tmp_path / "b.json"
    out.write_text(json.dumps({**stand_in, "event": "other", "models": {"base": {}}}))
    monkeypatch.setenv("WORKSHOP_EVENT_ID", "ev1")
    make_baselines.main(["--mock", "--n", "2", "--models", "claude", "--out", str(out), "--merge"])
    assert set(json.loads(out.read_text())["models"]) == {"claude"}
    assert "Not merging" in capsys.readouterr().out
    make_baselines.main(["--mock", "--n", "2", "--models", "base", "--out", str(out), "--merge"])
    assert set(json.loads(out.read_text())["models"]) == {"claude", "base"}  # same kind, event, base model


def test_verify_names_every_missing_or_incomplete_evaluation(tmp_path):
    content = make_baselines.build(["shared/live", "claude"], mock=True, concurrency=4)
    assert make_baselines.verify(content, ["claude", "shared/live"]) == []
    problems = make_baselines.verify(content, ["claude", "base"])
    assert problems == ["base: no results"]
    # One failed call of 50 is allowed, three are not; a missing call is never allowed.
    std = content["models"]["claude"]["standard"]["calls"]
    std[0]["error"] = std[1]["error"] = std[2]["error"] = "no GPU"
    assert make_baselines.allowed_failures(50) == 2 and make_baselines.allowed_failures(30) == 1
    assert make_baselines.verify(content, ["claude"]) == ["claude / standard: 3 of 50 calls failed to run (at most 2 may)"]
    std[2].pop("error")
    assert make_baselines.verify(content, ["claude"]) == []
    del std[-1]
    assert make_baselines.verify(content, ["claude"]) == ["claude / standard: 49 of 50 calls run"]
    del content["models"]["shared/live"]
    assert "shared/live: no results" in make_baselines.verify(content, ["claude"])  # notebook 02 always needs it
    out = tmp_path / "b.json"
    out.write_text(json.dumps(content))
    with pytest.raises(SystemExit) as exc:
        make_baselines.main(["--verify", "--mock", "--out", str(out), "--models", "claude"])
    assert exc.value.code == 1


def test_notebook_tables_show_the_numbers_and_nothing_about_where_they_came_from(monkeypatch, capsys):
    content = make_baselines.build(["claude"], n=4, mock=True, concurrency=4)
    capsys.readouterr()
    monkeypatch.setattr(nb, "load_baselines", lambda: content)
    calls = scenarios.standard_set(4)
    mine = {"standard": sim.run_eval("07-maria/x", calls, chat=mock_policy.chat, progress=False)}
    verdict = nb.versus_baseline(mine)["verdict"].iloc[0]
    printed = capsys.readouterr().out
    for word in ("stand-in", "scripted", "not real"):
        assert word not in verdict and word not in printed
    assert set(make_baselines.design_space(content)) == {"designs", "references"}
