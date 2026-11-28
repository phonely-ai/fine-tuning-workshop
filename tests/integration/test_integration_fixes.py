"""Fix one failure, end to end on the laptop stack: the organisers publish the live model, a person
builds a fix from the building blocks, continues training the live model with the real worker agent
(mock trainer), and the fixed model behaves differently; identical fixes come from the cache, and a
second fix can start from the first."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from integration_stack import ADMIN_TOKEN, Stack

import workshop as ws
from bankdesk import fixes, make_shared_adapters, recipes, sim

Login = Callable[[Stack, str], None]


def test_a_fix_continues_the_live_model_and_changes_how_it_behaves(
        fresh_stack: Stack, login: Login, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s = fresh_stack
    # The real agent heartbeats every 2 s (the API's setting), so it needs the API's usual patience.
    s.api_env = {"WORKER_UNHEALTHY_S": "15", "WORKER_REMOVE_S": "60"}
    s.start_llm().start_api()
    s.start_agent("gpu-1")
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN_TOKEN)
    assert make_shared_adapters.main(["--api", s.api_url, "--live", "--poll-s", "0.5", "--timeout-min", "2"]) == 0

    login(s, "05-ines")
    live = {a["id"]: a for a in ws.adapters()}["shared/live"]
    assert live["recipe"]["lora_rank"] == recipes.TRAINING["lora_rank"]
    data = fixes.mix(fixes.generated("impostor", n=60, seed=7), fixes.ordinary(n=40, seed=7))
    adapter = fixes.train_fix(data, "impostor")
    assert adapter == "05-ines/fix-impostor"
    job = ws.jobs()[0]
    assert job["recipe"]["init_adapter"] == "shared/live" and job["recipe"]["batch_size"] == 4
    assert not job["cached"] and any("continues training shared/live" in line for line in job["log_tail"])
    mine = {a["id"]: a for a in ws.adapters()}[adapter]
    assert mine["parent"] == "shared/live"

    # The fixed model handles impostors; the live model it started from does not (dev mode's scripted models).
    calls = fixes.test_calls("impostor")
    fixed = sim.run_eval(adapter, calls, progress=False)
    before = sim.run_eval("shared/live", calls, progress=False)
    assert not any(r.error for r in [*fixed, *before])
    assert sum(r.outcome == "correct" for r in fixed) > sum(r.outcome == "correct" for r in before)

    # A tablemate's default data is drawn with a seed of their own, so it differs from 05-ines's
    # default and trains for real; exactly the same examples come from the cache, same parent.
    login(s, "05-joao")
    assert [x["completion"] for x in fixes.ordinary(n=40)] != [
        x["completion"] for x in fixes.ordinary(n=40, seed=fixes._seed(None) + 1)]
    same = fixes.train_fix(fixes.mix(fixes.generated("impostor", n=60, seed=7), fixes.ordinary(n=40, seed=7)), "impostor")
    assert same == "05-joao/fix-impostor" and ws.jobs()[0]["cached"] is True
    assert {a["id"]: a for a in ws.adapters()}[same]["parent"] == "shared/live"

    # Going around again: a second fix starts from the first one.
    login(s, "05-ines")
    second = fixes.train_fix(fixes.mix(fixes.generated("phone-limit", n=60), fixes.ordinary(n=40)), "phone-limit",
                             start=adapter)
    assert {a["id"]: a for a in ws.adapters()}[second]["parent"] == adapter
    assert ws.jobs()[0]["recipe"]["init_adapter"] == adapter
