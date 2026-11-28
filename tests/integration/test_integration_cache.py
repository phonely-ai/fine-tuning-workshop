"""The room as a live experiment, end to end: 20 people pick among 4 recipes, the training cache
trains each distinct training set once, and everyone gets a model of their own name that answers."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

import httpx
import pytest
from integration_stack import Stack

import workshop as ws

Login = Callable[[Stack, str], None]
RECIPES = ("all-logged-fixed", "successful-logged-fixed", "all-hindsight-fixed", "all-hindsight-varied")
SETTINGS = {"lora_rank": 8, "max_steps": 60}


def recipe_rows(recipe: str) -> list[dict]:
    """The training set a recipe builds (deterministic, like the notebooks' fixed-seed sampling)."""
    return [{"prompt": [{"role": "system", "content": "You are a bank agent."},
                        {"role": "user", "content": f"{recipe}: caller {i} lost a card"}],
             "completion": [{"role": "assistant", "content": f"{recipe} answer {i}"}]} for i in range(10)]


def test_twenty_people_four_recipes_four_training_runs(fresh_stack: Stack, login: Login,
                                                       capsys: pytest.CaptureFixture) -> None:
    s = fresh_stack
    s.start_llm().start_api()
    s.start_worker("gpu-1", steps=4, step_s=0.25)
    s.start_worker("gpu-2", steps=4, step_s=0.25)

    people = [(f"{1 + i // 4:02d}-p{i}", RECIPES[i % 4]) for i in range(20)]  # tables of four
    jobs: dict[str, ws.Job] = {}
    for user, recipe in people:  # everyone submits within a second or two: most find a run to share
        login(s, user)
        jobs[user] = ws.train("bank", recipe_rows(recipe), recipe=SETTINGS)

    for user, _ in people:
        login(s, user)
        assert jobs[user].wait(progress=False, poll_s=1) == f"{user}/bank"
    infos = {}
    for user, _ in people:
        login(s, user)
        infos[user] = jobs[user].info()

    # Exactly one real training run per distinct training set; the other 16 shared or reused one.
    real = [u for u, info in infos.items() if not info["cached"] and not info["shared_run"]]
    assert len(real) == 4, real
    assert len({infos[u]["train_key"] for u in real}) == 4
    db = sqlite3.connect(f"file:{s.tmp / 'data' / 'workshop.db'}?mode=ro", uri=True)
    try:
        claimed = db.execute("SELECT COUNT(*) FROM jobs WHERE attempt > 0").fetchone()[0]
        archives = db.execute("SELECT COUNT(DISTINCT path) FROM adapters").fetchone()[0]
    finally:
        db.close()
    assert claimed == 4 and archives == 4
    assert sum(1 for p in (s.tmp / "data" / "adapters").rglob("*.tar.gz")) == 4

    # Everyone's model answers under their own name, and their tablemates can use it too.
    for user, _ in people[:8]:
        login(s, user)
        assert ws.chat(f"{user}/bank", [{"role": "user", "content": "hi"}])["model"] == f"{user}/bank"
    login(s, "01-p1")
    assert ws.chat("01-p0/bank", [{"role": "user", "content": "hi"}])["model"] == "01-p0/bank"
    login(s, "02-p4")
    with pytest.raises(ws.WorkshopError, match="another table"):
        ws.chat("01-p0/bank", [{"role": "user", "content": "hi"}])
    # Workers hold the four trained adapters, not twenty copies.
    loaded = {a for w in s.admin_state()["workers"] for a in w["loaded_adapters"]}
    assert loaded <= {f"{u}/bank" for u in real}

    # A latecomer with an already-trained set is ready at once, and the SDK says why.
    login(s, "06-late")
    capsys.readouterr()
    late = ws.train("bank", recipe_rows("all-hindsight-fixed"), recipe=SETTINGS)
    assert late.cached is True
    assert late.wait(progress=False) == "06-late/bank"
    assert "Ready at once: this exact training set was already trained (same data and settings), so " \
           "06-late/bank needed no training." in capsys.readouterr().out

    # The room predicts, and the projector shows it.
    for user, recipe in people[:6]:
        login(s, user)
        ws.predict("best-recipe", recipe)
    assert ws.predictions("best-recipe")["count"] == 6
    page = httpx.get(f"{s.api_url}/leaderboard").text
    assert "Best recipe" in page and "hindsight" in page


def test_organisers_pretrain_a_design_and_the_notebook_gets_it_from_the_cache(
        stack: Stack, login: Login, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """`./workshop prepare` (make_shared_adapters) then the design notebook's own calls: no second training run."""
    from integration_stack import ADMIN_TOKEN

    from bankdesk import data, make_shared_adapters, nb, recipes

    monkeypatch.setenv("ADMIN_TOKEN", ADMIN_TOKEN)
    design, size = "all-hindsight-varied", 25
    assert make_shared_adapters.main(["--api", stack.api_url, "--designs", design, "--sizes", str(size),
                                      "--seeds", "1", "--poll-s", "0.5", "--timeout-min", "2"]) == 0
    login(stack, "12-nia")
    assert f"shared/{design}-{size}-s1" in ws.models()

    capsys.readouterr()
    ts = recipes.training_set(design, size, data.load_logs(), seed=1)  # exactly what notebook 02 runs
    adapter = nb.train_design(ts)
    assert adapter == f"12-nia/{design}-{size}-s1"
    assert capsys.readouterr().out.strip().startswith("Ready at once:")
    job = ws.jobs()[0]
    assert job["cached"] is True and job["status"] == "succeeded"
    # Training it again reuses the person's own adapter instead of failing on the name.
    assert nb.train_design(ts) == adapter and len(ws.jobs()) == 1
    assert ws.chat(adapter, [{"role": "user", "content": "hi"}])["model"] == adapter
