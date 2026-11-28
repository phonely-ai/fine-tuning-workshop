"""Room predictions: one answer per person per question, the room's distribution, validation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test_helpers import ApiHarness, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app


def predict(api: ApiHarness, headers: dict, question: str, answer: object) -> dict:
    resp = api.c.post("/v1/predictions", headers=headers, json={"question": question, "answer": answer})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_text_answers_one_per_person_later_replaces_earlier(api: ApiHarness) -> None:
    maria, bob, cy = api.user("07-maria"), api.user("07-bob"), api.user("08-cy")
    first = predict(api, maria, "which-agent-wins", "Claude")
    assert first["answer"] == "claude" and first["replaced"] is False
    assert predict(api, maria, "which-agent-wins", "  Ours ")["replaced"] is True  # replaces, case and spaces ignored
    predict(api, bob, "which-agent-wins", "ours")
    predict(api, cy, "which-agent-wins", "claude")
    out = api.c.get("/v1/predictions", params={"question": "which-agent-wins"}, headers=maria).json()
    assert out["count"] == 3 and out["counts"] == {"ours": 2, "claude": 1}
    assert list(out["counts"]) == ["ours", "claude"]  # most common first
    assert out["mean"] is None and out["mine"] == "ours"


def test_number_answers_give_a_mean(api: ApiHarness) -> None:
    users = [api.user(f"0{i}-user{i}") for i in range(1, 5)]
    for h, value in zip(users, (3, 4.5, 3, 7)):
        predict(api, h, "best-dollars-per-call", value)
    out = api.c.get("/v1/predictions?question=best-dollars-per-call", headers=users[0]).json()
    assert out["counts"] == {"3": 2, "4.5": 1, "7": 1}
    assert out["mean"] == pytest.approx(4.375) and out["median"] == pytest.approx(3.75) and out["numeric_count"] == 4
    everything = api.c.get("/v1/predictions", headers=users[0]).json()["data"]
    assert [q["question"] for q in everything] == ["best-dollars-per-call"]


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"question": "Which Agent", "answer": "x"}, "invalid_question"),
        ({"question": "q", "answer": ""}, "invalid_prediction"),
        ({"question": "q", "answer": "x" * 65}, "invalid_prediction"),
        ({"question": "q", "answer": True}, "invalid_prediction"),
        ({"question": "q", "answer": None}, "invalid_prediction"),
        ({"question": "q", "answer": [1]}, "invalid_prediction"),
    ],
)
def test_bad_predictions_are_rejected(api: ApiHarness, body: dict, code: str) -> None:
    resp = api.c.post("/v1/predictions", headers=api.user("07-maria"), json=body)
    assert resp.status_code == 400 and resp.json()["error"]["code"] == code


def test_predictions_need_a_login(api: ApiHarness) -> None:
    assert api.c.post("/v1/predictions", json={"question": "q", "answer": 1}).status_code == 401
    assert api.c.get("/v1/predictions").status_code == 401


@pytest.fixture
def fixed_questions(tmp_path: Path) -> Iterator[ApiHarness]:
    settings = make_settings(tmp_path, prediction_questions=("which-agent-wins", "best-recipe"))
    with TestClient(create_app(settings)) as client:
        yield ApiHarness(client)


def test_configured_questions_only_and_shown_even_unanswered(fixed_questions: ApiHarness) -> None:
    api = fixed_questions
    h = api.user("07-maria")
    resp = api.c.post("/v1/predictions", headers=h, json={"question": "spam", "answer": "x"})
    assert resp.status_code == 404 and "which-agent-wins" in resp.json()["error"]["message"]
    predict(api, h, "best-recipe", "hindsight")
    data = api.c.get("/v1/predictions", headers=h).json()["data"]
    assert [(q["question"], q["count"]) for q in data] == [("which-agent-wins", 0), ("best-recipe", 1)]
    page = api.c.get("/leaderboard").text
    assert "Which agent wins" in page and "No answers yet." in page and "hindsight" in page
