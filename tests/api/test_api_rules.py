"""Small pure rules: recipe defaults and caps, upload validation, identity and visibility, leaderboard."""

from __future__ import annotations

import pytest
from api_test_helpers import example, jsonl

from workshop_api.db import Database
from workshop_api.errors import APIError
from workshop_api.files import MAX_LINES, check_jsonl
from workshop_api.identity import User, UserStore, adapter_owner, can_use_adapter, parse_username
from workshop_api.leaderboard import Leaderboard, validate_entry
from workshop_api.pages import leaderboard_html
from workshop_api.recipes import normalize_recipe

# ----- recipes ------------------------------------------------------------------------------


def test_recipe_defaults() -> None:
    assert normalize_recipe(None) == {
        "lora_rank": 16, "lora_alpha": 32, "learning_rate": 2e-4, "epochs": 1,
        "max_steps": 0, "max_seq_len": 2048, "batch_size": 8, "seed": 0,
    }


def test_alpha_follows_rank_unless_given() -> None:
    assert normalize_recipe({"lora_rank": 8})["lora_alpha"] == 16
    assert normalize_recipe({"lora_rank": 8, "lora_alpha": 8})["lora_alpha"] == 8


@pytest.mark.parametrize(
    "recipe",
    [
        {"lora_rank": 3}, {"lora_rank": 65}, {"learning_rate": 2e-3}, {"learning_rate": 1e-7}, {"epochs": 4},
        {"epochs": 0}, {"max_steps": 401}, {"max_seq_len": 4097}, {"batch_size": 33}, {"batch_size": 0},
        {"lora_rank": 16.5}, {"lora_rank": "16"}, {"epochs": True}, {"learning_rate": float("nan")},
        {"warmup": 10},
    ],
)
def test_recipe_out_of_range_is_rejected(recipe: dict) -> None:
    with pytest.raises(APIError) as err:
        normalize_recipe(recipe)
    assert err.value.status == 400 and err.value.code == "invalid_recipe"


def test_recipe_edges_are_allowed() -> None:
    r = normalize_recipe({"lora_rank": 64, "learning_rate": 1e-3, "epochs": 3, "max_steps": 400,
                          "max_seq_len": 4096, "batch_size": 32, "seed": 7})
    assert r["lora_rank"] == 64 and r["max_steps"] == 400 and r["seed"] == 7


# ----- uploads ------------------------------------------------------------------------------


def test_valid_jsonl_counts_lines_and_ignores_blank_ones() -> None:
    checked = check_jsonl(jsonl([example(1), example(2)]) + b"\n\n")
    assert checked.lines == 2 and checked.problem is None


def test_json_objects_that_are_not_training_examples_are_stored_with_a_problem() -> None:
    checked = check_jsonl(b'{"messages": []}\n')
    assert checked.lines == 1 and "prompt" in (checked.problem or "")


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"", "empty_file"),
        (b"\n\n", "empty_file"),
        (b'{"a": 1}\nnot json\n', "invalid_file"),
        (b"[1, 2]\n", "invalid_file"),
        (b"\xff\xfe", "invalid_file"),
        (b"{}\n" * (MAX_LINES + 1), "too_many_lines"),
        (b" " * (20 * 1024 * 1024 + 1), "file_too_large"),
    ],
)
def test_bad_uploads_are_rejected(data: bytes, code: str) -> None:
    with pytest.raises(APIError) as err:
        check_jsonl(data)
    assert err.value.code == code


def test_line_number_is_in_the_message() -> None:
    with pytest.raises(APIError, match="Line 2"):
        check_jsonl(b'{"a": 1}\n{oops\n')


def test_completion_must_be_assistant_messages() -> None:
    row = {"prompt": [{"role": "user", "content": "x"}], "completion": [{"role": "user", "content": "y"}]}
    assert "assistant" in (check_jsonl(jsonl([row])).problem or "")


# ----- identity -----------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "table"), [("07-maria", 7), ("12-al", 12), ("00-x1", 0)])
def test_valid_usernames(name: str, table: int) -> None:
    assert parse_username(name)[0] == table


@pytest.mark.parametrize("name", ["7-maria", "07-Maria", "07-m", "07-1abc", "07_maria", "07-" + "a" * 17, ""])
def test_invalid_usernames(name: str) -> None:
    with pytest.raises(APIError):
        parse_username(name)


def test_adapter_visibility() -> None:
    maria = User("07-maria", 7, "maria")
    assert can_use_adapter(maria, "07-maria/hindsight")
    assert can_use_adapter(maria, "07-bob/x")  # tablemate
    assert can_use_adapter(maria, "shared/baseline")
    assert not can_use_adapter(maria, "08-zed/x")  # other table
    assert not can_use_adapter(maria, "07-bob/Bad_Name")
    assert adapter_owner("gpt-4") is None


def test_minting_is_idempotent(tmp_path) -> None:
    store = UserStore(Database(tmp_path / "db.sqlite"))
    user, token = store.mint("07-maria")
    assert store.mint("07-maria")[1] == token
    assert store.by_token(token) == user
    fresh = UserStore(store.db)  # empty cache: reads from SQLite
    assert fresh.by_token(token) == user
    assert fresh.by_token("nope") is None and fresh.by_token("") is None


# ----- leaderboard --------------------------------------------------------------------------


def test_leaderboard_summary_best_per_person_and_recipe_means(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    maria, bob, zed = User("07-maria", 7, "maria"), User("07-bob", 7, "bob"), User("08-zed", 8, "zed")
    board.submit(maria, {"model": "base", "recipe": "base", "metrics": {"dollars_per_call": 1.0}})
    board.submit(maria, {"model": "07-maria/h", "recipe": "hindsight", "metrics": {"dollars_per_call": 5.0}})
    board.submit(maria, {"model": "07-maria/h", "recipe": "hindsight", "metrics": {"dollars_per_call": 4.0}})
    board.submit(bob, {"model": "07-bob/a", "recipe": "all_calls", "metrics": {"dollars_per_call": 2.0}})
    board.submit(zed, {"model": "08-zed/h", "recipe": "hindsight", "metrics": {"dollars_per_call": 3.0}})
    s = board.summary()
    assert s["metric"] == "dollars_per_call" and s["entries"] == 5
    t7 = s["tables"][0]
    assert t7["table"] == 7 and [e["user"] for e in t7["best"]] == ["07-maria", "07-bob"]
    assert t7["best"][0]["metrics"]["dollars_per_call"] == 5.0
    recipes = {r["recipe"]: r for r in s["recipes"]}
    assert recipes["hindsight"] == {"recipe": "hindsight", "mean": 4.0, "count": 2, "mean_rule_change": None,
                                    "mean_carried_out": None}  # maria's best (5) and zed (3)
    assert recipes["all_calls"]["count"] == 1
    html = leaderboard_html(s)
    assert "Table 7" in html and "Table 8" in html and "hindsight" in html and "http-equiv='refresh'" in html
    assert "<script" not in html and "<link" not in html


def test_the_room_counts_everyone_who_posted_and_never_a_rehearsal_table(tmp_path) -> None:
    from workshop_api.predictions import Predictions

    db = Database(tmp_path / "db.sqlite")
    board = Leaderboard(db, "dollars_per_call")
    maria, ana, rehearsal = User("07-maria", 7, "maria"), User("08-ana", 8, "ana"), User("81-r1", 81, "r1")
    board.submit(maria, {"model": "base", "recipe": "hindsight", "metrics": {"dollars_per_call": 1.0}})
    board.submit(ana, {"model": "08-ana/x", "recipe": "run1-relabel", "metrics": {"dollars_per_call": 2.0}})
    board.submit(rehearsal, {"model": "81-r1/x", "recipe": "hindsight", "metrics": {"dollars_per_call": 9.0}})
    s = board.summary()
    # Ana posted only an experiment (no standard score): she still counts; the rehearsal table never does.
    assert s["people"] == 2 and s["entries"] == 2 and [t["table"] for t in s["tables"]] == [7]
    assert "No standard-call results yet" not in leaderboard_html(s)
    preds = Predictions(db)
    preds.submit(maria, "lookalike-served-copy", 5)
    preds.submit(rehearsal, "lookalike-served-copy", 15)
    room = preds.distribution("lookalike-served-copy")
    assert room["count"] == 1 and room["mean"] == 5.0


def test_leaderboard_requires_dollars_per_call_and_never_falls_back(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    with pytest.raises(APIError) as err:
        board.submit(User("01-a1", 1, "a1"), {"model": "base", "recipe": "r", "metrics": {"accuracy": 0.5}})
    assert err.value.status == 400 and err.value.code == "missing_metric" and "dollars_per_call" in err.value.message
    assert board.entries() == [] and board.summary()["metric"] == "dollars_per_call"


def test_leaderboard_entries_sorted_by_dollars_per_call_descending(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "dollars_per_call")
    user = User("01-a1", 1, "a1")
    for value in (2.0, -3.5, 7.25, 0.0):
        board.submit(user, {"model": "base", "recipe": "r", "metrics": {"dollars_per_call": value, "accuracy": 1}})
    assert [e["metrics"]["dollars_per_call"] for e in board.entries()] == [7.25, 2.0, 0.0, -3.5]
    assert [e["metrics"]["dollars_per_call"] for e in board.entries(table=1)] == [7.25, 2.0, 0.0, -3.5]


def test_leaderboard_html_escapes_user_text(tmp_path) -> None:
    board = Leaderboard(Database(tmp_path / "db.sqlite"), "m")
    board.submit(User("01-a1", 1, "a1"), {"model": "base", "recipe": "<script>x</script>", "metrics": {"m": 1}})
    assert "<script>x" not in leaderboard_html(board.summary())


@pytest.mark.parametrize(
    "body",
    [
        {"model": "", "recipe": "r", "metrics": {"m": 1}},
        {"model": "base", "recipe": "", "metrics": {"m": 1}},
        {"model": "base", "recipe": "r", "metrics": {}},
        {"model": "base", "recipe": "r", "metrics": {"m": "high"}},
        {"model": "base", "recipe": "r", "metrics": {"m": float("inf")}},
        {"model": "base", "recipe": "r", "metrics": {"m": True}},
    ],
)
def test_bad_entries_are_rejected(body: dict) -> None:
    with pytest.raises(APIError):
        validate_entry(body)
