"""Room predictions: each person answers a question before the results are in; the room sees the spread.

One answer per person per question (a later answer replaces the earlier). An answer is a short
string (compared without case or extra spaces) or a number.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any

from .db import Database
from .errors import APIError
from .identity import User, is_rehearsal
from .timeutil import now_iso

QUESTION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_ANSWER_CHARS = 64


def clean_answer(answer: Any) -> str | float:
    """Validate an answer: a non-empty string of at most 64 characters (lowercased, spaces collapsed)
    or a finite number."""
    if isinstance(answer, bool):
        raise APIError(400, "invalid_prediction", "An answer is a short text or a number, not true/false.")
    if isinstance(answer, (int, float)):
        if not math.isfinite(answer):
            raise APIError(400, "invalid_prediction", "A number answer must be finite.")
        return float(answer)
    if isinstance(answer, str):
        text = " ".join(answer.split()).lower()
        if not text or len(text) > MAX_ANSWER_CHARS:
            raise APIError(400, "invalid_prediction", f"A text answer must be 1 to {MAX_ANSWER_CHARS} characters.")
        return text
    raise APIError(400, "invalid_prediction", "'answer' must be a short text or a number.")


def answer_label(answer: str | float) -> str:
    """How an answer is shown and counted: numbers without a trailing .0."""
    if isinstance(answer, float):
        return str(int(answer)) if answer.is_integer() and abs(answer) < 1e15 else f"{answer:g}"
    return answer


class Predictions:
    """Answers in SQLite, keyed by (user, question)."""

    def __init__(self, db: Database, allowed: tuple[str, ...] = ()) -> None:
        self.db = db
        self.allowed = allowed  # empty: any well-formed question id

    def check_question(self, question: Any) -> str:
        if not isinstance(question, str) or not QUESTION_RE.match(question):
            raise APIError(
                400, "invalid_question",
                "A question id is 1 to 64 lowercase letters, digits or dashes, e.g. 'which-agent-wins'.",
            )
        if self.allowed and question not in self.allowed:
            raise APIError(404, "unknown_question",
                           f"There is no question '{question}'. Open ones: {', '.join(self.allowed)}.")
        return question

    def submit(self, user: User, question: Any, answer: Any) -> dict[str, Any]:
        """Record (or replace) this person's answer. Returns it, with `replaced` saying if one existed."""
        question = self.check_question(question)
        value = clean_answer(answer)
        replaced = self.db.one("SELECT 1 AS x FROM predictions WHERE user = ? AND question = ?",
                               (user.username, question)) is not None
        created = now_iso()
        self.db.run(
            "INSERT OR REPLACE INTO predictions(user, question, table_no, answer, created_at) VALUES (?,?,?,?,?)",
            (user.username, question, user.table, json.dumps(value), created),
        )
        return {"user": user.username, "question": question, "answer": value, "created_at": created,
                "replaced": replaced}

    def distribution(self, question: str, user: User | None = None) -> dict[str, Any]:
        """The room's answers: count, counts per answer (most common first), mean and median of the numbers,
        and this person's own answer."""
        rows = [r for r in self.db.all("SELECT user, answer FROM predictions WHERE question = ?", (question,))
                if not is_rehearsal(r["user"])]  # rehearsal tables never reach the room's counts
        values = [json.loads(r["answer"]) for r in rows]
        counts: dict[str, int] = {}
        for v in values:
            label = answer_label(v)
            counts[label] = counts.get(label, 0) + 1
        ordered = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        numbers = [float(v) for v in values if isinstance(v, (int, float))]
        mine = next((json.loads(r["answer"]) for r in rows if user and r["user"] == user.username), None)
        return {
            "question": question,
            "count": len(values),
            "counts": ordered,
            "numeric_count": len(numbers),
            "mean": statistics.fmean(numbers) if numbers else None,
            "median": statistics.median(numbers) if numbers else None,
            "mine": mine,
        }

    def questions(self) -> list[str]:
        """The questions to show: the configured ones in order, else every answered one (first asked first)."""
        if self.allowed:
            return list(self.allowed)
        rows = self.db.all("SELECT question, MIN(created_at) AS first FROM predictions GROUP BY question "
                           "ORDER BY first, question")
        return [r["question"] for r in rows]

    def answers(self, prefixes: tuple[str, ...]) -> list[dict[str, Any]]:
        """Every person's answer to the questions starting with one of `prefixes` (e.g. ``score-``)."""
        rows = self.db.all("SELECT user, question, answer FROM predictions ORDER BY question, user")
        return [{"user": r["user"], "question": r["question"], "answer": json.loads(r["answer"])}
                for r in rows if r["question"].startswith(prefixes) and not is_rehearsal(r["user"])]

    def all(self, user: User | None = None) -> list[dict[str, Any]]:
        return [self.distribution(q, user) for q in self.questions()]
