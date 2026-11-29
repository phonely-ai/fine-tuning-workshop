"""Varied caller wording for training: say a logged call's caller turns again, in another wording.

A model fine-tuned on calls with one scripted caller learns that caller's words. The fix is to train on
the same calls with the caller worded in other ways, keeping every label. A label stays right only if
the agent sees the same thing: the same account numbers and amounts, heard the same way, and the same
confirmations and corrections. So the caller's turns are said again from what the wording table
rendered, not rewritten freely.

Every caller turn is noted when it is said (``caller_notes`` in a logged call, see
:attr:`bankdesk.caller.Caller.notes`): the utterance kinds, their slots, what the recognizer heard of each
account number and amount, and the words it dropped. :func:`rerender` says each turn again in another
wording table with the same kinds, the same slots and the same hearings. Every agent turn, tool call
and tool result stays as it was, and so does an example's completion (its label).

- A dropped word comes back only where the new wording uses the same sentence. A filler word lost in
  the old sentence (a "the", a "really") is not carried over; new sentences are said in full.
- A turn it cannot say again faithfully makes :func:`rerender` refuse (return ``None``): a turn with no
  note, or one where the recognizer dropped a word that carries meaning ("haven't", "right") from a
  sentence the new wording says differently.
- :func:`check` compares what the agent sees before and after: the same agent turns, tool calls and tool
  results; in every caller turn the same account numbers and amounts as heard, every other detail
  (names, dates, codes, where the money goes) word for word, and the same confirmations and corrections.

:func:`rerender_examples` does this for a set of training examples built from logged calls and says how
many came through.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable

from . import noise
from .caller import amounts_in, ids_in
from .wording import CallerWording, load

# The kinds that confirm or correct a read-back: the same ones must answer the same read-backs.
VERDICTS = (
    "confirm_readback", "correct_account", "correct_amount", "wrong_amount", "wrong_role_mine",
    "wrong_role_destination", "unrecognised_number",
)  # fmt: skip


def _tidy(text: str) -> str:
    return re.sub(r"\s+([.,?])", r"\1", text).strip()


def _table(wording: CallerWording | str) -> CallerWording:
    return wording if isinstance(wording, CallerWording) else load(wording)


def _pick(seed: int, call_id: str, turn: int, item: int, kind: str):
    """The phrasing for one thing said, fixed per call: every example cut from a call gets the same words."""
    return lambda options: noise.rng_for("rerender", seed, call_id, turn, item, kind).randrange(options)


def _heard(part: tuple, index: int, note: dict, drops: dict[int, set[int]]) -> str:
    """What the agent hears of one part, given the turn's hearings."""
    kind = part[0]
    if kind in ("t", "w"):
        words = part[1].split(" ")
        gone = drops.get(index, set())
        return " ".join(w for i, w in enumerate(words) if i not in gone)
    if kind == "c":
        return part[1]
    if kind == "id":
        if note.get("spelled"):
            return noise.spelled_id(part[2])
        return noise.spoken_id(note["heard"]["account"])
    return f"{note['heard']['amount']} dollars"


def _drops(note: dict, same: bool) -> dict[int, set[int]] | None:
    """The words to drop again (by part and position), or None if a word that mattered was lost in a
    sentence the new wording does not say the same way."""
    out: dict[int, set[int]] = {}
    for part, i, word in note.get("dropped", []):
        if not same and noise.is_key_word(word):
            return None
        if same:
            out.setdefault(part, set()).add(i)
    return out


def _renoted(note: dict, phrasing: int | None, same: bool) -> dict:
    """A note for the turn as said again: the new phrasing, and only the drops that came back."""
    out = {k: v for k, v in note.items() if k not in ("p", "dropped", "false_start")}
    if phrasing is not None:
        out["p"] = phrasing
    if same and note.get("dropped"):
        out["dropped"] = note["dropped"]
    return out


def say_turn(
    turn: dict, table: CallerWording, source: str, seed: int, call_id: str, number: int, heard_before: str
) -> tuple[str, dict] | None:
    """One caller turn said again in ``table`` from its note: the text the agent hears and the turn's new
    note; ``None`` if it cannot be said faithfully. ``source`` is the wording the turn was first said in
    (its dropped words come back where the new wording uses the same sentence) and ``heard_before`` what
    the agent heard then: the new text must give the agent the same numbers and details."""
    if not turn or turn.get("unannotated") or not turn.get("items"):
        return None
    heard: list[str] = []
    items: list[dict] = []
    for n, note in enumerate(turn["items"]):
        slots = note.get("slots", {})
        parts, phrasing = table.render(note["kind"], slots, _pick(seed, call_id, number, n, note["kind"]))
        same = table.name == source and phrasing == note.get("p")
        drops = _drops(note, same)
        if drops is None:
            return None
        rendered = [_heard(part, i, note, drops) for i, part in enumerate(parts)]
        new = _renoted(note, phrasing, same)
        start = note.get("false_start")
        if start is not None:  # a false start before the account number, as first said
            fs_parts, fs_phrasing = table.render(
                "self_correction", start.get("slots", {}), _pick(seed, call_id, number, n, "self_correction")
            )
            fs_same = table.name == source and fs_phrasing == start.get("p")
            fs_drops = _drops(start, fs_same)
            if fs_drops is None:
                return None
            at = next(i for i, part in enumerate(parts) if part[0] == "id")
            rendered[at:at] = [_heard(part, i, start, fs_drops) for i, part in enumerate(fs_parts)]
            new["false_start"] = _renoted(start, fs_phrasing, fs_same)
        heard.extend(rendered)
        items.append(new)
    text = _tidy(" ".join(heard))
    if _turn_differences(heard_before, text, turn):
        return None
    return text, {"items": items}


def _notes_of(call: dict) -> tuple[str, list[dict]] | None:
    notes = call.get("caller_notes")
    if not notes or "turns" not in notes:
        return None
    return notes.get("wording", "default"), notes["turns"]


def _messages(msgs: list[dict], turns: list[dict], table: CallerWording, source: str, seed: int,
              call_id: str) -> tuple[list[dict], list[dict]] | None:  # fmt: skip
    out, notes = [], []
    for m in msgs:
        if m.get("role") != "user":
            out.append(m)
            continue
        if len(notes) >= len(turns):
            return None
        said = say_turn(turns[len(notes)], table, source, seed, call_id, len(notes), m.get("content") or "")
        if said is None:
            return None
        out.append({**m, "content": said[0]})
        notes.append(said[1])
    return out, notes


def _plain(msgs: list[dict]) -> list[dict]:
    from .onpolicy import plain_messages

    return plain_messages(msgs)


def rerender(call_or_example: dict, wording: CallerWording | str, seed: int = 0, call: dict | None = None):
    """The call (a logged call, or a record from :func:`bankdesk.onpolicy.play`) or the training example
    with its caller's turns said in ``wording`` (a table or its name), or ``None`` if a turn cannot be
    said faithfully (see the module notes). ``seed`` picks the phrasings, the same for every example of a
    call.

    An example (``{"prompt", "completion", "tools"}``) is a cut of a call: pass that call as ``call``.
    Only the user turns of its prompt change; the completion and tools are untouched.
    """
    table = _table(wording)
    if "messages" in call_or_example:
        src = call_or_example
        found = _notes_of(src)
        if found is None:
            return None
        source, turns = found
        said = _messages(src["messages"], turns, table, source, seed, src.get("call_id", ""))
        if said is None:
            return None
        out = copy.deepcopy(src)
        out["messages"], new_turns = said
        out["caller_notes"] = {"wording": table.name, "turns": new_turns}
        out["rerendered"] = {"from": source, "seed": seed}
        return out
    example = call_or_example
    if call is None:
        raise ValueError("an example is a cut of a call: pass that call as call=...")
    found = _notes_of(call)
    if found is None:
        return None
    source, turns = found
    prompt = example["prompt"]
    head = prompt[:1] if prompt and prompt[0].get("role") == "system" else []
    convo = prompt[len(head) :]
    if _plain(convo) != _plain(call["messages"])[: len(convo)]:
        return None  # the example is not a cut of this call
    said = _messages(convo, turns, table, source, seed, call.get("call_id", ""))
    if said is None:
        return None
    out = copy.deepcopy(example)
    out["prompt"] = [*head, *said[0]]
    return out


def _turn_differences(old: str, new: str, turn: dict) -> list[str]:
    """What the agent would hear differently in one caller turn: account numbers and amounts as heard
    (read the way the caller reads them, so "W F 7 1 9, oh, ..." counts as W F 7 1 9 0), and every
    other detail word for word."""
    problems = []
    if ids_in(old) != ids_in(new):
        problems.append(f"account numbers {ids_in(old)} became {ids_in(new)}")
    if amounts_in(old) != amounts_in(new):
        problems.append(f"amounts {amounts_in(old)} became {amounts_in(new)}")
    for value in _detail_values(turn):
        if (value in old) != (value in new):
            problems.append(f"{value!r} is heard in only one of them")
    return problems


def _detail_values(turn: dict) -> list[str]:
    """Every detail of a turn that is said word for word: names, dates, codes, where the money goes..."""
    out = []
    for note in turn.get("items", []):
        for name, value in note.get("slots", {}).items():
            if name not in ("account", "amount"):
                out.append(str(value))
        if note.get("false_start"):
            out += [str(v) for v in note["false_start"].get("slots", {}).values()]
    return out


def check(before: dict, after: dict, call: dict | None = None) -> list[str]:
    """What differs, for the agent, between a call or example and its re-rendered copy (empty: nothing).

    Compared: every agent turn, tool call and tool result (and an example's completion and tools), which
    must be identical; and in each caller turn, the account numbers and amounts as the agent hears them,
    every other detail word for word, and which read-backs are confirmed or corrected. ``call`` is the
    call an example was cut from (its notes say which details each turn holds).
    """
    problems: list[str] = []
    if "messages" in before:
        old, new, notes = before["messages"], after.get("messages") or [], _notes_of(before)
    else:
        old, new, notes = before["prompt"], after.get("prompt") or [], _notes_of(call or {})
        if before.get("completion") != after.get("completion"):
            problems.append("the completion changed")
        if before.get("tools") != after.get("tools"):
            problems.append("the tools changed")
    if len(old) != len(new):
        return [*problems, f"{len(old)} messages became {len(new)}"]
    turns = notes[1] if notes else []
    after_notes = _notes_of(after) if "messages" in after else None
    if notes and after_notes:
        for k, (x, y) in enumerate(zip(turns, after_notes[1], strict=False)):
            said_x = [n["kind"] for n in x.get("items", []) if n["kind"] in VERDICTS]
            said_y = [n["kind"] for n in y.get("items", []) if n["kind"] in VERDICTS]
            if said_x != said_y:
                problems.append(f"caller turn {k}: read-back answers {said_x} became {said_y}")
            heard_x = [n.get("heard") for n in x.get("items", [])]
            heard_y = [n.get("heard") for n in y.get("items", [])]
            if heard_x != heard_y:
                problems.append(f"caller turn {k}: hearings {heard_x} became {heard_y}")
    number = 0
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        if a.get("role") != b.get("role"):
            problems.append(f"message {i}: role {a.get('role')} became {b.get('role')}")
            continue
        if a.get("role") != "user":
            if a != b:
                problems.append(f"message {i} ({a.get('role')}) changed")
            continue
        turn = turns[number] if number < len(turns) else {}
        problems += [
            f"message {i}: {p}"
            for p in _turn_differences(a.get("content") or "", b.get("content") or "", turn)
        ]
        number += 1
    return problems


def rerender_examples(examples, calls: Iterable[dict], wording: CallerWording | str, seed: int = 0):
    """Training examples (an :class:`bankdesk.recipes.Examples` built from ``calls``) with their prompts'
    caller turns said in ``wording``. Examples that cannot be said again faithfully, or whose copy fails
    :func:`check`, are left out; ``.rerender_info`` counts them."""
    from .recipes import Examples

    table = _table(wording)
    by_id = {c["call_id"]: c for c in calls}
    items, meta = [], []
    refused = 0
    for item, info in zip(examples, examples.meta, strict=True):
        call = by_id.get(info.get("call_id"))
        new = rerender(item, table, seed, call=call) if call is not None else None
        if new is None or check(item, new, call):
            refused += 1
            continue
        items.append(new)
        meta.append({**info, "wording": table.name})
    out = Examples(items, meta, f"{examples.recipe}@{table.name}", examples.logs_info)
    out.labels = examples.labels
    out.rerender_info = {"examples": len(examples), "said again": len(items), "refused": refused}
    return out


__all__ = ["VERDICTS", "check", "rerender", "rerender_examples", "say_turn"]
