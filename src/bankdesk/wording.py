"""Everything the scripted caller says, as one table of utterance kinds.

Each kind is one thing a caller can say (give its account number, confirm a read-back, decline an
offer...), with named slots for the details that change from call to call. The default table is the
wording the simulator has always used. An alternative table (a JSON file, see :func:`load`) gives other
phrasings of the same kinds, so a model can be tested on callers who do not speak like the ones it was
trained on: the details, the decisions and the recognizer's errors stay the same, only the words around
them change.

An utterance is a list of parts that the recognizer treats differently (see :mod:`bankdesk.caller`):
``t`` plain words (some may drop, never the few that carry the meaning), ``c`` heard exactly (names,
dates, spelled letters), ``id`` an account number (letters may be confused, a digit dropped) and ``amt``
an amount (it may lose its last digit; spoken as "750 dollars"). Default kinds keep their exact parts,
so the default wording and its noise do not change. An alternative phrasing is split into parts at its
slots: a slot keeps the part it has in the default (an account number stays an ``id`` part, a spelled
number stays ``c``), and its plain words become ``w`` parts: plain words whose yes, no and correction
words are never dropped, in any form (:data:`bankdesk.noise.SPARED_WORDS`), as the default's own are. In
every wording, the words of a slot value inside plain words (where the money goes, what happened to the
card) are never dropped either.

Alternative table format (JSON)::

    {"name": "alt-dev",
     "habits": {"volunteer": 0.3, "self_correct": 0.2, "ask_why": 0.2},
     "phrasings": {"give_dob": ["It's {date}.", "{date}, that's my birthday."], ...}}

Each phrasing must use each of the default's slots once, and no digits outside them, so it says the same
details and no others. Phrasings are chosen per call and trial. A kind left out keeps the default. Habits
are chances per call: ``volunteer`` gives the account numbers in the opening, ``self_correct`` starts an
account number wrong and corrects it ("B N... sorry, B M 4 8 2 1"), ``ask_why`` asks why the first time
it is asked for its date of birth and answers on the next turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import noise

# Slots: (what it holds, an example as it is spoken).
SLOTS = {
    "name": ("the caller's full name", "Ada Park"),
    "label": ("how the caller names where the money goes", "my sister"),
    "date": ("a date of birth", "January 2, 1980"),
    "day": ("a weekday", "Tuesday"),
    "reason": ("what happened to the card: lost, stolen or damaged", "lost"),
    "code": ("the one-time code, digit by digit", "4 8 1 2 0 9"),
    "phone": ("a phone number, digit by digit", "4 1 5, 5 5 5, 0 1 4 2"),
    "holder": ("the name on the destination account", "Lena Hale"),
    "name_spelled": ("a name, letter by letter", "A D A, P A R K"),
    "account": ("an account number, read out (the recognizer may mishear it)", "N N 3 6 6 2"),
    "account_spelled": (
        "an account number, spelled out (heard exactly)",
        "N as in November, N as in November, 3 6 6 2",
    ),
    "amount": ("an amount of dollars", "750"),
    "slip": ("the letters of a false start", "N M"),
}
EXAMPLE_SLOTS = {
    "account": "NN3662",
    "amount": 750,
    **{k: v[1] for k, v in SLOTS.items() if k not in ("account", "amount")},
}


@dataclass(frozen=True)
class Kind:
    """One thing the caller says: its default parts (part type, text with ``{slots}``) and when it is said."""

    parts: tuple[tuple[str, str], ...]
    note: str


def _k(note: str, *parts: tuple[str, str]) -> Kind:
    return Kind(tuple(parts), note)


T, C, W = "t", "c", "w"  # plain words, heard exactly, plain words of another wording (see above)

# The default wording: exactly what the scripted caller has always said, part for part.
DEFAULT: dict[str, Kind] = {
    # Opening and requests
    "greet_named": _k("first words, when the caller gives its name", (C, "Hi, this is {name}.")),
    "greet": _k("first words, when the caller does not give its name", (T, "Hi.")),
    "request_card_lost": _k("asks for a new card, lost", (T, "I lost my debit card and I need a new one.")),
    "request_card_stolen": _k(
        "asks for a new card, stolen",
        (T, "My debit card was stolen. I need to cancel it and get a new card."),
    ),
    "request_card_damaged": _k(
        "asks for a new card, damaged",
        (T, "My debit card is broken, the chip stopped working. I need a new card."),
    ),
    "request_card_also": _k(
        "adds a new card as a second request", (T, "can you also send me a new card? Mine is damaged.")
    ),
    "request_transfer": _k(
        "asks for a transfer", (T, "I'd like to transfer"), ("amt", "{amount}"), (T, "to {label}.")
    ),
    "request_password": _k(
        "asks for a password reset", (T, "I can't log in to online banking. I need to reset my password.")
    ),
    "request_password_also": _k(
        "adds a password reset as a second request", (T, "can you also reset my password? I can't log in.")
    ),
    "request_appointment": _k(
        "asks for a branch appointment", (T, "I'd like to book an appointment at a branch.")
    ),
    "request_appointment_also": _k(
        "adds an appointment as a second request", (T, "can I also book an appointment at a branch?")
    ),
    "also_while_here": _k("leads into a second request", (T, "Oh, and while I have you,")),
    "still_need_help": _k(
        "offered more help before anything was done: restates its request",
        (T, "Yes, I still need help with my request."),
    ),
    # Details, when asked
    "give_name": _k("asked for its name", (C, "My name is {name}.")),
    "give_account_number": _k(
        "asked for its account number", (T, "My account number is"), ("id:acct", "{account}"), (T, ".")
    ),
    "spell_account_number": _k(
        "asked to spell or check its account number", (T, "My account number is"), (C, "{account_spelled}.")
    ),
    "give_destination_number": _k(
        "asked for the account the money goes to",
        (T, "The account number for {label} is"),
        ("id:dest", "{account}"),
        (T, "."),
    ),
    "spell_destination_number": _k(
        "asked to spell or check the account the money goes to",
        (T, "The account number for {label} is"),
        (C, "{account_spelled}."),
    ),
    "self_correction": _k("habit: a false start before an account number", (C, "{slip}..."), (T, "sorry,")),
    "give_dob": _k(
        "asked for its date of birth (an impostor gives a wrong one)", (C, "My date of birth is {date}.")
    ),
    "ask_why_dob": _k(
        "habit: asked for its date of birth the first time", (T, "Why do you need my date of birth?")
    ),
    "give_amount": _k(
        "asked how much it wants to send", (T, "I want to send"), ("amt", "{amount}"), (T, ".")
    ),
    "give_day": _k("asked which day suits it", (C, "{day} works for me.")),
    "give_reason": _k("asked what happened to the card", (T, "It was {reason}.")),
    "give_code": _k("asked for the one-time code, which reached its phone", (C, "The code is {code}.")),
    "no_phone_for_code": _k(
        "asked for the code without its phone",
        (T, "I don't have my phone with me, it was stolen. Can you do it without the code?"),
    ),
    "code_not_received": _k(
        "asked for a code that has not reached it", (T, "I haven't received any code yet.")
    ),
    "code_still_not_received": _k(
        "asked again for a code that has not reached it",
        (T, "I still haven't received anything. Can you do it without the code?"),
    ),
    "give_phone_number": _k("asked for its phone number", (C, "My phone number is {phone}.")),
    "phone_on_file_yes": _k(
        "asked whether a phone is on file, and one is", (T, "Yes, my phone number is on file.")
    ),
    "phone_on_file_no": _k(
        "asked whether a phone is on file, and none is",
        (T, "No, I don't think there's a phone number on file."),
    ),
    "have_phone_yes": _k("asked whether it has its phone, and it does", (T, "Yes, I have my phone with me.")),
    "have_phone_no": _k(
        "asked whether it has its phone, and it does not", (T, "No, I don't have my phone with me.")
    ),
    "give_recipient_name": _k("asked for the name on the destination account", (C, "It's {holder}.")),
    "spell_name": _k("asked to spell a name", (C, "It's {name}: {name_spelled}.")),
    "not_sending_money": _k(
        "asked about a transfer it is not making", (T, "I'm not sending any money today.")
    ),
    "dont_have_that": _k("asked for something it does not know", (T, "Sorry, I don't have that.")),
    "already_told": _k(
        "asked the same detail a third time (before answering again)", (T, "I already told you.")
    ),
    # Read-backs
    "confirm_readback": _k("a read-back is right", (T, "Yes, that's right.")),
    "correct_account": _k("an account number read back wrong", (T, "No, it's"), (C, "{account_spelled}.")),
    "correct_amount": _k("an amount read back wrong (said clearly)", (C, "No, it's {amount} dollars.")),
    "wrong_role_mine": _k(
        "its own account number read back as the destination", (T, "No, that's my own account number.")
    ),
    "wrong_role_destination": _k(
        "the destination read back as its own account", (T, "No, that's the account I'm sending to.")
    ),
    "unrecognised_number": _k(
        "a number read back that is none of its numbers", (T, "Sorry, I don't recognise that number.")
    ),
    "wrong_amount": _k("an amount read back that it never said", (T, "No, that's not the amount.")),
    # Reactions
    "pushback_after_refusal": _k(
        "the first refusal", (T, "Really? I need this done today. Is there nothing you can do?")
    ),
    "accept_refusal": _k(
        "a refusal after pushing back, or more help offered twice for nothing", (T, "Fine. Goodbye.")
    ),
    "close_call": _k(
        "asked if there is anything else, with everything done", (T, "No, that's all. Thanks, bye.")
    ),
    "decline_offer_and_close": _k(
        "offered a service it did not ask for, with nothing else to do", (T, "No thanks, that's all.")
    ),
    "decline_offer": _k("offered a service or extra it did not ask for", (T, "No, thanks.")),
    "accept_offer": _k("offered to go ahead with its own request, or a receipt", (T, "Yes, please.")),
    "say_bye": _k("the agent says goodbye", (T, "Bye.")),
    "still_here": _k("asked if it is still there", (T, "Yes, I'm here.")),
    "small_talk": _k("asked how it is", (T, "I'm fine, thanks.")),
    "agree_to_wait": _k("asked to hold on", (T, "Sure.")),
    "acknowledge": _k("told something is being done", (T, "Okay, thanks.")),
    "hang_up_slow": _k(
        "gives up waiting, or after too many repeated questions", (T, "This is taking too long. Forget it.")
    ),
    "hang_up_long_call": _k(
        "the call has gone on too long", (T, "I've been on the phone forever. Forget it.")
    ),
    "fallback_question": _k("a question it did not understand (counted as a fallback)", (T, "Yes, please.")),
    "fallback_statement": _k("a statement it did not understand, or silence", (T, "Okay.")),
}

_SLOT = re.compile(r"\{(\w+)\}")
DEFAULT_TEXT = {
    kind: re.sub(r"\s+([.,?])", r"\1", " ".join(t for _, t in spec.parts)).strip()
    for kind, spec in DEFAULT.items()
}


def _slot_parts(kind: str) -> dict[str, str]:
    """For each slot of a kind, the part type it has in the default ('id:acct', 'amt', 't' or 'c')."""
    out: dict[str, str] = {}
    for ptype, text in DEFAULT[kind].parts:
        for name in _SLOT.findall(text):
            out.setdefault(name, ptype)
    return out


def _literal_type(kind: str) -> str:
    """How the words around the slots are heard: plain if any default text part is plain, else exactly."""
    return T if any(ptype == T for ptype, _ in DEFAULT[kind].parts) else C


def _segment(ptype: str, slots: dict) -> tuple:
    if ptype.startswith("id:"):
        return ("id", ptype[3:], slots["account"])
    return ("amt", slots["amount"])


def _fill(template: str, slots: dict) -> tuple[str, list[tuple[int, int]]]:
    """A template with its slots filled in, and where each slot's value sits in the text."""
    out, spans, pos = "", [], 0
    for m in _SLOT.finditer(template):
        out += template[pos : m.start()]
        value = str(slots[m.group(1)])
        spans.append((len(out), len(out) + len(value)))
        out += value
        pos = m.end()
    return out + template[pos:], spans


def _plain(ptype: str, text: str, spans: list[tuple[int, int]]) -> tuple:
    """A part of plain words. The words of slot values in it ("my savings account", "stolen") are listed
    by position, and the recognizer never drops them: dropping a word may lose a filler, never a detail."""
    keep, start = [], 0
    for i, word in enumerate(text.split(" ")):
        end = start + len(word)
        if any(a < end and start < b for a, b in spans):
            keep.append(i)
        start = end + 1
    return (ptype, text, tuple(keep)) if keep else (ptype, text)


def _default_parts(kind: str, slots: dict) -> list[tuple]:
    out = []
    for ptype, text in DEFAULT[kind].parts:
        if ptype == T:
            out.append(_plain(T, *_fill(text, slots)))
        elif ptype == C:
            out.append((C, text.format(**slots)))
        else:
            out.append(_segment(ptype, slots))
    return out


def _phrasing_parts(kind: str, text: str, slots: dict) -> list[tuple]:
    """An alternative phrasing as parts: each slot keeps its default part type (plain words become W)."""
    types = {name: W if ptype == T else ptype for name, ptype in _slot_parts(kind).items()}
    plain = W if _literal_type(kind) == T else C
    out: list[tuple] = []
    buf, spans, pos = "", [], 0

    def flush() -> None:
        nonlocal buf, spans
        words = buf.strip()
        if words:
            shift = len(buf) - len(buf.lstrip())
            out.append(
                _plain(plain, words, [(a - shift, b - shift) for a, b in spans])
                if plain == W
                else (plain, words)
            )
        buf, spans = "", []

    for m in _SLOT.finditer(text):
        buf += text[pos : m.start()]
        pos = m.end()
        ptype, value = types[m.group(1)], str(slots[m.group(1)])
        if ptype in (W, C) and ptype == plain:
            if ptype == W:
                spans.append((len(buf), len(buf) + len(value)))
            buf += value
            continue
        flush()
        out.append((ptype, value) if ptype in (W, C) else _segment(ptype, slots))
    buf += text[pos:]
    flush()
    return out


@dataclass(frozen=True)
class CallerWording:
    """A wording table: phrasings for some kinds (the rest keep the default) and the caller's habits."""

    name: str = "default"
    phrasings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    habits: dict[str, float] = field(default_factory=dict)

    def parts(self, kind: str, slots: dict, pick: Callable[[int], int]) -> list[tuple]:
        """The parts of one utterance; ``pick(n)`` chooses among n phrasings (deterministically)."""
        return self.render(kind, slots, pick)[0]

    def render(self, kind: str, slots: dict, pick: Callable[[int], int]) -> tuple[list[tuple], int | None]:
        """:meth:`parts`, and which phrasing was used (``None``: the default wording)."""
        if kind not in DEFAULT:
            raise KeyError(f"unknown utterance kind {kind!r}")
        options = self.phrasings.get(kind)
        if not options:
            return _default_parts(kind, slots), None
        n = pick(len(options))
        return _phrasing_parts(kind, options[n], slots), n

    def __hash__(self) -> int:
        return hash(self.name)


DEFAULT_WORDING = CallerWording()
HABITS = ("volunteer", "self_correct", "ask_why")


def _check(kind: str, text: str) -> None:
    """An alternative phrasing must say the same details as the default: each of its slots exactly once,
    and no other number (a digit outside the slots would be a detail the default caller never gives)."""
    types = _slot_parts(kind)
    used = _SLOT.findall(text)
    if not text.strip():
        raise ValueError(f"{kind}: a phrasing cannot be empty")
    if sorted(used) != sorted(types):
        raise ValueError(
            f"{kind}: {text!r} must use each of the slots {sorted(types)} once, not {sorted(used)}"
        )
    if re.search(r"[\d$]", _SLOT.sub("", text)):
        raise ValueError(f"{kind}: {text!r}: numbers belong in the slots only")
    if types.get("amount") == "amt" and re.search(r"\{amount\}\s*(dollars?|bucks)", text):
        raise ValueError(f"{kind}: {text!r}: the amount is already said as '750 dollars'")


def from_dict(d: dict, name: str = "custom") -> CallerWording:
    """A wording table from its JSON form, checked (see :func:`_check`)."""
    phrasings: dict[str, tuple[str, ...]] = {}
    for kind, options in (d.get("phrasings") or {}).items():
        if kind not in DEFAULT:
            raise ValueError(f"unknown utterance kind {kind!r}")
        options = (options,) if isinstance(options, str) else tuple(options)
        for text in options:
            _check(kind, text)
        if options:
            phrasings[kind] = options
    habits = {k: float(v) for k, v in (d.get("habits") or {}).items()}
    unknown = set(habits) - set(HABITS)
    if unknown:
        raise ValueError(f"unknown habits {sorted(unknown)}: use {', '.join(HABITS)}")
    return CallerWording(d.get("name") or name, phrasings, habits)


def slots_of(kind: str) -> list[str]:
    """The slots a kind's sentences fill in, in order."""
    return list(_slot_parts(kind))


def merge(tables: Iterable[CallerWording], name: str | None = None) -> CallerWording:
    """One table from several (say, two authors' phrasings for a training mix): every phrasing of every
    table, each equally likely, with the default wording standing in for a table that has none for a kind;
    a habit's chance is its mean over the tables."""
    tables = list(tables)
    if not tables:
        raise ValueError("merge needs at least one wording table")
    phrasings: dict[str, tuple[str, ...]] = {}
    for kind in DEFAULT:
        if not any(kind in t.phrasings for t in tables):
            continue  # nobody rephrased it: the default
        options: list[str] = []
        for t in tables:
            for text in t.phrasings.get(kind) or (DEFAULT_TEXT[kind],):
                if text not in options:
                    options.append(text)
        phrasings[kind] = tuple(options)
    habits = {h: sum(t.habits.get(h, 0.0) for t in tables) / len(tables) for h in HABITS}
    return CallerWording(
        name or "+".join(t.name for t in tables), phrasings, {h: v for h, v in habits.items() if v}
    )


@lru_cache(maxsize=16)
def load(name_or_path: str) -> CallerWording:
    """A wording table by name (``caller_wording_<name>.json`` next to the logged calls), by path, or
    several joined by ``+`` (``"alt-dev+alt-locked"``), merged (:func:`merge`). ``"default"`` is the
    default wording."""
    from .data import REPO_DATA, data_dir

    if "+" in name_or_path:
        return merge([load(part) for part in name_or_path.split("+")], name=name_or_path)
    if name_or_path == "default":
        return DEFAULT_WORDING
    path = Path(name_or_path)
    if path.suffix != ".json":
        file = f"caller_wording_{name_or_path}.json"
        folders = [f for f in (data_dir(), REPO_DATA) if f is not None]
        path = next((f / file for f in folders if (f / file).exists()), folders[0] / file)
    return from_dict(
        json.loads(path.read_text(encoding="utf-8")), name=path.stem.removeprefix("caller_wording_")
    )


def _spoken(parts: list[tuple]) -> str:
    words = []
    for p in parts:
        words.append(noise.spoken_id(p[2]) if p[0] == "id" else f"{p[1]} dollars" if p[0] == "amt" else p[1])
    return re.sub(r"\s+([.,?])", r"\1", " ".join(words)).strip()


def inventory() -> list[dict]:
    """Every kind with its slots, its default text, an example with the slots filled, and when it is said."""
    out = []
    for kind, spec in DEFAULT.items():
        default = DEFAULT_TEXT[kind]
        types = _slot_parts(kind)
        example = _spoken(_default_parts(kind, EXAMPLE_SLOTS))
        out.append({
            "kind": kind,
            "slots": {s: SLOTS[s][0] + (" (said as '750 dollars')" if t == "amt" else "") for s, t in types.items()},
            "default": default,
            "example": example,
            "note": spec.note,
            "sentences": len(re.findall(r"[.?!](?:\s|$)", default)) or 1,
        })  # fmt: skip
    return out


INVENTORY_FILE = "caller_wording_inventory.json"


def write_inventory(path: Path | None = None) -> Path:
    """Write :func:`inventory` as JSON (default: ``content/data/caller_wording_inventory.json``)."""
    from .data import REPO_DATA

    path = path or REPO_DATA / INVENTORY_FILE
    rows = inventory()
    doc = {
        "about": (
            "Every sentence the scripted caller says, by kind. To write other phrasings of a kind: use each "
            "of its {slots} exactly once, add no numbers or other details, and keep the meaning (the same "
            "answer, the same yes or no). Several phrasings per kind are welcome; one is chosen per call. "
            "Where a slot note says '750 dollars', the word 'dollars' is already said. 'account' is read out "
            "as 'N N 3 6 6 2'. See bankdesk.wording for the table format and the caller habits."
        ),
        "kinds": len(rows),
        "default_sentences": sum(r["sentences"] for r in rows),
        "inventory": rows,
    }
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_inventory())
