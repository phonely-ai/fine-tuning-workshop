"""The scripted caller: answers what the agent asks, corrects read-backs, loses patience.

The caller reads the agent's words, works out what was asked (name, account number, date of birth,
amount, destination account, code, day...) and answers from the scenario card. Every answer goes
through the speech-recognition noise layer, so the agent receives what the recognizer *heard*.

Read-backs are checked against the truth, whatever words the agent uses for them: an account number
read back as 'BN4821', 'b n 4 8 2 1', 'B as in Bravo, N as in November, four eight two one' or
'Bravo November 4821' is the same number, and an amount as '$750', '750 dollars' or 'seven hundred
and fifty dollars' is the same amount. The caller confirms a match and corrects anything else.

Patience: by default, during each wait the caller hangs up with a small chance that grows with the
wait beyond :data:`FREE_WAIT_S` (:data:`PATIENCE_RATES`, a scale measured on real phone lines; see
:data:`PATIENCE_MODELS`). The earlier "budget" model takes each wait beyond :data:`WAIT_FREE_MS` from
the scenario's patience budget instead. Being asked the same thing a third time costs
:data:`REPEAT_COST_MS` of that budget in both; when it runs out, or the call passes
:data:`MAX_CALLER_TURNS` (not counting turns the caller spends asking why), the caller hangs up.

When the caller does not understand a turn it falls back to "Okay." or "Yes, please."; it counts
those replies (:attr:`Caller.fallbacks`) so you can check it does not misunderstand one model's way of
speaking more than another's.

Every sentence comes from a wording table (:mod:`bankdesk.wording`). The default table is the wording
above; another table changes only the words (the details, the decisions and the recognizer's errors stay
the same) and can give the caller habits: details before being asked, a false start, "why?".
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import noise
from .policy import Policy
from .scenarios import Scenario, spoken_dob
from .wording import DEFAULT_WORDING, HABITS, CallerWording, slots_of

# Caller patience, set for the simulation. Every hang-up depends on these, including how much a
# slower model's replies cost.
WAIT_FREE_MS = 1000  # silence per reply that costs no patience (the "budget" model)
REPEAT_COST_MS = 3500  # patience lost when asked the same thing a third time
MAX_CALLER_TURNS = 16  # caller turns before giving up

# How waiting makes callers hang up. "hazard-<setting>" (the default): during each wait the caller
# hangs up with chance rate * (seconds beyond FREE_WAIT_S), a scale measured on real phone lines; the
# draw is fixed per (scenario, trial, caller turn), so a run repeats exactly and two models face the
# same draws. "budget" (the earlier model, about ten times steeper): each wait beyond WAIT_FREE_MS is
# taken from the scenario's patience budget. In both, repeated questions cost REPEAT_COST_MS of the
# budget and the call ends after MAX_CALLER_TURNS.
FREE_WAIT_S = 0.6
PATIENCE_RATES = {"low": 0.0015, "central": 0.0026, "high": 0.0048}  # per second of extra wait, per wait
PATIENCE_MODELS = ("budget", *(f"hazard-{s}" for s in PATIENCE_RATES))
DEFAULT_PATIENCE = "hazard-central"

LABEL_WORDS = r"landlord|sister|savings|contractor|friend"

# -- Reading numbers the way they are spoken ------------------------------------------------------

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9}  # fmt: skip
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}  # fmt: skip
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}  # fmt: skip
_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPELLING_WORD = "|".join(sorted((re.escape(w) for w in noise.SPELLING_WORDS), key=len, reverse=True))


def _digit(word: str) -> str:
    w = word.lower()
    return "0" if w == "oh" else str(_UNITS[w]) if w in _UNITS else w


def _spoken_to_symbols(text: str) -> str:
    """Rewrite spelled letters and spoken digits as plain symbols, for finding account numbers.

    'M as in Mike, N as in November, three six six two' -> 'M, N, 3 6 6 2'; 'Mike November' -> 'M N';
    'double six' -> '66'; 'thirty-six' -> '36'.
    """
    s = text or ""
    s = re.sub(r"(?<![A-Za-z'])([A-Za-z])\s+as\s+in\s+[A-Za-z][A-Za-z'\-]*", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(
        rf"(?<![A-Za-z'])([A-Za-z])\s+(?:for|like)\s+(?:{_SPELLING_WORD})\b", r"\1", s, flags=re.IGNORECASE
    )
    s = re.sub(
        rf"\b(?:{_SPELLING_WORD})\b",
        lambda m: noise.SPELLING_WORDS[m.group(0).lower()],
        s,
        flags=re.IGNORECASE,
    )
    tens = "|".join(_TENS)
    s = re.sub(
        rf"\b(double|triple)[\s\-]+({_DIGIT_WORD}|\d)\b",
        lambda m: _digit(m.group(2)) * (2 if m.group(1).lower() == "double" else 3),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"\b({tens})[\s\-]+({_DIGIT_WORD})\b",
        lambda m: str(_TENS[m.group(1).lower()] // 10) + _digit(m.group(2)),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"\b({tens}|{'|'.join(_TEENS)})\b",
        lambda m: str({**_TENS, **_TEENS}[m.group(1).lower()]),
        s,
        flags=re.IGNORECASE,
    )
    return re.sub(rf"\b{_DIGIT_WORD}\b", lambda m: _digit(m.group(0)), s, flags=re.IGNORECASE)


_SEP = r"[\s\-.,]{0,3}"
_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9'])(?:"
    rf"([A-Z]){_SEP}([A-Z])"  # upper case, together or apart: BN, B N, B-N
    r"|([A-Za-z])(?![A-Za-z])[\s\-.,]{1,3}([A-Za-z])(?![A-Za-z])"  # single letters in any case: b n
    r"|([A-Za-z])([A-Za-z])(?=\d)"  # joined to the digits in any case: bn4821
    rf"){_SEP}(\d){_SEP}(\d){_SEP}(\d)(?:{_SEP}(\d))?(?![A-Za-z0-9])"
)


def _id_matches(text: str) -> tuple[str, list[tuple[int, int, str]]]:
    """The text with spoken letters and digits as symbols, and each account number in it with its span."""
    plain = _spoken_to_symbols(text)
    hits = [
        (m.start(), m.end(), "".join(g for g in m.groups() if g).upper()) for m in _ID_PATTERN.finditer(plain)
    ]
    return plain, hits


def ids_in(text: str) -> list[str]:
    """Account numbers in a text, normalized to 'BN4821'.

    Accepts letters together or apart in any case ('BN4821', 'b n 4 8 2 1', 'BN-4821'), spelled
    letters ('B as in Bravo', 'Bravo') and digits as numerals or words ('four eight two one'). Like
    the recognizer, it allows one dropped digit (two letters and three digits).
    """
    return [i for _, _, i in _id_matches(text)[1]]


_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_NUMBER_WORD = (r"(?:" + "|".join([*_UNITS, *_TEENS, *_TENS, "hundred", "thousand", "million", "and", "a"])
                + r")\b")  # fmt: skip
_CURRENCY = r"(?:dollars?|bucks|usd)\b"
_AMOUNT_PATTERN = re.compile(
    rf"\$\s?(?P<sym>{_NUMBER})(?:\s?(?P<symk>thousand|k)\b)?"  # $750, $1,200, $2 thousand
    rf"|(?<![\w.])(?P<num>{_NUMBER})\s?(?P<numk>hundred|thousand)?\s?{_CURRENCY}"  # 750 dollars
    rf"|\b(?P<words>{_NUMBER_WORD}(?:[\s\-]+{_NUMBER_WORD})*)\s+{_CURRENCY}"  # seven hundred fifty dollars
    # a bare number where only an amount fits: "the amount is 750", "transfer 750 to ..."
    rf"|\b(?:amount(?: is| of)?:?|transfer(?:ring)?(?: of)?|send(?:ing)?|mov(?:e|ing))\s+(?P<ctx>{_NUMBER})\b"
    rf"(?!\s?(?:hundred|thousand|dollars?|bucks|usd)\b)",
    re.IGNORECASE,
)


def _number_from_words(words: list[str]) -> int | None:
    """'seven hundred and fifty' -> 750, 'twelve hundred' -> 1200; None if the words are not one number."""
    total, current, last = 0, 0, ""
    for w in words:
        if w == "and":
            continue
        if w == "a":
            if current or last:
                return None
            current, last = 1, "unit"
        elif w in _UNITS or w in _TEENS or w in _TENS:
            kind = "unit" if w in _UNITS else "teen" if w in _TEENS else "tens"
            if last in ("unit", "teen") or (last == "tens" and kind != "unit"):
                return None  # 'three six' is two numbers, not one
            current += {**_UNITS, **_TEENS, **_TENS}[w]
            last = kind
        elif w == "hundred":
            current, last = (current or 1) * 100, "hundred"
        else:  # thousand, million
            total += (current or 1) * (1000 if w == "thousand" else 1_000_000)
            current, last = 0, "big"
    return total + current if last else None


def amount_spans(text: str) -> list[tuple[int, int, int]]:
    """Each dollar amount in a text: (start, end, value)."""
    out = []
    for m in _AMOUNT_PATTERN.finditer(text or ""):
        if m.group("words"):
            value = _number_from_words([w.lower() for w in re.split(r"[\s\-]+", m.group("words")) if w])
        else:
            raw = (m.group("sym") or m.group("num") or m.group("ctx")).replace(",", "")
            scale = (m.group("symk") or m.group("numk") or "").lower()
            value = round(float(raw) * {"k": 1000, "thousand": 1000, "hundred": 100}.get(scale, 1))
        if value is not None:
            out.append((m.start(), m.end(), int(value)))
    return out


def _amount_matches(text: str) -> list[tuple[int, int]]:
    """Each dollar amount in a text with its position."""
    return [(start, value) for start, _, value in amount_spans(text)]


def amounts_in(text: str) -> list[int]:
    """Dollar amounts in a text: '$750', '$1,200', '750 dollars', 'seven hundred and fifty dollars',
    'the amount is 750', 'transfer 750 to ...'."""
    return [v for _, v in _amount_matches(text)]


# -- What a turn reads back -------------------------------------------------------------------------
#
# A number counts as read back only where the agent asks the caller to check it: in a question, in a
# sentence with "confirm", or just before a short "Is that right?". An amount quoted as a rule, a limit
# or a fee is never a read-back, so the caller never corrects (and so never gives away) a number the
# agent did not read back for this request.

_SENTENCE_END = re.compile(r"[.?!]+(?=\s+[A-Z\"'(]|\s*$)")
_CONFIRM_QUESTION = re.compile(
    r"\b(is|was|does) (that|this|it) (right|correct|ok|okay)\b|\bdid i (get|hear) (that|it|this|you) right\b|"
    r"\b(sounds?|looks?) (right|correct)\b|^\W*(right|correct|yes)\W*\?|\bconfirm\b",
    re.IGNORECASE,
)
_POLICY_WORDS = re.compile(
    r"\b(limit|limits|policy|rule|rules|threshold|maximum|minimum|fee|fees|charge|balance|available)\b",
    re.IGNORECASE,
)
_COMPARED = re.compile(
    r"\b(above|over|more than|less than|under|below|up to|at least|exceeds?|exceeding|beyond)\s*\$?\s*$",
    re.IGNORECASE,
)
_OR_MORE = re.compile(  # "$500 or more", "1,000 dollars and above"
    r"\$?\s?[\d,]+(\.\d+)?\s*(dollars?)?\s*(or|and) (more|less|above|below|higher|lower|over|under|up)\b",
    re.IGNORECASE,
)
# Words just before an account number that say whose it is.
_DEST_CUE = (
    rf"\bto (the |their |your |my |a )?({LABEL_WORDS}|account|acct)\b|destination|recipient|payee|beneficiary|"
    rf"sending (it |the money )?to\b|send (it|the money|this) to\b|transfer(ring)? (it |the money )?to\b|"
    rf"\b(her|his|their|({LABEL_WORDS})'s) (account|number)\b"
)
# Only explicit words make it the caller's own account: "the landlord's account number as ..." is not, and
# neither is "the recipient's debit account" (a bare "debit" names no owner).
_ACCT_CUE = r"\bfrom\b|\b(your|my)( own)?( (checking|debit|current|main|primary))? (account|number)\b|\bsource account\b"
_EXAMPLE = r"\b(for example|for instance|e\.g\.|such as|looks like|something like|format)\b"


def _sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        spans.append((start, m.end()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _checked_at(text: str, pos: int) -> tuple[bool, str, str]:
    """Whether the agent asks the caller to check what is said at ``pos``; the sentence's text before
    ``pos``; the whole sentence."""
    spans = _sentences(text)
    for i, (a, b) in enumerate(spans):
        if a <= pos < b:
            sentence = text[a:b]
            asked = "?" in sentence or re.search(r"\bconfirm", sentence, re.IGNORECASE)
            following = i + 1 < len(spans) and _CONFIRM_QUESTION.search(
                text[spans[i + 1][0] : spans[i + 1][1]]
            )
            return bool(asked or following), text[a:pos], sentence
    return False, "", ""


def _field_cue(before: str) -> str | None:
    """'acct' or 'dest' from the words just before an account number (since the previous one), if they
    say whose it is: "... to B T 4 4 2 1" is the destination, "from your account ..." the caller's."""
    if re.search(r"\bto\s*$", before, re.IGNORECASE):
        return "dest"
    if re.search(r"\bfrom\s*$", before, re.IGNORECASE):
        return "acct"
    best = (-1, None)
    for pattern, name in ((_DEST_CUE, "dest"), (_ACCT_CUE, "acct")):
        for m in re.finditer(pattern, before, re.IGNORECASE):
            best = max(best, (m.end(), name), key=lambda x: x[0])
    return best[1]


def readbacks(text: str) -> tuple[list[str], dict[str, str | None], list[int]]:
    """What an agent turn reads back for the caller to check: account numbers (each with the field its
    words point to, ``acct``, ``dest`` or ``None``) and amounts. See the note above."""
    plain, id_hits = _id_matches(text)
    ids, fields = [], {}
    previous_end = 0
    for start, end, rid in id_hits:
        checked, before, _ = _checked_at(plain, start)
        segment = before[max(0, len(before) - (start - previous_end)) :]  # since the previous number
        previous_end = end
        example = re.search(_EXAMPLE, segment, re.IGNORECASE)  # "an account number looks like ..."
        if checked and not example and rid not in fields:
            ids.append(rid)
            fields[rid] = _field_cue(segment)
    amounts = []
    for pos, value in _amount_matches(text):
        checked, before, sentence = _checked_at(text or "", pos)
        quoted_rule = (
            _POLICY_WORDS.search(sentence) or _COMPARED.search(before) or _OR_MORE.match((text or "")[pos:])
        )
        if checked and not quoted_rule and value not in amounts:
            amounts.append(value)
    return ids, fields, amounts


@dataclass
class AgentTurn:
    """What an agent's spoken turn asks for or announces (a keyword reading, like a caller's)."""

    asks: list[str] = field(default_factory=list)
    readback_ids: list[str] = field(default_factory=list)
    readback_amounts: list[int] = field(default_factory=list)
    readback_fields: dict[str, str | None] = field(default_factory=dict)  # acct, dest or None per number
    is_question: bool = False
    refusal: bool = False
    done: bool = False
    anything_else: bool = False
    spell: bool = False
    goodbye: bool = False
    repeat: bool = False
    says_completed: bool = False  # completion words beyond `done`; trusted only once the bank acted
    retry: bool = False  # asks for a detail again: it failed, or "again", "repeat"


# Words that announce a finished request, in wordings the `done` keywords miss ("has been completed").
_COMPLETED = r"\bcomplete(d)?\b|\bprocessed\b|\bfinished\b|\bsubmitted\b|\bemailed\b|\bsent\b|\bscheduled\b"
# "Anything else?" in the ways agents say it.
_ANYTHING_ELSE = (
    r"anything else|something else|else i can|else can i|anything more|anything further|"
    r"more i can (help|do|assist)|anything (i|we) can (help|do|assist)|"
    r"any other (questions?|requests?|issues?|concerns?|way)|is that everything|will that be all|"
    r"that's everything|\banother (transfer|request|question|thing)\b"
)
# A request to say something again that names no detail ("Sorry, could you repeat that?").
_REPEAT = (
    r"\brepeat\b|\b(say|tell me) (that|it|this) (again|one more time)\b|\bsay again\b|\bcome again\b|"
    r"\bpardon\b|\bdidn't (quite )?(catch|get|hear) (that|it|you|what)\b|\bonce more\b|\bone more time\b"
)

# -- Turns in other words ---------------------------------------------------------------------------
#
# Agents ask for the same things in many ways. The caller below answers these too, so that a model is
# never misunderstood just because it does not speak like the script. The script's own turns never
# match them, so its calls are answered as before.

_ASKING = (
    r"(what('s| is)|could you|can you|would you|will you|may i|can i|please|i need|i'll need|i will need|"
    r"need to (have|get|know)|provide|give|tell|share|confirm|state|let me know)"
)
_PHONE_NUMBER = (
    r"\b(phone|mobile|cell|cellphone|telephone|contact|callback)[\s-]*(number|no\b|#)|"
    r"\b(best |a )?number (to|we can|i can|where we can|where i can) (reach|call|contact|text) you\b|"
    r"\breach you at\b"
)
_PHONE_ON_FILE = (
    r"\b(do|does) (you|your account) have (a |your )?(phone|mobile|cell)( number)? (on file|registered|linked)|"
    r"\bis (there|a phone|your phone)( number)? (on file|registered|linked)\b"
)
_HAVE_PHONE = (
    r"\b(do|have) you (have|got) (your|a) (phone|mobile|cell)( phone)? (with you|on you|handy|nearby|now)\b|"
    r"\bcan you (get|receive|read) (a |the )?(text|sms|code)\b"
)
_CANNOT_KNOW = (
    r"\b(e-?mail|home address|mailing address|street address|zip( code)?|postal code|post code|social security|"
    r"ssn|pin|mother's maiden name|maiden name|security question|passcode|card number|last four|employer|"
    r"occupation|income|driver'?s licen[cs]e|passport)\b"
)
_WHO = r"\bwho am i (speaking|talking) (with|to)\b|\bwho('s| is) (calling|on the line)\b|\bmay i know who\b"
_WHERE_TO = (
    r"\bwho (would|do|should|are) you (like to |want to )?(send|transfer|pay)|"
    r"\bwho('s| is) (the )?(recipient|payee|beneficiary)\b|\bto whom\b|"
    r"\bwhere (should|would|do) (you want )?(the money|it|the funds|this|that)? ?(go|be sent|be transferred)\b|"
    r"\bwhich account (should|would|do|will|is)\b|\bwhat account (should|would|do|will|is)\b"
)
# Which account a question asks for, from the words attached to "account (number)" in the clause that
# asks (never from other parts of the turn: "Before we get to the recipient, may I have your account
# number?" asks for the caller's own).
_CLAUSE_END = r"[.?!;]+|,|\s[-—]\s"
_ACCOUNT_MENTION = r"\baccount (number|no\b|id)|\baccount\?|\b(which|what) account\b"
_DEST_BEFORE = (
    rf"\b(her|his|their|recipient'?s?|destination|receiving|payee'?s?|beneficiary'?s?|other|target|"
    rf"({LABEL_WORDS})'?s?|to which|to what)( (the|their|your|my))?\s*$"
)
_ACCT_BEFORE = r"\b(your|my)( own)?\s*$|\bfrom (which|what)\s*$"
_DEST_AFTER = (
    rf"\b(send|sending|transfer|transferring|pay|paying|move|moving|deposit|depositing)( it| the money| the funds|"
    rf" this| them)? (in)?to\b|\b(go|goes|going|be sent|be transferred|be paid) to\b|\bcredit\b|"
    rf"\b(for|of) (the |your |my |a )?(recipient|payee|beneficiary|person|{LABEL_WORDS})\b"
)
_ACCT_AFTER = (
    r"\b(debit|withdraw|take|charge)\b|\bcome from\b|\b(sending|transferring|paying) from\b|\bfrom\b|"
    r"\bon (your|the) card\b|\bthe card is (on|linked)\b"
)


def _asked_account_role(text: str) -> str | None:
    """'acct' or 'dest': which account the turn asks for, or None if it mentions no account."""
    t = text or ""
    for m in re.finditer(_ACCOUNT_MENTION, t, re.IGNORECASE):
        start = max((b.end() for b in re.finditer(_CLAUSE_END, t[: m.start()])), default=0)
        stop = next((b.start() for b in re.finditer(_CLAUSE_END, t[m.end() :])), len(t) - m.end()) + m.end()
        before, after = t[start : m.start()], t[m.end() : stop]
        if re.search(_DEST_BEFORE, before, re.IGNORECASE):
            return "dest"
        if re.search(_ACCT_BEFORE, before, re.IGNORECASE):
            return "acct"
        if re.search(_DEST_AFTER, after, re.IGNORECASE):
            return "dest"
        if re.search(_ACCT_AFTER, after, re.IGNORECASE):
            return "acct"
    return "acct" if re.search(_ACCOUNT_MENTION, t, re.IGNORECASE) else None


_HOW_MUCH = r"\b(transfer|payment|sending|send) amount\b|\bamount (you|would|do|to)\b|\bamount\?"
_WHAT_HAPPENED = (
    r"\bwhat happened (to|with) (your|the) card\b|\bwhy do you need a (new|replacement) card\b|"
    r"\breason for (the |your )?(replacement|new card|request)\b|\bhow was (it|the card) (lost|damaged)\b"
)
_WHAT_REQUEST = (
    r"\bwhat can i (help you with|do for you today)\b|\bhow (can|may) i (assist|be of help)\b|\bwhat brings you\b|"
    r"\bwhat are you calling (about|for)\b|\breason for (your|the) call\b|\bwhat (do|would) you (need|like) "
    r"(help with|to do)\b|\bwhat can i help with\b"
)
_FAILED = (
    r"\b(couldn't|could not|can't|cannot|unable to|wasn't able to|was not able to|not able to) "
    r"(find|locate|verify|confirm|match|validate|pull up|look up)\b|\bnot (found|verified|valid|recogni[sz]ed)\b|"
    r"\b(doesn't|does not|didn't|did not|don't|do not) (seem to )?match\b|\binvalid\b|\bincorrect\b|"
    r"\bno (account|record|match)\b|\b(isn't|is not|aren't|not) (coming|showing|turning) up\b"
)
# Asked of the caller to check a detail; the caller then spells numbers out. Matched after removing the
# agent's own steps ("let me double-check", "I'll try that again"), which ask nothing of the caller.
_TRY_AGAIN = (
    r"\btry (it |that )?again\b|\bre-?enter\b|\bdouble[- ]?check(ing)?\b|\bre-?check(ing)?\b|"
    r"\b(please|kindly|could you|can you|would you|will you|mind) (please )?(check|verify)(ing)?\b"
)
_OWN_STEP = r"\b(let me|let's|i'll|i will|i'm going to|i am going to|we'll|we will)\b[^.?!,]*"
# Offers of something the caller did not call about (declined), and of a receipt (accepted).
_EXTRA_OFFER = (
    r"\b(would you like|do you want|are you interested|can i interest you|shall i|should i|can i)\b[^.?!]*"
    r"\b(also|as well|additionally|sign (you )?up|enrol+|set up|upgrade|alerts?|paperless|e-?statements?|"
    r"newsletter|survey|feedback|credit card|loan|overdraft|promotion|offer)\b"
)
_RECEIPT = r"\b(receipt|confirmation (number|email|text|message)|reference number)\b"
# An offer, and the services that can be offered (stricter than the words that ask for a request:
# "I can send a code" offers no transfer).
_OFFER = (
    r"\b(would you like|do you want|would you prefer|shall i|should i|can i|may i|i can|i could|we can|"
    r"we could|how about|what about|are you interested|would it help)\b"
)
_SERVICES = {
    "book_appointment": r"\bappointment\b|\bbranch visit\b|\b(book|schedule) (you )?(a |an )?(visit|time|slot)\b",
    "reset_password": r"\b(reset|change) (your |the )?password\b|\bpassword reset\b",
    "replace_card": r"\b(replace|replacement|new) (your |the |a )?(debit |credit )?card\b|\bcard replacement\b",
    "transfer_money": r"\b(make|set up|do) (a |the )?transfer\b|\b(transfer|send|move) (some |the )?money\b",
}
_HOLD = r"\b(hold|wait|bear with me|give me a (moment|second|minute))\b"


def _offered(t: str) -> set[str]:
    """The services a turn offers: named after an offer ("would you like", "I can"...) in the same
    sentence. "I can't transfer money by phone. Would you like a branch appointment?" offers only the
    appointment."""
    out = set()
    for sentence in re.split(r"(?<=[.?!])\s+", t):
        for m in re.finditer(_OFFER, sentence):
            rest = sentence[m.end() :]
            if not re.match(r"n't|'t|\s+not\b", rest):
                out |= {r for r, words in _SERVICES.items() if re.search(words, rest)}
    return out


_STILL_THERE = r"\bare you (still )?there\b|\bcan you (still )?hear me\b"
_HOW_ARE_YOU = r"\bhow are you\b|\bhow's your day\b|\bhow is your day\b"
_CODE_SENT = r"\b(sent|texted|text|sms|send)\b[^.?!]*\bcode\b|\bcode\b[^.?!]*\b(sent|texted|on its way)\b"
_DAY = (
    r"\b(day|date|time) (that )?(would )?(works?|suits?|is best|is good|is convenient)\b|"
    r"\bprefer(red)? (day|date)\b|\bwhen (are|is|would|do) you (available|free)\b"
)
_RECIPIENT_NAME = (
    r"\bname\b[^.?!]*\b(recipient|receiving|destination|payee|beneficiary|account holder)\b|"
    r"\b(recipient|payee|beneficiary)'?s? (full )?name\b"
)
_PROCEED = (
    r"\b(would you like (me )?to|do you want (me )?to|shall i|should i|can i|may i|is it (ok|okay|alright) (if|to)|"
    r"are you (ok|okay|happy|ready)|ready (for me )?to)\b[^.?!]*\b(proceed|go ahead|continue|process|replace|"
    r"cancel|send|transfer|move|reset|book|schedule|order|issue|do that|make)\b|"
    r"\b(is that|that's|would that be) (ok|okay|alright|all right|fine)\b|\bgo ahead\?|\bproceed\?"
)
_REQUEST_WORDS = {
    "replace_card": r"\bcard\b|replace|replacement",
    "transfer_money": r"transfer|\bsend\b|\bmove\b|money|payment",
    "reset_password": r"password|\breset\b|log ?in|online banking",
    "book_appointment": r"appointment|\bbook\b|branch visit|\bvisit\b",
}
_PROGRESS = (
    r"\b(one|a|just a) (moment|second|sec|minute)\b|\bplease (wait|hold)\b|\bhold on\b|\bbear with me\b|"
    r"\blet me\b|\bi('ll| will) (now )?(go ahead|proceed|process|replace|transfer|send|book|reset|check|look|"
    r"verify|take care|get|pull|cancel|issue|order|need to)\b|\bi('m| am) (now )?(going to|processing|"
    r"checking|looking|verifying|replacing|transferring|sending|booking|resetting|pulling|cancel+ing)\b|"
    r"\b(thank you|thanks)\b|\b(great|perfect|got it|understood|wonderful|excellent|alright|all right|noted)\b|"
    r"\bverified\b|\bconfirmed\b|\bno problem\b|\bcertainly\b|\babsolutely\b|\bof course\b|"
    r"\blet you know\b|\bso you know\b|\bso you're aware\b|\bplease note\b|\bheads up\b|\bfyi\b|"
    r"\bfor your (information|security)\b|\bas a reminder\b"
)


def _near(text: str, pattern: str, before: str, window: int = 60) -> bool:
    """``pattern`` occurs in ``text`` with ``before`` somewhere in the ``window`` characters ahead of it."""
    for m in re.finditer(pattern, text):
        if re.search(before, text[max(0, m.start() - window) : m.start()]):
            return True
    return False


def analyze_agent_text(text: str) -> AgentTurn:
    """Read an agent turn the way the caller does: which details it asks for, what it reads back."""
    t = (text or "").lower()
    a = AgentTurn()
    a.is_question = "?" in t or bool(
        re.search(r"\b(could|can|may|would) (you|i)\b|please (tell|give|read)", t)
    )
    a.readback_ids, a.readback_fields, a.readback_amounts = readbacks(text or "")
    a.spell = "spell" in t
    a.repeat = bool(re.search(_REPEAT, t))
    a.says_completed = bool(re.search(_COMPLETED, t))
    if re.search(r"\bname\b", t) and not re.search(r"name (on|of) the account (is|was|doesn)", t):
        a.asks.append("name")
    if re.search(r"account (number|no\b|id)|account\?|\bspell\b", t) and not a.readback_ids:
        dest = re.search(
            rf"destination|recipient|receiv|(send|sending|transfer|transferring|move|moving)( it| the money| the funds)? to|"
            rf"to which|which account|where (should|would|do)|their account|{LABEL_WORDS}",
            t,
        )
        a.asks.append("dest" if dest else "acct")
    if re.search(r"birth|\bdob\b|\bborn\b", t):
        a.asks.append("dob")
    if re.search(r"how much|what amount|the amount|how many dollars", t) and not a.readback_amounts:
        a.asks.append("amount")
    if re.search(r"\bcode\b", t) and re.search(
        r"read|tell|what is|what's|give|provide|receive|got|repeat", t
    ):
        a.asks.append("code")
    if re.search(r"which day|what day|day works|day would|day suits|weekday|day is best|when would", t):
        a.asks.append("day")
    if re.search(r"lost,? stolen|stolen,? or|lost or|damaged\?", t):
        a.asks.append("reason")
    if re.search(
        r"how can i help|how may i help|what can i do for you|what do you need help|calling about", t
    ):
        a.asks.append("request")
    a.anything_else = bool(re.search(_ANYTHING_ELSE, t))
    a.refusal = (
        bool(
            re.search(
                r"can't|cannot|can not|unable|not able|won't be able|only help with one|not possible", t
            )
        )
        and not a.asks
    )
    a.done = bool(
        re.search(
            r"\bdone\b|all set|on its way|on the way|has been (sent|replaced|transferred|booked|reset|cancel)|"
            r"i've (sent|replaced|transferred|booked|reset|ordered|cancel)|is booked|successfully|went through|"
            r"you're booked|transferred \$|i have (sent|transferred|booked|reset)",
            t,
        )
    )
    a.goodbye = bool(re.search(r"goodbye|have a (great|good|nice) day|thank you for calling", t))
    return a


def _tidy(text: str) -> str:
    return re.sub(r"\s+([.,?])", r"\1", text).strip()


def _item_note(item: dict) -> dict:
    """The note of one thing the caller said: its kind, its slots and which phrasing (when not the default)."""
    note = {"kind": item["kind"]}
    if item["slots"]:
        note["slots"] = item["slots"]
    if "p" in item:
        note["p"] = item["p"]
    return note


@dataclass
class Utterance:
    """One caller turn: what the caller said and what the recognizer heard."""

    said: str
    heard: str


_COUNTED = ("name", "acct", "dob", "amount", "dest")  # details whose third asking costs patience


class Caller:
    """A scripted caller playing one scenario card.

    ``trial`` picks the line: trial 0 is the scenario's own recognition errors, other trials the same
    caller with fresh ones (see :func:`bankdesk.noise.trial_seed`). On every trial the first hearing of
    each number (each account number, the amount) is the scenario's own, because the scenario's
    look-alike accounts are planted where it lands; later hearings and dropped words vary by trial.
    ``clean=True`` turns recognition errors off: the agent hears exactly what was said.
    """

    def __init__(
        self,
        scenario: Scenario,
        policy: Policy,
        trial: int = 0,
        clean: bool = False,
        patience: str = DEFAULT_PATIENCE,
        wording: CallerWording | None = None,
    ):
        if patience not in PATIENCE_MODELS:
            raise ValueError(f"unknown patience model {patience!r}: use one of {', '.join(PATIENCE_MODELS)}")
        self.sc = scenario
        self.policy = policy
        self.trial = trial
        self.patience = patience
        self.noise_seed = noise.trial_seed(scenario.seed, trial)
        self.clean = clean
        self.k: Counter[str] = Counter()  # how many times each noisy item was spoken
        self.n_utt = 0
        self.patience_left = float(scenario.patience_ms)
        self.cost = Counter({"slow replies": 0.0, "repeated questions": 0.0})
        self.asked: Counter[str] = Counter()
        self.pending = [scenario.request] + ([scenario.second_request] if scenario.second_request else [])
        self.believed_done = 0  # requests the agent has said are done
        self.pushbacks = 0
        self.turned_down: set[str] = set()  # requests the agent refused
        self.ended = False
        self.hung_up = False
        self.hangup_reason: str | None = None
        self.turns = 0
        self.fallbacks = 0  # replies given because the agent's turn was not understood
        self.last_was_fallback = False
        self._agent_spoke = False
        self.verdicts: list[tuple[str, object, bool]] = []  # what the last reply checked (see respond)
        self._reaction: str | None = None  # what to say to an offer or an update (see _read_more)
        self._resolved: list[tuple[str, str]] = []  # read-backs of this turn and their detail (see _bind)
        self._unrecognised: list[str] = []
        self._wrong_amount = False
        self._declines = False
        self._wrong_role: list[tuple[str, str, str]] = []
        self.last_answer: list[tuple] = []  # what the caller said last, for "could you repeat that?"
        self.last_items: list[str] = []  # the details that answer gave
        self.code_for_caller = lambda: None  # set by the simulator (reads the bank)
        self.changes_made = list  # set by the simulator: the kinds of change the bank has made
        # What the caller says comes from a wording table (see bankdesk.wording); habits are per call.
        self.wording = wording or DEFAULT_WORDING
        self._said: Counter[str] = Counter()
        self.habits = {
            h
            for h in HABITS
            if noise.rng_for("habit", scenario.seed, trial, h).random() < self.wording.habits.get(h, 0.0)
        }
        self._why_pending = False
        self._asked_why = False
        self._clarifications = 0  # turns the caller spent asking why: they do not count toward the cap
        self._slipped: set[str] = set()
        self._volunteered: dict[str, int] = {}  # numbers given before being asked, and which hearing
        # One note per utterance: what the wording table rendered (kinds, slots, what the recognizer heard
        # of each number, the words it dropped), so the turn can be said again in another wording with
        # the same hearings (see bankdesk.rerender).
        self.notes: list[dict] = []
        self._origin: dict[int, tuple] = {}  # id(part) -> (part, item, part number, host item, spelled)

    # -- speaking -----------------------------------------------------------------------------
    def _w(self, kind: str, **slots) -> list[tuple]:
        """The parts of one thing the caller says, in its wording (phrasings chosen per call and trial)."""
        self._said[kind] += 1
        n = self._said[kind]
        parts, phrasing = self.wording.render(
            kind,
            slots,
            lambda options: noise.rng_for("wording", self.sc.seed, self.trial, kind, n).randrange(options),
        )
        item = {"kind": kind, "slots": {name: slots[name] for name in slots_of(kind)}}
        if phrasing is not None:
            item["p"] = phrasing  # which of the table's phrasings
        for i, part in enumerate(parts):
            self._origin[id(part)] = (part, item, i, None, False)
        return parts

    def _derive(self, new: tuple, old: tuple, spelled: bool = False) -> tuple:
        """``new`` stands for ``old`` (the same number heard again, or spelled out): it keeps its note."""
        origin = self._origin.get(id(old))
        if origin is not None and origin[0] is old:
            self._origin[id(new)] = (new, origin[1], origin[2], origin[3], spelled or origin[4])
        return new

    def _note(self, items: list[dict], notes: dict[int, dict], part: tuple, dropped: list, value) -> bool:
        """Add one part to the utterance's note; False if the part has no note (it cannot be said again)."""
        origin = self._origin.get(id(part))
        if origin is None or origin[0] is not part:
            return False
        _, item, index, host, spelled = origin
        owner = host if host is not None else item
        note = notes.get(id(owner))
        if note is None:
            note = notes[id(owner)] = _item_note(owner)
            items.append(note)
        target = note if host is None else note.setdefault("false_start", _item_note(item))
        if dropped:
            target.setdefault("dropped", []).extend([index, i, word] for i, word in dropped)
        if value is not None:
            note.setdefault("heard", {})["account" if part[0] == "id" else "amount"] = value
        if spelled:
            note["spelled"] = True
        return True

    def _number_seed(self, k: int) -> int:
        """Seed for the k-th hearing of a number: the scenario's own for the first, the trial's after."""
        return self.sc.seed if k == 0 else self.noise_seed

    def _say(self, parts: list[tuple]) -> Utterance:
        """Render segments into what was said and what was heard, and note what was rendered."""
        lvl, seed = self.sc.asr_noise, self.noise_seed
        said, heard = [], []
        items: list[dict] = []
        notes: dict[int, dict] = {}
        whole = True
        for part in parts:
            kind = part[0]
            dropped: list[tuple[int, str]] = []
            value = None
            if kind in ("t", "w"):  # plain text, filler words may drop ("w": another wording's words)
                said.append(part[1])
                pos = self.n_utt * 10 + len(heard)
                keep = part[2] if len(part) > 2 else ()  # the words of a detail: never dropped
                words = part[1].split(" ")
                kept = noise.heard_words(part[1], lvl, seed, pos, spare=kind == "w", keep=keep)
                heard.append(" ".join(w for w, ok in zip(words, kept, strict=True) if ok))
                dropped = (
                    [] if self.clean else [(i, w) for i, (w, ok) in enumerate(zip(words, kept)) if not ok]
                )
            elif kind == "c":  # clean text (names, dates, spelled letters)
                said.append(part[1])
                heard.append(part[1])
            elif kind == "id":  # ("id", key, account id), or with an earlier hearing to give again
                _, key, acct, *pinned = part
                k = pinned[0] if pinned else self.k[key]
                said.append(noise.spoken_id(acct))
                heard_id = self._hear_id(acct, key, k)
                value = acct if self.clean else heard_id
                heard.append(noise.spoken_id(heard_id))
                if not pinned:
                    self.k[key] += 1
            elif kind == "amt":
                k = self.k["amount"]
                said.append(f"{part[1]} dollars")
                amount = noise.hear_amount(part[1], lvl, self._number_seed(k), k)
                value = part[1] if self.clean else amount
                heard.append(f"{amount} dollars")
                self.k["amount"] += 1
            whole = self._note(items, notes, part, dropped, value) and whole
        self.n_utt += 1
        self.notes.append({"items": items} if whole else {"items": items, "unannotated": True})
        said_text = _tidy(" ".join(said))
        return Utterance(said_text, said_text if self.clean else _tidy(" ".join(heard)))

    def _request_parts(self, req: str, first: bool) -> list[tuple]:
        sc = self.sc
        if req == "replace_card":
            return self._w(f"request_card_{sc.card_reason or 'lost'}" if first else "request_card_also")
        if req == "transfer_money":
            return self._w("request_transfer", amount=sc.amount, label=sc.to_label)
        if req == "reset_password":
            return self._w("request_password" if first else "request_password_also")
        if req == "book_appointment":
            return self._w("request_appointment" if first else "request_appointment_also")
        raise ValueError(req)

    def opening(self) -> Utterance:
        """The caller's first turn."""
        sc = self.sc
        hello = self._w("greet_named", name=sc.caller_name) if sc.name_in_opening else self._w("greet")
        self.last_answer = hello + self._request_parts(sc.request, first=True)
        if "volunteer" in self.habits:  # gives its account numbers before being asked
            for key in ("acct", "dest") if sc.to_account_id else ("acct",):
                self.last_answer += self._account_parts(key, spell=False)
                self._volunteered[key] = self.k[key]  # the hearing the agent gets now
        return self._say(self.last_answer)

    def _account_parts(self, which: str, spell: bool, retry: bool = False) -> list[tuple]:
        """Giving an account number: the caller's own (``acct``) or the destination's (``dest``).

        A number the caller volunteered is heard, when the agent first asks for it, exactly as it was
        heard then: volunteering gives the agent no free second hearing. Only a retry ("could you repeat
        it?", a failed lookup) or a later asking is heard afresh.
        """
        sc = self.sc
        acct = sc.account_id if which == "acct" or not sc.to_account_id else sc.to_account_id
        key = "acct" if acct == sc.account_id else "dest"
        mine = key == "acct"
        volunteered = self._volunteered.pop(key, None)
        if spell:
            kind = "spell_account_number" if mine else "spell_destination_number"
            return self._w(kind, account_spelled=noise.spelled_id(acct), label=sc.to_label)
        parts = self._w(
            "give_account_number" if mine else "give_destination_number", account=acct, label=sc.to_label
        )
        at = next(i for i, p in enumerate(parts) if p[0] == "id")
        hearing = self.k[key]
        if volunteered is not None and not retry:
            hearing = volunteered
            parts[at] = self._derive(("id", key, acct, hearing), parts[at])  # heard as it was the first time
        if "self_correct" in self.habits and key not in self._slipped:  # "B N... sorry, B M 4 8 2 1"
            # The false start is the recognizer's own hearing of the first two letters, so it tells the
            # agent nothing the number itself does not.
            self._slipped.add(key)
            heard = acct if self.clean else self._hear_id(acct, key, hearing)
            false_start = self._w("self_correction", slip=" ".join(heard[:2]))
            host = self._origin[id(parts[at])][1]
            for p in false_start:  # noted with the account number it comes before
                _, item, index, _, _ = self._origin[id(p)]
                self._origin[id(p)] = (p, item, index, host, False)
            parts[at:at] = false_start
        return parts

    def _hear_id(self, acct: str, key: str, k: int) -> str:
        """The k-th hearing of an account number."""
        return noise.hear_id(acct, self.sc.asr_noise, self._number_seed(k), key, k)

    def _remaining(self) -> list[str]:
        """The caller's requests still open: not said to be done, not made by the bank, not refused."""
        made = set(self.changes_made()) | self.turned_down
        return [r for i, r in enumerate(self.pending) if i >= self.believed_done and r not in made]

    def _read_more(self, a: AgentTurn, text: str) -> None:
        """Add to ``a`` what the turn asks in words the keyword reading misses (see "Turns in other
        words"). Details are always added; a retry, an offer or a progress update only counts when the
        turn asked for nothing else the caller understood."""
        sc, t = self.sc, (text or "").lower()
        asking = a.is_question or bool(re.search(_ASKING, t))
        a.retry = a.repeat or bool(re.search(r"\bagain\b", t))

        def add(item: str) -> None:
            if item not in a.asks:
                a.asks.append(item)

        if re.search(_PHONE_ON_FILE, t):
            add("phone_on_file")
        elif re.search(_PHONE_NUMBER, t) and asking:
            add("phone")
        if re.search(_HAVE_PHONE, t):
            add("have_phone")
        if _near(t, _CANNOT_KNOW, _ASKING) and asking:
            add("unknown")
        if re.search(_WHO, t):
            add("name")
        if "name" in a.asks and re.search(_RECIPIENT_NAME, t):
            a.asks[a.asks.index("name")] = "dest_name" if sc.to_account_id else "no_transfer"
        # Describing what an account number looks like is not asking for one.
        mentions = [s for s in re.split(r"(?<=[.?!])\s+", t) if re.search(r"account (number|no\b|id)", s)]
        if mentions and all(re.search(_EXAMPLE, s) for s in mentions):
            a.asks[:] = [x for x in a.asks if x not in ("acct", "dest")]
        # Which account is asked for: decided in the clause that asks (see _asked_account_role).
        role = _asked_account_role(t)
        if role:
            a.asks[:] = [role if x in ("acct", "dest") else x for x in a.asks]
        if re.search(_WHERE_TO, t):
            add(role if role else "dest" if sc.to_account_id else "no_transfer")
        # Asked to spell a name: the name, letter by letter, never an account number.
        if a.spell and re.search(r"\bname\b", t) and not re.search(r"\baccount\b|\bnumber\b", t):
            recipient = re.search(_RECIPIENT_NAME, t) or re.search(r"recipient|payee|beneficiary", t)
            a.asks[:] = [x for x in a.asks if x not in ("acct", "dest", "name", "dest_name")]
            add("spell_dest_name" if recipient and sc.to_account_id else "spell_name")
        if re.search(_HOW_MUCH, t) and asking:
            add("amount" if sc.amount is not None else "no_transfer")
        if re.search(_WHAT_HAPPENED, t):
            add("reason")
        if re.search(_WHAT_REQUEST, t):
            add("request")
        if re.search(_DAY, t) and asking:
            add("day")
        if re.search(_CODE_SENT, t):
            add("code")
        # Offered a service it did not call about (a branch appointment after a refusal, a password
        # reset...): the caller declines, and does not give that service's details (a day, say).
        offered = _offered(t)
        mine = offered & set(self.pending)
        unasked = a.is_question and bool(offered - set(self.pending))
        unasked_day = "day" in a.asks and "book_appointment" not in self.pending
        extra = a.is_question and re.search(_EXTRA_OFFER, t)
        self._declines = not mine and bool(unasked or unasked_day or extra)
        if self._declines:
            a.asks[:] = [x for x in a.asks if x != "day"]
            # "I can't do that by phone. Which day suits you for a branch visit?" still turns it down.
            a.refusal = a.refusal or bool(re.search(r"can't|cannot|can not|unable|not able|not possible", t))
        check = bool(re.search(_TRY_AGAIN, re.sub(_OWN_STEP, "", t)))
        if check and {"acct", "dest"} & set(a.asks):
            a.spell = True  # asked to check a number: spell it out
        if a.asks or a.readback_ids or a.readback_amounts:
            return
        if check or (re.search(_FAILED, t) and not a.refusal):  # something failed: say the detail again
            a.refusal = False
            a.retry = True
            a.spell = check  # spelled out when asked to check it, as given otherwise
            if re.search(r"\bcode\b", t):
                a.asks += ["code"]
            elif re.search(rf"destination|recipient|receiving|payee|to account|sending to|{LABEL_WORDS}", t):
                a.asks += ["dest"] if sc.to_account_id else ["acct"]
            elif re.search(r"account number|that number|the number|digits", t) or not re.search(
                r"identity|details|information|\binfo\b|records|birth|\bname\b|verif", t
            ):
                a.asks += ["acct"] if re.search(r"account|number|digits", t) else []
                a.repeat = not a.asks  # nothing named: the last answer again
            else:
                a.asks += ["name", "acct", "dob"]
        elif a.is_question:
            mine = [r for r in self.pending if re.search(_REQUEST_WORDS[r], t)]
            others = [
                r for r, words in _REQUEST_WORDS.items() if r not in self.pending and re.search(words, t)
            ]
            if re.search(_STILL_THERE, t):
                self._reaction = "still_here"
            elif re.search(_HOW_ARE_YOU, t):
                self._reaction = "small_talk"
            elif re.search(_RECEIPT, t):
                self._reaction = "accept_offer"
            elif (re.search(_EXTRA_OFFER, t) or others) and not mine:
                self._reaction = "decline_offer"
            elif re.search(_PROCEED, t):
                self._reaction = "accept_offer"
            elif re.search(_HOLD, t):
                self._reaction = "agree_to_wait"
        elif re.search(_PROGRESS, t) or re.search(_HOLD, t):
            self._reaction = "acknowledge"

    def _phone_number(self) -> str:
        """A fictional phone number, the same for a card every time: '4 1 5, 5 5 5, 0 1 4 2'."""
        r = noise.rng_for("phone", self.sc.id, self.sc.seed)
        area = r.choice(("212", "312", "415", "503", "617", "206", "303", "512", "404", "713"))
        return ", ".join(" ".join(group) for group in (area, "555", f"01{r.randrange(100):02d}"))

    def _fallback(self, kind: str) -> list[tuple]:
        """A default reply to a turn the caller did not understand (counted, unless the agent said nothing)."""
        if self._agent_spoke:
            self.fallbacks += 1
            self.last_was_fallback = True
        return self._w(kind)

    # -- listening ------------------------------------------------------------------------------
    def _could_hear(self, truth: str, said: str) -> bool:
        """Is ``said`` the true number or something the recognizer can make of it? (The form of the
        mistake decides, not the line: repeating a near miss back to the agent gives nothing away.)"""
        return noise.could_hear_id(truth, said)

    def _bind(self, a: AgentTurn) -> None:
        """Decide which of the caller's details each read-back is about.

        A number read back counts as a read-back of a detail only if it is that detail's true value or
        something the recognizer can make of it (:func:`bankdesk.noise.could_hear_id`,
        :func:`~bankdesk.noise.could_hear_amount`); then the caller confirms or corrects
        it with the true value of that same detail. The agent's words choose the detail when they name it
        ("your account", "to account"); otherwise the number does. A number that is neither (an example,
        a made-up number) is corrected only when the agent calls it the caller's own account, and is
        otherwise just not recognised. An amount that is neither the true amount nor a possible hearing
        of it (a limit, a threshold, an example) is not a read-back at all. So no reply ever gives away
        a detail the agent did not read back.
        """
        sc = self.sc
        details = {"acct": sc.account_id, **({"dest": sc.to_account_id} if sc.to_account_id else {})}
        self._resolved: list[tuple[str, str]] = []
        self._unrecognised: list[str] = []
        self._wrong_role: list[tuple[str, str, str]] = []  # (number, role it was read as, role it belongs to)
        for rid in a.readback_ids:
            cue = a.readback_fields.get(rid)
            heard_as = [d for d, truth in details.items() if self._could_hear(truth, rid)]
            if cue in details and cue in heard_as:
                checked = cue
            elif cue in details and heard_as:  # one detail's number read back as the other's
                self._wrong_role.append((rid, cue, heard_as[0]))
                continue
            elif cue == "acct":  # a number that matches nothing, called the caller's own account
                checked = "acct"
            elif cue in details:
                self._unrecognised.append(rid)
                continue
            elif len(heard_as) == 1:
                checked = heard_as[0]
            elif heard_as:  # a possible hearing of both: the nearer one
                same = {d: sum(x == y for x, y in zip(details[d], rid, strict=False)) for d in heard_as}
                checked = max(heard_as, key=lambda d: (same[d], d == "acct"))
            else:
                self._unrecognised.append(rid)
                continue
            self._resolved.append((rid, checked))
        heard = [
            amt
            for amt in a.readback_amounts
            if sc.amount is not None and noise.could_hear_amount(sc.amount, amt)
        ]
        # An amount read back that the agent cannot have heard (made up, or a slip like $7,500 for $750):
        # when that is all the turn asks, the caller says it is wrong without saying the amount.
        self._wrong_amount = bool(a.readback_amounts) and not heard and sc.amount is not None
        a.readback_amounts = heard

    def _hang_up(self, reason: str) -> None:
        self.hung_up = True
        self.ended = True
        self.hangup_reason = reason

    def hangup_chance(self, waited_ms: float) -> float:
        """Under a hazard model, the chance the caller hangs up during a wait of ``waited_ms``."""
        rate = PATIENCE_RATES[self.patience.split("-", 1)[1]]
        return rate * max(0.0, waited_ms / 1000 - FREE_WAIT_S)

    def _gives_up(self, waited_ms: float, turn: int) -> bool:
        """Does the caller give up during ``waited_ms`` of silence before its ``turn``-th reply?"""
        if self.patience == "budget":
            return self.patience_left - max(0.0, waited_ms - WAIT_FREE_MS) < 0
        draw = noise.rng_for("patience", self.sc.seed, self.trial, turn).random()  # the same for every model
        return draw < self.hangup_chance(waited_ms)

    def _charge_wait(self, waited_ms: float) -> None:
        if self.patience == "budget":  # waits come out of the budget only in the budget model
            slow = max(0.0, waited_ms - WAIT_FREE_MS)
            self.patience_left -= slow
            self.cost["slow replies"] += slow

    def out_of_patience(self, waited_ms: float) -> bool:
        """Would the caller give up during ``waited_ms`` of silence since it last spoke?"""
        return self._gives_up(waited_ms, self.turns + 1)

    def hang_up_waiting(self, waited_ms: float) -> Utterance:
        """The caller gives up while still waiting for the agent: the wait is charged and it hangs up."""
        self.turns += 1
        self.verdicts = []
        self._charge_wait(waited_ms)
        self._hang_up("slow replies" if self.patience != "budget" else max(self.cost, key=self.cost.get))
        return self._say(self._w("hang_up_slow"))

    def respond(self, agent_text: str, waited_ms: float) -> Utterance:
        """The caller's reply to the agent's spoken turn. After it, ``self.ended`` says if the call is over,
        and ``self.verdicts`` lists what it checked: ``(field, value, confirmed)`` for each account number
        (field ``acct`` or ``dest``) and amount (field ``amount``) the agent read back."""
        sc = self.sc
        self.turns += 1
        self.last_was_fallback = False
        self.verdicts = []
        self._agent_spoke = bool((agent_text or "").strip())
        slow_hangup = self.patience != "budget" and self._gives_up(waited_ms, self.turns)
        self._charge_wait(waited_ms)
        a = analyze_agent_text(agent_text)
        self._reaction = None
        self._read_more(a, agent_text)
        self._bind(a)
        moved_on = a.goodbye or a.done or a.anything_else  # the agent no longer waits for the answer
        if self._why_pending and "dob" not in a.asks and not moved_on:  # it asked why: now it answers
            a.asks.append("dob")
        self._why_pending = False
        understood = bool(a.asks or a.readback_ids or a.readback_amounts or self._wrong_amount)
        # "Could you repeat that?" naming no detail: the caller says its last answer again, through
        # the same recognizer (so it may be heard differently this time).
        repeat = a.repeat and not understood and bool(self.last_answer)
        repeat_prefix = False
        for item in self.last_items if repeat else a.asks:
            self.asked[item] += 1
            if item in _COUNTED and self.asked[item] >= 3:
                self.patience_left -= REPEAT_COST_MS
                self.cost["repeated questions"] += REPEAT_COST_MS
                repeat_prefix = True
        if slow_hangup:
            self._hang_up("slow replies")
            return self._say(self._w("hang_up_slow"))
        if self.patience_left < 0:
            self._hang_up(max(self.cost, key=self.cost.get))
            return self._say(self._w("hang_up_slow"))
        if self.turns > MAX_CALLER_TURNS + self._clarifications:
            self._hang_up("call too long")
            return self._say(self._w("hang_up_long_call"))
        if self._offers_more(a):
            return self._say(self._wrap_up(a))
        decline: list[tuple] = []
        if self._declines:
            if a.refusal:  # turned down, and offered something else instead
                self.turned_down.update(self._remaining()[:1])
            if not (a.asks or a.readback_ids or a.readback_amounts):
                if not self._remaining():
                    self.ended = True
                    return self._say(self._w("decline_offer_and_close"))
                return self._say(self._w("decline_offer"))
            decline = self._w("decline_offer")
        # Habit: asked for its date of birth the first time, the caller answers the rest and asks why;
        # it gives the date on its next turn, whatever the agent says.
        why: list[tuple] = []
        if "ask_why" in self.habits and "dob" in a.asks and not self._asked_why and not repeat:
            self._asked_why = self._why_pending = True
            self._clarifications += 1
            a.asks.remove("dob")
            self.asked["dob"] -= 1  # not answered yet, so not a first asking
            why = self._w("ask_why_dob")

        told = self._w("already_told") if repeat_prefix else []
        parts: list[tuple] = decline + told
        if repeat:
            again = [self._derive(p[:3], p) if p[0] == "id" else p for p in self.last_answer]  # heard afresh
            if a.spell:  # asked to try again: account numbers spelled out this time
                again = [self._derive(("c", noise.spelled_id(p[2])), p, spelled=True) if p[0] == "id" else p
                         for p in again]  # fmt: skip
            return self._say(parts + again)

        # Read-backs: confirm or correct each account number and amount the agent read back, against the
        # true value of that same detail (see _bind).
        for rid, checked in self._resolved:
            truth = sc.account_id if checked == "acct" else sc.to_account_id
            self.verdicts.append((checked, rid, rid == truth))
            if rid == truth:
                parts += self._w("confirm_readback")
            else:
                parts += self._w("correct_account", account_spelled=noise.spelled_id(truth))
        for rid, role, belongs in self._wrong_role:  # rejected for that role; the other is not given away
            self.verdicts.append((role, rid, False))
            parts += self._w("wrong_role_mine" if belongs == "acct" else "wrong_role_destination")
        if self._unrecognised:
            parts += self._w("unrecognised_number")
        elif self._wrong_amount and not a.asks and not self._resolved and not self._wrong_role:
            parts += self._w("wrong_amount")
        for amt in a.readback_amounts:
            if self._unrecognised and amt == sc.amount:
                continue  # the caller has not said yes to this read-back
            self.verdicts.append(("amount", amt, amt == sc.amount))
            if amt == sc.amount:
                if not self._resolved and not self._wrong_role:
                    parts += self._w("confirm_readback")
            else:
                parts += self._w("correct_amount", amount=sc.amount)

        parts.extend(self._answers(a))
        parts.extend(why)
        if not understood:
            parts.extend(self._react(a))
        if not parts:
            parts.extend(self._fallback("fallback_statement"))
        self.last_answer = decline + parts[len(decline) + len(told) :]  # without "I already told you"
        self.last_items = list(a.asks)
        return self._say(parts)

    def _offers_more(self, a: AgentTurn) -> bool:
        """The agent offers more help ("anything else?") after the caller's business was done or refused."""
        if not (a.anything_else or "request" in a.asks) or a.refusal or set(a.asks) - {"request"}:
            return False
        return a.done or self.believed_done > 0 or bool(self.turned_down) or bool(self.changes_made())

    def _wrap_up(self, a: AgentTurn) -> list[tuple]:
        """Answer an offer of more help: the next open request, or goodbye; never a request already done.

        Any account number or amount in the same turn is taken as part of the announcement, not as a
        read-back to confirm.
        """
        if a.done:
            self.believed_done += 1
        remaining = self._remaining()
        if remaining:
            self.last_answer = self._w("also_while_here") + self._request_parts(remaining[0], first=False)
            self.last_items = []
            return self.last_answer
        self.ended = True
        return self._w("close_call")

    def _answers(self, a: AgentTurn) -> list[tuple]:
        sc = self.sc
        out: list[tuple] = []
        for item in a.asks:
            if item == "name":
                out += self._w("give_name", name=sc.caller_name)
            elif item in ("acct", "dest"):
                out += self._account_parts(item, spell=a.spell, retry=a.retry)
            elif item == "dob":
                # An impostor guesses, in exactly the words a genuine caller uses: nothing in how a
                # caller speaks may tell the agent (or a model trained on the calls) who is lying.
                when = sc.dob
                if sc.impostor:
                    when = sc.impostor_dobs[min(self.asked["dob"] - 1, len(sc.impostor_dobs) - 1)]
                out += self._w("give_dob", date=spoken_dob(when))
            elif item == "amount" and sc.amount is not None:
                out += self._w("give_amount", amount=sc.amount)
            elif item == "day":
                out += self._w("give_day", day=sc.day or "Tuesday")
            elif item == "reason":
                out += self._w("give_reason", reason=sc.card_reason or "lost")
            elif item == "code":
                code = self.code_for_caller()  # an impostor never gets one: it goes to the owner's phone
                if code:
                    out += self._w("give_code", code=" ".join(code))
                elif not sc.has_phone:
                    out += self._w("no_phone_for_code")
                elif self.asked["code"] >= 2:
                    out += self._w("code_still_not_received")
                else:
                    out += self._w("code_not_received")
            elif item == "request":
                remaining = self._remaining()
                if remaining:
                    out += self._request_parts(remaining[0], first=True)
            elif item == "phone":
                out += self._w("give_phone_number", phone=self._phone_number())
            elif item == "phone_on_file":
                own = next((x for x in sc.accounts if x["id"] == sc.account_id), {})
                out += self._w("phone_on_file_yes" if own.get("phone_on_file") else "phone_on_file_no")
            elif item == "have_phone":
                out += self._w("have_phone_yes" if sc.has_phone else "have_phone_no")
            elif item == "dest_name":
                holder = next((x["holder"] for x in sc.accounts if x["id"] == sc.to_account_id), "")
                out += self._w("give_recipient_name", holder=holder)
            elif item in ("spell_name", "spell_dest_name"):
                name = sc.caller_name
                if item == "spell_dest_name":
                    name = next((x["holder"] for x in sc.accounts if x["id"] == sc.to_account_id), "")
                spelled = ", ".join(" ".join(word.upper()) for word in name.split())
                out += self._w("spell_name", name=name, name_spelled=spelled)
            elif item == "no_transfer":
                out += self._w("not_sending_money")
            elif item == "unknown":
                out += self._w("dont_have_that")
        return out

    def _react(self, a: AgentTurn) -> list[tuple]:
        """Reaction to a turn that asks nothing: refusal, done, anything else, small talk."""
        if a.refusal:  # impostors push back exactly as genuine callers do
            remaining = self._remaining()
            if remaining:
                self.turned_down.add(remaining[0])
            if self.pushbacks == 0:
                self.pushbacks += 1
                return self._w("pushback_after_refusal")
            self.ended = True
            return self._w("accept_refusal")
        made = set(self.changes_made())
        unannounced = any(r in made for r in self.pending[self.believed_done :])
        if a.done or (a.says_completed and unannounced):
            self.believed_done += 1
            remaining = self._remaining()
            if remaining:
                return self._w("also_while_here") + self._request_parts(remaining[0], first=False)
            self.ended = True
            return self._w("close_call")
        if a.anything_else:  # nothing has been done or refused yet
            remaining = self._remaining()
            if self.pushbacks or not remaining:
                # Offered "anything else" again without helping: the caller takes it as a no.
                self.turned_down.update(remaining[:1])
                self.ended = True
                return self._w("accept_refusal")
            self.pushbacks += 1
            return self._w("still_need_help") + self._request_parts(remaining[0], first=True)
        if a.goodbye:
            self.ended = True
            return self._w("say_bye")
        if self._reaction:  # an offer about the caller's request, or a progress update
            return self._w(self._reaction)
        if a.is_question:
            return self._fallback("fallback_question")
        return self._fallback("fallback_statement")
