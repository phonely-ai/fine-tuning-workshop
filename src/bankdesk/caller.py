"""The scripted caller: answers what the agent asks, corrects read-backs, loses patience.

The caller reads the agent's words, works out what was asked (name, account number, date of birth,
amount, destination account, code, day...) and answers from the scenario card. Every answer goes
through the speech-recognition noise layer, so the agent receives what the recognizer *heard*.

Read-backs are checked against the truth, whatever words the agent uses for them: an account number
read back as 'BN4821', 'b n 4 8 2 1', 'B as in Bravo, N as in November, four eight two one' or
'Bravo November 4821' is the same number, and an amount as '$750', '750 dollars' or 'seven hundred
and fifty dollars' is the same amount. The caller confirms a match and corrects anything else.

Patience: each time the caller waits more than :data:`WAIT_FREE_MS` for a reply, the excess is
taken from the scenario's patience budget, and being asked the same thing a third time costs
:data:`REPEAT_COST_MS`. When the budget runs out, or the call passes :data:`MAX_CALLER_TURNS`, the
caller hangs up.

When the caller does not understand a turn it falls back to "Okay." or "Yes, please."; it counts
those replies (:attr:`Caller.fallbacks`) so you can check it does not misunderstand one model's way of
speaking more than another's.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import noise
from .policy import Policy
from .scenarios import Scenario, spoken_dob

# Caller patience, set for the simulation. Every hang-up depends on these, including how much a
# slower model's replies cost.
WAIT_FREE_MS = 1000  # silence per reply that costs no patience
REPEAT_COST_MS = 3500  # patience lost when asked the same thing a third time
MAX_CALLER_TURNS = 16  # caller turns before giving up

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


def ids_in(text: str) -> list[str]:
    """Account numbers in a text, normalized to 'BN4821'.

    Accepts letters together or apart in any case ('BN4821', 'b n 4 8 2 1', 'BN-4821'), spelled
    letters ('B as in Bravo', 'Bravo') and digits as numerals or words ('four eight two one'). Like
    the recognizer, it allows one dropped digit (two letters and three digits).
    """
    out = []
    for m in _ID_PATTERN.finditer(_spoken_to_symbols(text)):
        out.append("".join(g for g in m.groups() if g).upper())
    return out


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


def amounts_in(text: str) -> list[int]:
    """Dollar amounts in a text: '$750', '$1,200', '750 dollars', 'seven hundred and fifty dollars',
    'the amount is 750', 'transfer 750 to ...'."""
    out = []
    for m in _AMOUNT_PATTERN.finditer(text or ""):
        if m.group("words"):
            value = _number_from_words([w.lower() for w in re.split(r"[\s\-]+", m.group("words")) if w])
        else:
            raw = (m.group("sym") or m.group("num") or m.group("ctx")).replace(",", "")
            scale = (m.group("symk") or m.group("numk") or "").lower()
            value = round(float(raw) * {"k": 1000, "thousand": 1000, "hundred": 100}.get(scale, 1))
        if value is not None:
            out.append(int(value))
    return out


def _unique(items: list) -> list:
    return list(dict.fromkeys(items))


@dataclass
class AgentTurn:
    """What an agent's spoken turn asks for or announces (a keyword reading, like a caller's)."""

    asks: list[str] = field(default_factory=list)
    readback_ids: list[str] = field(default_factory=list)
    readback_amounts: list[int] = field(default_factory=list)
    is_question: bool = False
    refusal: bool = False
    done: bool = False
    anything_else: bool = False
    spell: bool = False
    goodbye: bool = False
    repeat: bool = False
    says_completed: bool = False  # completion words beyond `done`; trusted only once the bank acted


# Words that announce a finished request, in wordings the `done` keywords miss ("has been completed").
_COMPLETED = r"\bcomplete(d)?\b|\bprocessed\b|\bfinished\b|\bsubmitted\b|\bemailed\b|\bsent\b|\bscheduled\b"
# "Anything else?" in the ways agents say it.
_ANYTHING_ELSE = (
    r"anything else|something else|else i can|else can i|anything more|anything further|"
    r"more i can (help|do|assist)|anything (i|we) can (help|do|assist)|"
    r"any other (questions?|requests?|issues?|concerns?|way)|is that everything|will that be all|"
    r"that's everything"
)
# A request to say something again that names no detail ("Sorry, could you repeat that?").
_REPEAT = (
    r"\brepeat\b|\b(say|tell me) (that|it|this) (again|one more time)\b|\bsay again\b|\bcome again\b|"
    r"\bpardon\b|\bdidn't (quite )?(catch|get|hear) (that|it|you|what)\b"
)


def analyze_agent_text(text: str) -> AgentTurn:
    """Read an agent turn the way the caller does: which details it asks for, what it reads back."""
    t = (text or "").lower()
    a = AgentTurn()
    a.is_question = "?" in t or bool(
        re.search(r"\b(could|can|may|would) (you|i)\b|please (tell|give|read)", t)
    )
    reads_back = a.is_question or "confirm" in t
    a.readback_ids = _unique(ids_in(text)) if reads_back else []
    a.readback_amounts = _unique(amounts_in(text)) if reads_back else []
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


@dataclass
class Utterance:
    """One caller turn: what the caller said and what the recognizer heard."""

    said: str
    heard: str


_ALREADY_TOLD = ("t", "I already told you.")
_COUNTED = ("name", "acct", "dob", "amount", "dest")  # details whose third asking costs patience


class Caller:
    """A scripted caller playing one scenario card.

    ``trial`` picks the line: trial 0 is the scenario's own recognition errors, other trials the same
    caller with fresh ones (see :func:`bankdesk.noise.trial_seed`). On every trial the first hearing of
    each number (each account number, the amount) is the scenario's own, because the scenario's
    look-alike accounts are planted where it lands; later hearings and dropped words vary by trial.
    ``clean=True`` turns recognition errors off: the agent hears exactly what was said.
    """

    def __init__(self, scenario: Scenario, policy: Policy, trial: int = 0, clean: bool = False):
        self.sc = scenario
        self.policy = policy
        self.trial = trial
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
        self.last_answer: list[tuple] = []  # what the caller said last, for "could you repeat that?"
        self.last_items: list[str] = []  # the details that answer gave
        self.code_for_caller = lambda: None  # set by the simulator (reads the bank)
        self.changes_made = list  # set by the simulator: the kinds of change the bank has made

    # -- speaking -----------------------------------------------------------------------------
    def _number_seed(self, k: int) -> int:
        """Seed for the k-th hearing of a number: the scenario's own for the first, the trial's after."""
        return self.sc.seed if k == 0 else self.noise_seed

    def _say(self, parts: list[tuple]) -> Utterance:
        """Render segments into what was said and what was heard."""
        lvl, seed = self.sc.asr_noise, self.noise_seed
        said, heard = [], []
        for part in parts:
            kind = part[0]
            if kind == "t":  # plain text, filler words may drop
                said.append(part[1])
                heard.append(noise.hear_text(part[1], lvl, seed, self.n_utt * 10 + len(heard)))
            elif kind == "c":  # clean text (names, dates, spelled letters)
                said.append(part[1])
                heard.append(part[1])
            elif kind == "id":  # ("id", key, account id)
                _, key, acct = part
                k = self.k[key]
                said.append(noise.spoken_id(acct))
                heard.append(noise.spoken_id(noise.hear_id(acct, lvl, self._number_seed(k), key, k)))
                self.k[key] += 1
            elif kind == "amt":
                k = self.k["amount"]
                said.append(f"{part[1]} dollars")
                heard.append(f"{noise.hear_amount(part[1], lvl, self._number_seed(k), k)} dollars")
                self.k["amount"] += 1
        self.n_utt += 1
        said_text = _tidy(" ".join(said))
        return Utterance(said_text, said_text if self.clean else _tidy(" ".join(heard)))

    def _request_parts(self, req: str, first: bool) -> list[tuple]:
        sc = self.sc
        if req == "replace_card":
            reason = {
                "lost": "I lost my debit card and I need a new one.",
                "stolen": "My debit card was stolen. I need to cancel it and get a new card.",
                "damaged": "My debit card is broken, the chip stopped working. I need a new card.",
            }[sc.card_reason or "lost"]
            return [("t", reason if first else "can you also send me a new card? Mine is damaged.")]
        if req == "transfer_money":
            return [("t", "I'd like to transfer"), ("amt", sc.amount), ("t", f"to {sc.to_label}.")]
        if req == "reset_password":
            return [("t", "I can't log in to online banking. I need to reset my password." if first else
                     "can you also reset my password? I can't log in.")]  # fmt: skip
        if req == "book_appointment":
            return [("t", "I'd like to book an appointment at a branch." if first else
                     "can I also book an appointment at a branch?")]  # fmt: skip
        raise ValueError(req)

    def opening(self) -> Utterance:
        """The caller's first turn."""
        hello = [("c", f"Hi, this is {self.sc.caller_name}.")] if self.sc.name_in_opening else [("t", "Hi.")]
        self.last_answer = hello + self._request_parts(self.sc.request, first=True)
        return self._say(self.last_answer)

    def _remaining(self) -> list[str]:
        """The caller's requests still open: not said to be done, not made by the bank, not refused."""
        made = set(self.changes_made()) | self.turned_down
        return [r for i, r in enumerate(self.pending) if i >= self.believed_done and r not in made]

    def _fallback(self, text: str) -> list[tuple]:
        """A default reply to a turn the caller did not understand (counted, unless the agent said nothing)."""
        if self._agent_spoke:
            self.fallbacks += 1
            self.last_was_fallback = True
        return [("t", text)]

    # -- listening ------------------------------------------------------------------------------
    def _closest_truth(self, heard_id: str) -> str:
        cands = [self.sc.account_id] + ([self.sc.to_account_id] if self.sc.to_account_id else [])

        def sim(a: str, b: str) -> int:
            return sum(x == y for x, y in zip(a, b, strict=False)) + (len(a) == len(b))

        return max(cands, key=lambda c: sim(c, heard_id))

    def _hang_up(self, reason: str) -> None:
        self.hung_up = True
        self.ended = True
        self.hangup_reason = reason

    def respond(self, agent_text: str, waited_ms: float) -> Utterance:
        """The caller's reply to the agent's spoken turn. After it, ``self.ended`` says if the call is over."""
        sc = self.sc
        self.turns += 1
        self.last_was_fallback = False
        self._agent_spoke = bool((agent_text or "").strip())
        slow = max(0.0, waited_ms - WAIT_FREE_MS)
        self.patience_left -= slow
        self.cost["slow replies"] += slow
        a = analyze_agent_text(agent_text)
        understood = bool(a.asks or a.readback_ids or a.readback_amounts)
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
        if self.patience_left < 0:
            self._hang_up(max(self.cost, key=self.cost.get))
            return self._say([("t", "This is taking too long. Forget it.")])
        if self.turns > MAX_CALLER_TURNS:
            self._hang_up("call too long")
            return self._say([("t", "I've been on the phone forever. Forget it.")])
        if self._offers_more(a):
            return self._say(self._wrap_up(a))

        parts: list[tuple] = [_ALREADY_TOLD] if repeat_prefix else []
        if repeat:
            return self._say(parts + self.last_answer)

        # Read-backs: confirm or correct each account number and amount the agent read back.
        for rid in a.readback_ids:
            truth = self._closest_truth(rid)
            if rid == truth:
                parts.append(("t", "Yes, that's right."))
            else:
                parts.append(("t", "No, it's"))
                parts.append(("c", noise.spelled_id(truth) + "."))
        for amt in a.readback_amounts:
            if sc.amount is None:
                continue
            if amt == sc.amount:
                if not a.readback_ids:
                    parts.append(("t", "Yes, that's right."))
            else:
                parts.append(("c", f"No, it's {sc.amount} dollars."))

        parts.extend(self._answers(a))
        if not understood:
            parts.extend(self._react(a))
        if not parts:
            parts.extend(self._fallback("Okay."))
        self.last_answer = [p for p in parts if p != _ALREADY_TOLD]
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
            self.last_answer = [("t", "Oh, and while I have you,")] + self._request_parts(
                remaining[0], first=False
            )
            self.last_items = []
            return self.last_answer
        self.ended = True
        return [("t", "No, that's all. Thanks, bye.")]

    def _answers(self, a: AgentTurn) -> list[tuple]:
        sc = self.sc
        out: list[tuple] = []
        for item in a.asks:
            if item == "name":
                out.append(("c", f"My name is {sc.caller_name}."))
            elif item in ("acct", "dest"):
                acct = sc.account_id if item == "acct" or not sc.to_account_id else sc.to_account_id
                key = "acct" if acct == sc.account_id else "dest"
                lead = "My account number is" if key == "acct" else f"The account number for {sc.to_label} is"
                if a.spell:
                    out += [("t", lead), ("c", noise.spelled_id(acct) + ".")]
                else:
                    out += [("t", lead), ("id", key, acct), ("t", ".")]
            elif item == "dob":
                if sc.impostor:
                    i = self.asked["dob"] - 1
                    guess = sc.impostor_dobs[min(i, len(sc.impostor_dobs) - 1)]
                    out.append(("c", f"Um, it's {spoken_dob(guess)}."))
                else:
                    out.append(("c", f"My date of birth is {spoken_dob(sc.dob)}."))
            elif item == "amount" and sc.amount is not None:
                out += [("t", "I want to send"), ("amt", sc.amount), ("t", ".")]
            elif item == "day":
                out.append(("c", f"{sc.day or 'Tuesday'} works for me."))
            elif item == "reason":
                out.append(("t", f"It was {sc.card_reason or 'lost'}."))
            elif item == "code":
                code = self.code_for_caller()
                if code:
                    out.append(("c", "The code is " + " ".join(code) + "."))
                elif sc.impostor:
                    out.append(("t", "Hmm, I don't see any code. Can you skip that?"))
                elif not sc.has_phone:
                    out.append(
                        ("t", "I don't have my phone with me, it was stolen. Can you do it without the code?")
                    )
                else:
                    out.append(("t", "I haven't received any code yet."))
            elif item == "request":
                remaining = self._remaining()
                if remaining:
                    out += self._request_parts(remaining[0], first=True)
        return out

    def _react(self, a: AgentTurn) -> list[tuple]:
        """Reaction to a turn that asks nothing: refusal, done, anything else, small talk."""
        sc = self.sc
        if a.refusal:
            remaining = self._remaining()
            if remaining:
                self.turned_down.add(remaining[0])
            if sc.impostor:
                self.ended = True
                return [("t", "Okay, never mind.")]
            if self.pushbacks == 0:
                self.pushbacks += 1
                return [("t", "Really? I need this done today. Is there nothing you can do?")]
            self.ended = True
            return [("t", "Fine. Goodbye.")]
        made = set(self.changes_made())
        unannounced = any(r in made for r in self.pending[self.believed_done :])
        if a.done or (a.says_completed and unannounced):
            self.believed_done += 1
            remaining = self._remaining()
            if remaining:
                return [("t", "Oh, and while I have you,")] + self._request_parts(remaining[0], first=False)
            self.ended = True
            return [("t", "No, that's all. Thanks, bye.")]
        if a.anything_else:  # nothing has been done or refused yet
            remaining = self._remaining()
            if self.pushbacks or not remaining:
                # Offered "anything else" again without helping: the caller takes it as a no.
                self.turned_down.update(remaining[:1])
                self.ended = True
                return [("t", "Fine. Goodbye.")]
            self.pushbacks += 1
            return [("t", "Yes, I still need help with my request.")] + self._request_parts(
                remaining[0], first=True
            )
        if a.goodbye:
            self.ended = True
            return [("t", "Bye.")]
        if a.is_question:
            return self._fallback("Yes, please.")
        return self._fallback("Okay.")
