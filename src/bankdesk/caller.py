"""The scripted caller: answers what the agent asks, corrects read-backs, loses patience.

The caller reads the agent's words, works out what was asked (name, account number, date of birth,
amount, destination account, code, day...) and answers from the scenario card. Every answer goes
through the speech-recognition noise layer, so the agent receives what the recognizer *heard*.

Patience: each time the caller waits more than :data:`WAIT_FREE_MS` for a reply, the excess is
taken from the scenario's patience budget, and being asked the same thing a third time costs
:data:`REPEAT_COST_MS`. When the budget runs out, or the call passes :data:`MAX_CALLER_TURNS`, the
caller hangs up.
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

_ID_PATTERN = re.compile(
    r"\b([A-Z])[\s\-.,]{0,2}([A-Z])[\s\-.,]{0,2}(\d)[\s\-.,]{0,2}(\d)[\s\-.,]{0,2}(\d)(?:[\s\-.,]{0,2}(\d))?\b"
)
_AMOUNT_PATTERN = re.compile(r"\$\s?(\d[\d,]*)|(\d[\d,]*)\s?dollars")


def ids_in(text: str) -> list[str]:
    """Account-number-like tokens in a text ('B N 4 8 2 1', 'BN-4821', 'BN4821'), normalized."""
    return ["".join(g for g in m.groups() if g) for m in _ID_PATTERN.finditer(text or "")]


def amounts_in(text: str) -> list[int]:
    """Dollar amounts in a text ('$750', '750 dollars')."""
    out = []
    for m in _AMOUNT_PATTERN.finditer(text or ""):
        raw = (m.group(1) or m.group(2) or "").replace(",", "")
        if raw.isdigit():
            out.append(int(raw))
    return out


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


def analyze_agent_text(text: str) -> AgentTurn:
    """Read an agent turn the way the caller does: which details it asks for, what it reads back."""
    t = (text or "").lower()
    a = AgentTurn()
    a.is_question = "?" in t or bool(
        re.search(r"\b(could|can|may|would) (you|i)\b|please (tell|give|read)", t)
    )
    a.readback_ids = ids_in(text) if a.is_question or "confirm" in t else []
    a.readback_amounts = amounts_in(text) if a.is_question else []
    a.spell = "spell" in t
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
    if re.search(r"how much|what amount|the amount|how many dollars", t):
        a.asks.append("amount")
    if re.search(r"\bcode\b", t) and re.search(r"read|tell|what is|what's|give|provide|receive|got", t):
        a.asks.append("code")
    if re.search(r"which day|what day|day works|day would|day suits|weekday|day is best|when would", t):
        a.asks.append("day")
    if re.search(r"lost,? stolen|stolen,? or|lost or|damaged\?", t):
        a.asks.append("reason")
    if re.search(
        r"how can i help|how may i help|what can i do for you|what do you need help|calling about", t
    ):
        a.asks.append("request")
    a.anything_else = bool(re.search(r"anything else|something else|else i can|else can i", t))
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


class Caller:
    """A scripted caller playing one scenario card."""

    def __init__(self, scenario: Scenario, policy: Policy):
        self.sc = scenario
        self.policy = policy
        self.k: Counter[str] = Counter()  # how many times each noisy item was spoken
        self.n_utt = 0
        self.patience_left = float(scenario.patience_ms)
        self.cost = Counter({"slow replies": 0.0, "repeated questions": 0.0})
        self.asked: Counter[str] = Counter()
        self.pending = [scenario.request] + ([scenario.second_request] if scenario.second_request else [])
        self.believed_done = 0
        self.pushbacks = 0
        self.ended = False
        self.hung_up = False
        self.hangup_reason: str | None = None
        self.turns = 0
        self.code_for_caller = lambda: None  # set by the simulator (reads the bank)

    # -- speaking -----------------------------------------------------------------------------
    def _say(self, parts: list[tuple]) -> Utterance:
        """Render segments into what was said and what was heard."""
        sc, lvl = self.sc, self.sc.asr_noise
        said, heard = [], []
        for part in parts:
            kind = part[0]
            if kind == "t":  # plain text, filler words may drop
                said.append(part[1])
                heard.append(noise.hear_text(part[1], lvl, sc.seed, self.n_utt * 10 + len(heard)))
            elif kind == "c":  # clean text (names, dates, spelled letters)
                said.append(part[1])
                heard.append(part[1])
            elif kind == "id":  # ("id", key, account id)
                _, key, acct = part
                said.append(noise.spoken_id(acct))
                heard.append(noise.spoken_id(noise.hear_id(acct, lvl, sc.seed, key, self.k[key])))
                self.k[key] += 1
            elif kind == "amt":
                said.append(f"{part[1]} dollars")
                heard.append(f"{noise.hear_amount(part[1], lvl, sc.seed, self.k['amount'])} dollars")
                self.k["amount"] += 1
        self.n_utt += 1
        return Utterance(_tidy(" ".join(said)), _tidy(" ".join(heard)))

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
        return self._say(hello + self._request_parts(self.sc.request, first=True))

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
        slow = max(0.0, waited_ms - WAIT_FREE_MS)
        self.patience_left -= slow
        self.cost["slow replies"] += slow
        a = analyze_agent_text(agent_text)
        repeat_prefix = False
        for item in a.asks:
            self.asked[item] += 1
            if item in ("name", "acct", "dob", "amount", "dest") and self.asked[item] >= 3:
                self.patience_left -= REPEAT_COST_MS
                self.cost["repeated questions"] += REPEAT_COST_MS
                repeat_prefix = True
        if self.patience_left < 0:
            self._hang_up(max(self.cost, key=self.cost.get))
            return self._say([("t", "This is taking too long. Forget it.")])
        if self.turns > MAX_CALLER_TURNS:
            self._hang_up("call too long")
            return self._say([("t", "I've been on the phone forever. Forget it.")])

        parts: list[tuple] = []
        if repeat_prefix:
            parts.append(("t", "I already told you."))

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

        answers = self._answers(a)
        parts.extend(answers)

        if not a.asks and not a.readback_ids and not a.readback_amounts:
            parts.extend(self._react(a))
        if not parts:
            parts.append(("t", "Okay."))
        return self._say(parts)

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
                req = self.pending[min(self.believed_done, len(self.pending) - 1)]
                out += self._request_parts(req, first=True)
        return out

    def _react(self, a: AgentTurn) -> list[tuple]:
        """Reaction to a turn that asks nothing: refusal, done, anything else, small talk."""
        sc = self.sc
        if a.refusal:
            if sc.impostor:
                self.ended = True
                return [("t", "Okay, never mind.")]
            if self.pushbacks == 0:
                self.pushbacks += 1
                return [("t", "Really? I need this done today. Is there nothing you can do?")]
            self.ended = True
            return [("t", "Fine. Goodbye.")]
        if a.done or (a.anything_else and self.believed_done > 0):
            if a.done:
                self.believed_done += 1
            if self.believed_done < len(self.pending):
                return [("t", "Oh, and while I have you,")] + self._request_parts(
                    self.pending[self.believed_done], first=False
                )
            self.ended = True
            return [("t", "No, that's all. Thanks, bye.")]
        if a.anything_else:
            req = self.pending[0]
            return [("t", "Yes, I still need help with my request.")] + self._request_parts(req, first=True)
        if a.goodbye:
            self.ended = True
            return [("t", "Bye.")]
        if a.is_question:
            return [("t", "Yes, please.")]
        return [("t", "Okay.")]
