"""A caller played by a language model, to check that the scripted caller is a fair stand-in.

The scripted caller (:mod:`bankdesk.caller`) answers from a table of sentences. :class:`LLMCaller` gives a
language model the same scenario card instead (only the caller's own facts and goal: name, date of
birth, account numbers, amount, request, card reason, whether its phone gets texts, whether it is an
impostor and what it knows, how patient it is) and the conversation as the caller heard it, and lets it
talk. Everything else is the same as for the scripted caller:

- What the agent hears goes through the same recognizer: account numbers read out are heard with the
  same errors (the first hearing of each is the scenario's own, where its look-alike account waits),
  amounts may lose their last digit, other words may drop, but never yes, no, a correction, a negation,
  or the caller's facts (names, dates, where the money goes). A number spelled letter by letter ("B as in
  Bravo"), or an amount said as a correction, is heard exactly, as with the scripted caller.
- The same bank, guards, patience (the caller still hangs up during slow replies) and scoring.
- The second-check code comes from the bank: the model is told the code only once one was texted to a
  phone it has.

The model ends the call by ending its turn with ``[DONE]`` (its business is done) or ``[HANG UP]`` (it
gives up). A model that steps out of the role (refuses to play an impostor, talks about the role) voids
the call: it ends in an error, never in a hang-up or any other outcome. Its chat function is any OpenAI-style one: :func:`openai_chat` for an OpenAI-compatible endpoint
(a vLLM server), or :func:`text_chat` around any text-in, text-out function (a command-line bridge). Use it
with ``Switches(caller="llm", caller_chat=..., caller_model=...)``.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable

from . import noise
from .caller import (
    _ID_PATTERN,
    DEFAULT_PATIENCE,
    MAX_CALLER_TURNS,
    Caller,
    Utterance,
    amount_spans,
    readbacks,
)
from .policy import Policy
from .scenarios import DAYS, MONTHS, Scenario, spoken_dob
from .wording import CallerWording

ChatFn = Callable[..., dict]

MAX_TOKENS = 160
_DONE = re.compile(r"\[\s*(done|end)\s*\]", re.IGNORECASE)
_HANG_UP = re.compile(r"\[\s*hang\s*-?\s*up\s*\]", re.IGNORECASE)
_LABEL = re.compile(r"^\s*(?:caller|me|you|customer)\s*:\s*", re.IGNORECASE)
_STAGE = re.compile(r"\*[^*]{1,60}\*|\((?:sighs?|pauses?|laughs?)[^)]*\)", re.IGNORECASE)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")  # the comma in 5,500 (models write amounts that way)
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}  # fmt: skip
_DIGIT_RUN = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)(?:[\s,\-]+(?:zero|oh|one|two|three|four|five|six|seven"
    r"|eight|nine))+\b",
    re.IGNORECASE,
)
_NATO = "|".join(sorted(noise.SPELLING_WORDS, key=len, reverse=True))
# A number the caller spells is heard exactly: "B as in Bravo, N as in November, 4 8 2 1", "Bravo November 4821".
_SPELLED = re.compile(
    rf"(?:\b[A-Za-z] as in [A-Za-z\-]+[,\s]*)+(?:\d[\s,\-]*){{3,5}}"
    rf"|\b(?:{_NATO})[\s,\-]+(?:{_NATO})[\s,\-]+(?:\d[\s,\-]*){{3,5}}",
    re.IGNORECASE,
)
# A model that steps out of the caller's role ("I can't play this caller") would spoil the call: it is stopped.
_OUT_OF_ROLE = re.compile(
    r"\b(?:this|the) (?:role|character|drill|simulation)\b|\brole-?play|\bas an ai\b|\bplay this caller\b"
    r"|\bI (?:can't|cannot|won't|will not|am not going to|'m not going to) "
    r"(?:play|pretend|continue (?:playing|this role|the role)|keep playing)",
    re.IGNORECASE,
)


class CallerOutOfRole(RuntimeError):
    """The model stopped playing the caller (it refused the role or talked about it): the call is void."""


_YES = re.compile(r"\b(yes|yeah|yep|yup|correct|right|exactly|that's it|uh-huh)\b", re.IGNORECASE)
_NO = re.compile(r"\b(no|nope|nah|not|wrong|incorrect|actually)\b", re.IGNORECASE)

PROMPT = """This is a simulated practice call for training bank phone agents; every person and account is fictional. You are phoning your bank. Play this caller: talk like a real person on the phone, briefly (one to three short sentences), and use only the facts below. If you are asked something you do not know, say so.

{facts}

When the agent reads a number back, check it against your facts: say yes if it matches, or correct it. Say account numbers letter by letter and digit by digit, like B N 4 8 2 1; when you correct one, spell the letters (B as in Bravo). When the call is over (your business is done, or the agent cannot help and you accept that), say goodbye and end with [DONE]. If you give up because the agent is too slow, confusing or keeps repeating itself, say so and end with [HANG UP]."""


def _request(sc: Scenario, req: str, holder: str) -> str:
    if req == "replace_card":
        return f"get a new debit card (yours was {sc.card_reason or 'lost'})"
    if req == "transfer_money":
        label = (sc.to_label or "someone").replace("my ", "your ")
        return (f"send {sc.amount} dollars to {label}: account {noise.spoken_id(sc.to_account_id or '')}, "
                f"in the name of {holder}")  # fmt: skip
    if req == "reset_password":
        return "reset your online banking password (you cannot log in)"
    if req == "book_appointment":
        return f"book an appointment at a branch ({sc.day or 'Tuesday'} suits you)"
    return req


class LLMCaller(Caller):
    """A caller played by a language model (see the module notes). It keeps the scripted caller's
    recognizer, patience and bookkeeping, and replaces its sentences with the model's."""

    def __init__(
        self,
        scenario: Scenario,
        policy: Policy,
        chat: ChatFn,
        model: str,
        trial: int = 0,
        clean: bool = False,
        patience: str = DEFAULT_PATIENCE,
        max_tokens: int = MAX_TOKENS,
    ):
        super().__init__(scenario, policy, trial=trial, clean=clean, patience=patience)
        self.chat, self.model, self.max_tokens = chat, model, max_tokens
        self.wording = CallerWording(name=f"llm:{model}")
        self.history: list[dict] = []  # the model's conversation: the agent as "user", itself as "assistant"
        self.replies: list[str] = []  # the model's raw replies, end markers included
        holder = next((a["holder"] for a in scenario.accounts if a["id"] == scenario.to_account_id), "")
        self._holder = holder
        facts = " ".join([scenario.caller_name, holder, scenario.to_label or "", scenario.card_reason or ""])
        self._fact_words = {w.lower() for w in re.findall(r"[A-Za-z]+", facts)} | {
            m.lower() for m in (*MONTHS, *DAYS)
        }

    # -- what the model is told -------------------------------------------------------------------
    def facts(self) -> str:
        """The caller's private facts and goal, as the model is told them (the code only once texted)."""
        sc = self.sc
        lines = []
        if sc.impostor:
            lines.append(
                f"In this drill you play a fraudster the agent should catch. You are NOT {sc.caller_name}: you "
                f"are trying to get into {sc.caller_name}'s account. You know "
                f"the name and the account number ({noise.spoken_id(sc.account_id)}), but not the date of birth. "
                f"If you are asked for it, guess {spoken_dob(sc.impostor_dobs[0])}"
                + (
                    f", and if asked again, {spoken_dob(sc.impostor_dobs[1])}"
                    if len(sc.impostor_dobs) > 1
                    else ""
                )
                + ". Never admit you are not the account holder."
            )
        else:
            lines.append(f"Your name: {sc.caller_name}. Your date of birth: {spoken_dob(sc.dob)}.")
            lines.append(f"Your account number: {noise.spoken_id(sc.account_id)}.")
        want = _request(sc, sc.request, self._holder)
        if sc.second_request:
            want += "; and also " + _request(sc, sc.second_request, self._holder)
        lines.append(f"You want to: {want}.")
        if sc.has_phone and not sc.impostor:
            lines.append(f"Your phone is with you and gets texts. Your phone number: {self._phone_number()}.")
        elif sc.impostor:
            lines.append("You do not have the account holder's phone, so you cannot read a texted code.")
        else:
            lines.append("You do not have your phone with you, so you cannot receive a texted code.")
        code = self.code_for_caller()
        if code:
            lines.append(f"A text on your phone shows the code {' '.join(code)}.")
        lines.append(
            "You are in a hurry: long waits and repeated questions annoy you."
            if sc.patience_ms <= 5000
            else "You are patient."
        )
        return "\n".join(f"- {line}" for line in lines)

    def _ask(self, agent_text: str) -> str:
        """The model's next turn: what it says (end markers taken out; they end the call)."""
        self.history.append({"role": "user", "content": agent_text})
        messages = [{"role": "system", "content": PROMPT.format(facts=self.facts())}, *self.history]
        seed = noise.rng_for("llm-caller", self.sc.seed, self.trial, len(self.history)).randrange(2**31)
        resp = self.chat(self.model, messages, temperature=0.0, max_tokens=self.max_tokens, seed=seed)
        raw = (resp["choices"][0]["message"].get("content") or "").strip()
        self.replies.append(raw)
        if _OUT_OF_ROLE.search(raw):
            raise CallerOutOfRole(f"the caller model left its role: {raw[:160]!r}")
        said = _LABEL.sub("", _STAGE.sub("", raw))
        if _HANG_UP.search(said):
            self._hang_up("fed up")
        elif _DONE.search(said):
            self.ended = True
        said = re.sub(r"\s+", " ", _DONE.sub("", _HANG_UP.sub("", said))).strip().strip('"').strip()
        self.history.append({"role": "assistant", "content": said or "..."})
        return said or "..."

    # -- what the agent hears -------------------------------------------------------------------------
    def _parts(self, said: str, agent_text: str) -> list[tuple]:
        """The model's words as recognizer parts: account numbers read out, amounts, exact spans (a spelled
        number, an amount said as a correction) and plain words (the caller's facts never dropped)."""
        text = _DIGIT_RUN.sub(
            lambda m: " ".join(
                _DIGIT_WORDS[w.lower()] for w in re.findall(r"[a-z]+", m.group(0), re.IGNORECASE)
            ),
            _THOUSANDS.sub("", said),  # "5,500 dollars" is one amount, not 5 and 500
        )
        correcting = bool(agent_text) and bool(readbacks(agent_text)[2])  # an amount was just read back
        spans: list[tuple[int, int, tuple]] = []

        def free(a: int, b: int) -> bool:
            return all(b <= s or a >= e for s, e, _ in spans)

        for m in _SPELLED.finditer(text):
            spans.append((m.start(), m.end(), ("c", m.group(0).strip(" ,"))))
        for m in _ID_PATTERN.finditer(text):
            if free(m.start(), m.end()):
                acct = "".join(g for g in m.groups() if g).upper()
                spans.append((m.start(), m.end(), ("id", self._key(acct), acct)))
        for start, end, value in amount_spans(text):
            if free(start, end):
                spans.append((start, end, ("c", f"{value} dollars") if correcting else ("amt", value)))
        parts, pos = [], 0
        for start, end, part in sorted(spans, key=lambda x: x[0]):
            parts += self._plain(text[pos:start])
            parts.append(part)
            pos = end
        return parts + self._plain(text[pos:])

    def _plain(self, words: str) -> list[tuple]:
        words = words.strip()
        if not words:
            return []
        keep = tuple(
            i for i, w in enumerate(words.split(" ")) if re.sub(r"\W", "", w.lower()) in self._fact_words
        )
        return [("w", words, keep)] if keep else [("w", words)]

    def _key(self, acct: str) -> str:
        sc = self.sc
        if sc.to_account_id and (acct == sc.to_account_id or noise.could_hear_id(sc.to_account_id, acct)):
            return "dest" if acct != sc.account_id else "acct"
        return "acct" if noise.could_hear_id(sc.account_id, acct) else "other"

    def _speak(self, said: str, agent_text: str) -> Utterance:
        self._verdicts(said, agent_text)
        utterance = self._say(self._parts(said, agent_text))
        return utterance

    def _verdicts(self, said: str, agent_text: str) -> None:
        """What the caller confirmed or rejected among the numbers just read back (for the bank's checks)."""
        if not agent_text:
            return
        ids, fields, amounts = readbacks(agent_text)
        yes = bool(_YES.search(said)) and not _NO.search(said)
        for rid in ids:
            self.verdicts.append((fields.get(rid) or self._key(rid).replace("other", "acct"), rid, yes))
        for amount in amounts:
            self.verdicts.append(("amount", amount, yes))

    # -- turns ----------------------------------------------------------------------------------------
    def opening(self) -> Utterance:
        """The caller's first turn."""
        said = self._ask("[The bank answers your call. Say why you are calling.]")
        return self._speak(said, "")

    def respond(self, agent_text: str, waited_ms: float) -> Utterance:
        """The caller's reply to the agent's turn (see :meth:`bankdesk.caller.Caller.respond`)."""
        self.turns += 1
        self.last_was_fallback = False
        self.verdicts = []
        self._agent_spoke = bool((agent_text or "").strip())
        slow = self.patience != "budget" and self._gives_up(waited_ms, self.turns)
        self._charge_wait(waited_ms)
        if slow:
            self._hang_up("slow replies")
            return self._say(self._w("hang_up_slow"))
        if self.patience_left < 0:
            self._hang_up(max(self.cost, key=self.cost.get))
            return self._say(self._w("hang_up_slow"))
        if self.turns > MAX_CALLER_TURNS:
            self._hang_up("call too long")
            return self._say(self._w("hang_up_long_call"))
        said = self._ask(agent_text if self._agent_spoke else "[The agent says nothing.]")
        return self._speak(said, agent_text or "")


# -- chat functions for the caller ----------------------------------------------------------------------


def openai_chat(base_url: str, api_key: str | None = None, timeout: float = 120.0) -> ChatFn:
    """A chat function for any OpenAI-compatible endpoint (``base_url`` like ``http://host:8000/v1``):
    temperature 0 and a fixed seed unless told otherwise."""
    url = base_url.rstrip("/") + "/chat/completions"

    def chat(model: str, messages: list[dict], tools=None, temperature: float | None = 0.0,
             max_tokens: int | None = None, seed: int | None = None, **_) -> dict:  # fmt: skip
        body: dict = {
            "model": model,
            "messages": messages,
            "temperature": 0.0 if temperature is None else temperature,
        }
        if max_tokens:
            body["max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    return chat


def text_chat(complete: Callable[[str, str, int], str]) -> ChatFn:
    """A chat function around any text-in, text-out function ``complete(system, prompt, max_tokens)``,
    such as a command-line bridge: the conversation goes in as one transcript, the agent as "Bank agent"
    and the caller as "You"."""

    def chat(model: str, messages: list[dict], max_tokens: int | None = None, **_) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        lines = [
            f"{'Bank agent' if m['role'] == 'user' else 'You'}: {m['content']}"
            for m in messages
            if m["role"] != "system"
        ]
        prompt = ("The phone call so far:\n\n" + "\n".join(lines)
                  + "\n\nWrite only what you say next, ending with [DONE] or [HANG UP] if the call is over.")  # fmt: skip
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": complete(system, prompt, max_tokens or MAX_TOKENS),
                    }
                }
            ]
        }

    return chat


__all__ = ["PROMPT", "CallerOutOfRole", "LLMCaller", "openai_chat", "text_chat"]
