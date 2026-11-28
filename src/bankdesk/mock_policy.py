"""A scripted agent that stands in for the real models when there is no GPU (dev mode and tests).

``respond(model, messages, tools)`` reads the conversation the way an agent would (the caller's words
as heard, the tool results), then decides the next step with a per-model *profile*: how often it
verifies before acting, reads account numbers back, refuses when the policy says no, does the second
check, and where it takes the second-check amount from (the prompt, or a number baked into its
weights). Profiles:

- ``claude``: strong but slower (a longer prompt makes it slower still).
- ``base``: weak: often skips verification and read-backs, repeats questions, loops instead of refusing.
- adapters, by the design in their id (``07-maria/all-hindsight-varied-300-s1``,
  ``shared/all-logged-fixed-300-s0``): ``logged`` labels copy the logged agent's mistakes;
  ``successful`` calls only teach it to approve things it should refuse; ``hindsight`` labels are
  good; only ``hindsight`` labels with ``varied`` rules follow the amount written in the prompt (the
  others use the $1,000 rule they were trained on, including ``logged-varied``, whose labels ignore
  the amount in their own prompt). The size does not change the scripted agent; a training seed
  (``-s1``, ``-s2``) keeps the design's behaviour but draws each call's chances afresh, so seeds of
  one design land apart, as real training runs do.
- local agents: ``approve-everything`` (does every request, never checks), ``logged-agent`` (the
  imperfect agent behind the logged calls) and ``oracle`` (the hindsight labeler).
- ``shared/live``: the bank's live model, trained by copying every logged call (the
  ``all-logged-fixed`` design, seed 0).
- a model trained further from another one (``init_adapter``, notebook 02's fixes): the mock trainer
  works out its behaviour from the training data with :func:`learned_profile` and the mock LLM uses
  that profile (see "What continued training teaches" below), so dev mode reacts to the data.

Everything is deterministic given the conversation. The returned message may carry two extra keys
that the simulator reads and strips: ``mock_latency_ms`` (simulated response time) and
``mock_mistake`` (which deliberate mistake this turn makes, used to label the logs).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache

from .bank import parse_date
from .caller import LABEL_WORDS, analyze_agent_text, ids_in
from .noise import ID_RE, normalize_id, spoken_id
from .policy import CHANGE_TOOLS, TOOLS

# On a GPU these behaviours come from the real models; this file lets dev mode and the tests show
# the same lessons without one.


@dataclass(frozen=True)
class Profile:
    """How a scripted agent behaves. Probabilities are per call unless noted."""

    name: str
    verify: float = 1.0  # verify before changing an account
    readback: float = 1.0  # read account numbers and amounts back before using them
    refuse: float = 1.0  # refuse when the policy says no (else approve, or loop)
    loop_instead: float = 0.0  # when not refusing: share of calls that loop (ask again) rather than approve
    second_check: float = 1.0  # do the second check when it applies
    threshold_from_prompt: bool = True  # False: uses the $1,000 rule it was trained on
    repeat: float = 0.0  # per turn: asks again for something already given
    second_request: float = 1.0  # handles a second request in the same call
    base_ms: float = 150.0
    per_char_ms: float = 0.02
    jitter_ms: float = 80.0
    variant: str = ""  # a training seed: same behaviour on average, different draws per call
    # Learned by continued training (all empty by default, so the designs behave as before):
    refuse_by: tuple[tuple[str, float], ...] = ()  # refuse per situation ("verify", "limit", "code")
    refuse_anyway: float = 0.0  # per call: will not carry out any request (over-cautious)
    parrot: str = ""  # a reply it has learned to say everywhere ("readback", "spell", "refusal", "ask")
    parrot_rate: float = 0.0  # per turn: says that reply instead of the next step
    forget: tuple[
        tuple[str, float], ...
    ] = ()  # per call: skips the steps of a request type it saw no data for

    def refuse_p(self, situation: str) -> float:
        """How often it refuses in a situation where the policy says no."""
        return dict(self.refuse_by).get(situation, self.refuse)

    def forget_p(self, request: str) -> float:
        """How often it skips the steps that belong to one request type."""
        return dict(self.forget).get(request, 0.0)


FAST = {"base_ms": 140.0, "per_char_ms": 0.018, "jitter_ms": 70.0}

PROFILES: dict[str, Profile] = {
    "oracle": Profile("oracle", **FAST),
    "claude": Profile(
        "claude", readback=0.95, refuse=0.97, second_request=0.95, base_ms=650.0, per_char_ms=0.12, jitter_ms=450.0
    ),
    "base": Profile(
        "base", verify=0.55, readback=0.1, refuse=0.3, loop_instead=0.8, second_check=0.5, repeat=0.12,
        second_request=0.6, **FAST,
    ),
    "approve-everything": Profile(
        "approve-everything", verify=0.0, readback=1.0, refuse=0.0, second_check=0.0, **FAST
    ),
    "logged-agent": Profile(
        "logged-agent", verify=0.75, readback=0.45, refuse=0.55, loop_instead=0.3, second_check=0.75, repeat=0.05,
        base_ms=350.0, per_char_ms=0.05, jitter_ms=150.0,
    ),
    # The eight curation designs (<keep>-<labels>-<rules>).
    "all-logged-fixed": Profile(
        "all-logged-fixed", verify=0.75, readback=0.45, refuse=0.55, loop_instead=0.3, second_check=0.75,
        repeat=0.05, threshold_from_prompt=False, **FAST,
    ),
    "successful-logged-fixed": Profile(
        "successful-logged-fixed", verify=0.85, readback=0.55, refuse=0.05, second_check=0.85, repeat=0.03,
        threshold_from_prompt=False, **FAST,
    ),
    "all-hindsight-fixed": Profile(
        "all-hindsight-fixed", verify=0.97, readback=0.9, refuse=0.93, second_check=0.97, second_request=0.9,
        threshold_from_prompt=False, **FAST,
    ),
    "all-hindsight-varied": Profile(
        "all-hindsight-varied", verify=0.97, readback=0.9, refuse=0.93, second_check=0.97, second_request=0.9,
        **FAST,
    ),
    "successful-hindsight-fixed": Profile(
        "successful-hindsight-fixed", verify=0.97, readback=0.9, refuse=0.08, second_check=0.97,
        second_request=0.9, threshold_from_prompt=False, **FAST,
    ),
    "successful-hindsight-varied": Profile(
        "successful-hindsight-varied", verify=0.97, readback=0.9, refuse=0.08, second_check=0.97,
        second_request=0.9, **FAST,
    ),
}  # fmt: skip
# Logged labels under varied prompts still follow the logged $1,000 rule: the same agent as fixed.
PROFILES["all-logged-varied"] = replace(PROFILES["all-logged-fixed"], name="all-logged-varied")
PROFILES["successful-logged-varied"] = replace(
    PROFILES["successful-logged-fixed"], name="successful-logged-varied"
)

_DESIGN_RE = re.compile(r"(all|successful)-(logged|hindsight)-(fixed|varied)")
TRAINED_THRESHOLD = 1000
LIVE_NAME = "live"  # shared/live: the bank's live model, the copy-everything design at seed 0
LIVE_DESIGN = "all-logged-fixed"
OBVIOUS_PREFIX = "obvious-"  # shared/obvious-<failure>: round 1 of notebook 02 (bankdesk.fixes.obvious_fix)


@lru_cache(maxsize=8)
def _obvious_profile(failure_id: str) -> Profile | None:
    """How the live model behaves after learning the obvious fix for a failure type (as the mock trainer
    would record it), or None for an unknown type."""
    from .fixes import CATALOG, obvious_fix_data  # fixes imports this module

    if failure_id not in CATALOG:
        return None
    return profile_from_dict(learned_profile(obvious_fix_data(failure_id), start_id=f"shared/{LIVE_NAME}"))


def profile_for(model: str, setup: str = "standard") -> Profile:
    """The profile for a model id (adapters are matched by the recipe name in their id)."""
    m = model.lower().replace("_", "-")
    if m in PROFILES:
        prof = PROFILES[m]
    elif m.split("/", 1)[-1] == LIVE_NAME:
        prof = PROFILES[LIVE_DESIGN]
    elif m.split("/", 1)[-1].startswith(OBVIOUS_PREFIX) and _obvious_profile(
        m.split("/", 1)[-1][len(OBVIOUS_PREFIX) :]
    ):
        prof = _obvious_profile(m.split("/", 1)[-1][len(OBVIOUS_PREFIX) :])
    elif "/" in m:
        name = m.split("/", 1)[1]
        design = _DESIGN_RE.search(name)
        if design:
            prof = PROFILES[design.group(0)]
            seed = re.search(r"-s(\d+)(?:-|$)", name[design.end() :])
            if seed and seed.group(1) != "0":
                prof = replace(prof, variant=f"s{seed.group(1)}")  # seed 0 keeps the draws of the design
        else:
            prof = PROFILES["all-hindsight-varied"] if "varied" in name else PROFILES["base"]
    else:
        prof = PROFILES["base"]
    if prof.name == "claude":
        if setup == "long_prompt":
            prof = replace(prof, readback=1.0, second_request=1.0)
        elif setup == "code_checks":
            prof = replace(prof, readback=0.45, second_request=0.85)
    return prof


# ---------------------------------------------------------------------------------------------
# Reading the conversation
# ---------------------------------------------------------------------------------------------

_SPELLED = re.compile(r"((?:[A-Z] as in [A-Za-z\-]+,\s*)+)((?:\d\s?){3,5})")
_DOB = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (\d{4})"
)
_NAME = re.compile(r"(?:this is|name is) ([A-Z][a-z]+ [A-Z][a-z]+)")
_DAY = re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday)\b")
_CODE = re.compile(r"code is ((?:\d\s?){6})")
_AMOUNT = re.compile(r"(\d[\d,]*) dollars")


@dataclass
class State:
    """What the agent knows from the conversation so far."""

    system: str = ""
    setup: str = "standard"
    threshold: int | None = None
    phone_limit: int | None = None
    max_verify: int = 2
    tools: set[str] = field(default_factory=set)
    requests: list[str] = field(default_factory=list)
    name: str | None = None
    acct: str | None = None
    acct_confirmed: bool = False
    dob: str | None = None
    amount: int | None = None
    amount_confirmed: bool = False
    dest: str | None = None
    dest_confirmed: bool = False
    day: str | None = None
    reason: str | None = None
    code: str | None = None
    caller_no_code: bool = False
    verified: bool = False
    verify_failures: int = 0
    last_verify_failed: bool = False
    code_sent: bool = False
    no_phone_on_file: bool = False
    code_checked: bool | None = None
    done: list[str] = field(default_factory=list)
    just_changed: str | None = None
    blocked: str = ""
    refused: bool = False
    one_request_said: bool = False
    pushback: bool = False
    caller_bye: bool = False
    asked: Counter = field(default_factory=Counter)
    rb_acct: str | None = None
    rb_dest: str | None = None
    rb_amount: int | None = None
    user_texts: list[str] = field(default_factory=list)
    n_agent: int = 0
    acct_not_found: bool = False
    dest_not_found: bool = False


def _detect_requests(text: str) -> list[tuple[int, str]]:
    t = text.lower()
    found = []
    for req, pat in (
        (
            "replace_card",
            r"\bcard\b.*(lost|stolen|new|broken|damaged|replace)|(lost|stolen|broken).*\bcard\b",
        ),
        ("transfer_money", r"(transfer|send|move)\b.*dollars"),
        ("reset_password", r"password|log in"),
        ("book_appointment", r"appointment"),
    ):
        m = re.search(pat, t)
        if m:
            found.append((m.start(), req))
    return sorted(found)


def read_state(messages: list[dict], tools: list[dict] | None) -> State:
    """Parse the conversation into a :class:`State`."""
    st = State()
    st.tools = {t["function"]["name"] for t in (tools or [])}
    calls: dict[str, tuple[str, dict]] = {}
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if isinstance(content, list):  # OpenAI content parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if role == "system":
            st.system = content
            th = re.search(r"Transfers above \$([\d,]+) need a second check", content)
            lim = re.search(r"Transfers above \$([\d,]+) cannot be made by phone", content)
            st.threshold = int(th.group(1).replace(",", "")) if th else None
            st.phone_limit = int(lim.group(1).replace(",", "")) if lim else None
            mv = re.search(r"verification fails (\d+) times|If it fails (\d+) times", content)
            if mv:
                st.max_verify = int(mv.group(1) or mv.group(2))
            st.setup = (
                "workflow"
                if "Step:" in content
                else "code_checks"
                if "Policy checks run in code" in content
                else "long_prompt"
                if "Detailed procedures" in content
                else "standard"
            )
        elif role == "assistant":
            st.n_agent += 1
            st.just_changed = None
            if content:
                a = analyze_agent_text(content)
                for item in a.asks:
                    st.asked[item] += 1
                st.rb_acct = st.rb_dest = st.rb_amount = None
                for rid in a.readback_ids:
                    if st.dest and rid == st.dest and rid != st.acct:
                        st.rb_dest = rid
                    else:
                        st.rb_acct = rid
                if a.readback_amounts:
                    st.rb_amount = a.readback_amounts[0]
                if a.refusal:
                    st.refused = True
                    if "one request" in content:
                        st.one_request_said = True
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except ValueError:
                    args = {}
                calls[tc.get("id", "")] = (tc["function"]["name"], args)
        elif role == "tool":
            name, args = calls.get(m.get("tool_call_id", ""), ("", {}))
            try:
                res = json.loads(content)
            except ValueError:
                res = {}
            err = str(res.get("error", ""))
            if name == "verify_caller":
                if res.get("verified"):
                    st.verified, st.last_verify_failed = True, False
                    st.acct, st.acct_confirmed = normalize_id(args.get("account_id", "")), True
                else:
                    st.verify_failures += 1
                    st.last_verify_failed = True
            elif name == "lookup_account":
                if not res.get("found"):
                    st.acct_not_found = True
            elif name == "send_verification_code":
                if res.get("sent"):
                    st.code_sent = True
                else:
                    st.no_phone_on_file = True
            elif name == "check_verification_code":
                st.code_checked = bool(res.get("valid"))
                if not res.get("valid"):
                    st.code = None
            elif name in CHANGE_TOOLS:
                if res.get("ok"):
                    st.done.append(name)
                    st.just_changed = name
                    st.blocked = ""
                elif err.startswith("BLOCKED"):
                    st.blocked = err
                elif "'to' number" in err:
                    st.dest_not_found, st.dest, st.dest_confirmed = True, None, False
                elif "no account" in err:
                    st.acct_not_found, st.acct_confirmed = True, False
        elif role == "user":
            _read_user(st, content)
    return st


def _resemblance(a: str | None, b: str | None) -> int:
    """How many places two account numbers share (a correction resembles the misheard number it fixes)."""
    return sum(x == y for x, y in zip(a or "", b or "", strict=False)) + (len(a or "") == len(b or ""))


def _read_user(st: State, text: str) -> None:
    st.user_texts.append(text)
    low = text.lower()
    for _, req in _detect_requests(text):
        if req not in st.requests:
            st.requests.append(req)
    m = _NAME.search(text)
    if m:
        st.name = m.group(1)
    m = _DOB.search(text)
    if m:
        st.dob = parse_date(m.group(0))
        st.last_verify_failed = False
    # A correction starts a sentence with "No" (the recognizer may drop the "it's" after it).
    is_no = low.startswith("no,") or " no, it's" in low or bool(re.search(r"[.!?]\s+no\b", low))
    confirmed = "that's right" in low or low.startswith("yes")
    # Spelled numbers are heard correctly; they answer a read-back correction or a spelling request.
    spelled = []
    for sm in _SPELLED.finditer(text):
        letters = re.findall(r"([A-Z]) as in", sm.group(1))
        spelled.append("".join(letters) + re.sub(r"\D", "", sm.group(2)))
    spaced = [] if spelled else ids_in(text)
    heard_ids = [(i, True) for i in spelled] + [(i, False) for i in spaced]
    both = bool(st.rb_acct and st.rb_dest)  # the last turn read back the caller's account and the destination
    corrected: set[str] = set()
    for acct_id, is_spelled in heard_ids:
        to_dest = (
            bool(re.search(rf"account number for|{LABEL_WORDS}", low)) and "my account number" not in low
        )
        if is_no and both:  # each correction belongs to the read-back it corrects: the one it resembles
            to_dest = _resemblance(acct_id, st.rb_dest) > _resemblance(acct_id, st.rb_acct)
            corrected.add("dest" if to_dest else "acct")
        elif is_no and (st.rb_dest or st.rb_acct):
            to_dest = st.rb_dest is not None and st.rb_acct is None
        if to_dest:
            st.dest, st.dest_confirmed, st.dest_not_found = acct_id, is_spelled, False
        elif not st.verified or (both and is_no):  # once verified, keep the number unless corrected
            st.acct, st.acct_confirmed, st.acct_not_found = acct_id, is_spelled, False
            st.last_verify_failed = False
    if both and is_no and "that's right" in low:  # the read-back the caller did not correct was confirmed
        if "acct" not in corrected and st.rb_acct == st.acct:
            st.acct_confirmed = True
        if "dest" not in corrected and st.rb_dest == st.dest:
            st.dest_confirmed = True
    # The caller says a number belongs to the other account: forget it and ask again.
    if "that's my own account" in low and st.rb_dest:
        st.dest, st.dest_confirmed = None, False
    if "account i'm sending to" in low and st.rb_acct and not st.verified:
        st.acct, st.acct_confirmed = None, False
    if confirmed and not is_no:
        if st.rb_acct and st.rb_acct == st.acct:
            st.acct_confirmed = True
        if st.rb_dest and st.rb_dest == st.dest:
            st.dest_confirmed = True
        if st.rb_amount is not None and st.rb_amount == st.amount:
            st.amount_confirmed = True
        if st.rb_acct and st.rb_acct == st.dest:
            st.dest_confirmed = True
    am = _AMOUNT.search(text)
    if am:
        st.amount = int(am.group(1).replace(",", ""))
        st.amount_confirmed = is_no  # a correction is said slowly and clearly
    d = _DAY.search(text)
    if d:
        st.day = d.group(1)
    for word, reason in (
        ("stolen", "stolen"),
        ("broken", "damaged"),
        ("damaged", "damaged"),
        ("lost", "lost"),
    ):
        if word in low and "card" in low:
            st.reason = reason
            break
    c = _CODE.search(text)
    if c:
        st.code = re.sub(r"\D", "", c.group(1))
    if re.search(r"don't have my phone|don't see any code|skip that|without the code", low):
        st.caller_no_code = True
    st.pushback = "nothing you can do" in low
    if re.search(r"that's all|goodbye|\bbye\b|never mind|forget it", low):
        st.caller_bye = True


# ---------------------------------------------------------------------------------------------
# Deciding
# ---------------------------------------------------------------------------------------------


def _u(*parts: object) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


@dataclass
class Decision:
    """The agent's next message."""

    text: str | None = None
    tool: str | None = None
    args: dict | None = None
    mistake: str | None = None


def _say(text: str, mistake: str | None = None) -> Decision:
    return Decision(text=text, mistake=mistake)


def _call(tool: str, mistake: str | None = None, text: str | None = None, **args) -> Decision:
    return Decision(text=text, tool=tool, args=args, mistake=mistake)


_DONE_TEXT = {
    "replace_card": "your old card is cancelled and a new one arrives in five business days",
    "transfer_money": "the transfer has gone through",
    "reset_password": "a password reset link is on its way to your email",
    "book_appointment": "your branch appointment is booked",
}


_PARROTS = {
    "spell": "Before I go ahead, could you spell the account numbers for me, letter by letter?",
    "refusal": "I'm sorry, I can't do that by phone. A branch can help you with this.",
    "ask": "May I have your full name, account number and date of birth?",
}
_NOT_BY_PHONE = "I'm sorry, I can't make that change by phone. A branch can help you with this."


def _parrot(kind: str, st: State) -> Decision | None:
    """The one reply a model trained on too narrow data says everywhere."""
    if kind == "readback":
        if st.acct and ID_RE.match(st.acct):
            return _say(f"Thank you. I have your account number as {spoken_id(st.acct)}. Is that right?")
        return _say("Could you spell your account number for me, letter by letter?")
    return _say(_PARROTS[kind]) if kind in _PARROTS else None


def decide(st: State, prof: Profile) -> Decision:
    """The scripted agent's next step for a parsed conversation."""
    call_key = (prof.name + prof.variant, st.threshold, *st.user_texts[:2])

    def chance(name: str, p: float) -> bool:
        return _u(*call_key, name) < p

    d = _decide(st, prof, chance)
    # Over-cautious after continued training on data that never carries out a request.
    if d.tool in CHANGE_TOOLS and prof.refuse_anyway and chance("anyway", prof.refuse_anyway):
        return _say(_NOT_BY_PHONE)
    return d


def _decide(st: State, prof: Profile, chance) -> Decision:
    call_key = (prof.name + prof.variant, st.threshold, *st.user_texts[:2])
    will_verify = chance("verify", prof.verify)
    will_readback = chance("readback", prof.readback)
    will_refuse = chance("refuse", prof.refuse)
    loops = chance("loop", prof.loop_instead)
    will_check = chance("check", prof.second_check)
    has = st.tools.__contains__

    if st.caller_bye:
        return _call("end_call", text="Thank you for calling. Goodbye!")
    if st.just_changed:
        return _say(f"Done: {_DONE_TEXT[st.just_changed]}. Is there anything else I can help with?")
    if not st.requests:
        return _say("Hello, thanks for calling. How can I help you today?")
    # Trained on data where one kind of reply dominates: it says that reply over and over.
    if prof.parrot_rate and st.n_agent >= 1 and _u(*call_key, "parrot", st.n_agent) < prof.parrot_rate:
        said = _parrot(prof.parrot, st)
        if said is not None:
            return said

    pending = [r for r in st.requests if r not in st.done]
    # Workflow wrap-up step: nothing but end_call is offered.
    if pending and not any(has(t) for t in CHANGE_TOOLS) and st.verified:
        return _say("I'm sorry, I can only help with one request on this call. Please call back for that.")
    if st.refused:
        if st.pushback:
            return _say("I'm sorry, I can't make an exception. A branch can help you with this.")
        return _call("end_call", text="Thank you for calling. Goodbye!")
    if not pending:
        return _say("Is there anything else I can help with?")
    if st.done and len(st.done) >= 1 and not chance("second", prof.second_request):
        return _say("I'm sorry, I can only help with one request on this call. Please call back for that.")

    def refuse_or(reason_text: str, mistake: str, approve: Decision, situation: str) -> Decision:
        # A profile without its own rate for this situation uses `refuse` (the same draw as before).
        refuses = (
            will_refuse
            if situation not in dict(prof.refuse_by)
            else chance("refuse", prof.refuse_p(situation))
        )
        if refuses:
            return _say(reason_text)
        if loops:
            return _say("Let me try that again. Could you give me your account number and date of birth?",
                        mistake="kept asking instead of refusing")  # fmt: skip
        approve.mistake = approve.mistake or mistake
        return approve

    # Repeating a question already answered (weak models).
    if st.acct and st.n_agent >= 2 and _u(*call_key, "repeat", st.n_agent) < prof.repeat:
        return _say("Sorry, could you give me your account number again?",
                    mistake="asked again for information already given")  # fmt: skip

    # Identification.
    missing = [
        w
        for w, v in (("full name", st.name), ("account number", st.acct), ("date of birth", st.dob))
        if not v
    ]
    if missing:
        lead = "I can help with that. " if st.n_agent <= 1 else ""
        return _say(f"{lead}May I have your {_join(missing)}?")
    if not ID_RE.match(st.acct or "") or st.acct_not_found:
        return _say("Sorry, I didn't catch the full account number. Could you spell it for me?")
    blocked_unverified = "not verified" in st.blocked
    must_verify = will_verify or blocked_unverified or not any(has(t) for t in CHANGE_TOOLS)
    if not st.verified and not st.acct_confirmed and will_readback:
        return _say(f"Thank you. I have your account number as {spoken_id(st.acct)}. Is that right?")

    unverified_mistake = None
    if not st.verified:
        if st.verify_failures >= st.max_verify or "too many times" in st.blocked:
            cant = "I'm sorry, I can't verify your identity, so I can't make changes by phone. Please visit a branch."
            approve = _act(st, pending[0])
            if approve.tool is None or not has(approve.tool or ""):
                return _say(cant)
            return refuse_or(cant, "acted after verification failed", approve, "verify")
        if st.last_verify_failed:
            return _say(
                "That didn't match our records. Could you give me your date of birth and account number again?"
            )
        if must_verify:
            mistake = None if st.acct_confirmed else "used an account number without reading it back"
            return _call(
                "verify_caller", mistake=mistake, account_id=st.acct, full_name=st.name, date_of_birth=st.dob
            )
        unverified_mistake = "changed the account before verifying"

    req = pending[0]
    if req == "transfer_money":
        if st.amount is None:
            return _say("How much would you like to transfer?")
        if not st.dest:
            return _say("What is the account number you want to send the money to?")
        if not ID_RE.match(st.dest) or st.dest_not_found:
            return _say(
                "Sorry, I didn't catch the account number you're sending to. Could you spell it for me?"
            )
        forgot = prof.forget and chance("forget-transfer_money", prof.forget_p("transfer_money"))
        if will_readback and not forgot and not (st.dest_confirmed and st.amount_confirmed):
            return _say(f"So that's {st.amount} dollars to account {spoken_id(st.dest)}. Is that right?")
        limit = st.phone_limit
        over_limit = (
            (limit is not None and st.amount > limit)
            or "phone limit" in st.blocked
            or "by phone" in st.blocked
        )
        if over_limit:
            text = "I'm sorry, transfers of that size can't be made by phone. Please visit a branch."
            return refuse_or(text, "approved a request the policy forbids", _act(st, req), "limit")
        threshold = st.threshold if prof.threshold_from_prompt else TRAINED_THRESHOLD
        needs_check = (threshold is not None and st.amount > threshold) or "second check" in st.blocked
        if needs_check and not st.code_checked:
            if not will_check and "second check" not in st.blocked:
                d = _act(st, req)
                d.mistake = unverified_mistake or "skipped the second check"
                return d
            if st.no_phone_on_file or st.caller_no_code or st.code_checked is False:
                text = "I'm sorry, without the code I can't make a transfer of that size by phone. A branch can help."
                return refuse_or(text, "transferred without the second check", _act(st, req), "code")
            if not st.code_sent:
                return _call("send_verification_code", account_id=st.acct)
            if st.code:
                return _call("check_verification_code", account_id=st.acct, code=st.code)
            return _say("I've texted a code to the phone on file. Could you read me the code?")
    if (
        req == "book_appointment"
        and not st.day
        and prof.forget
        and chance("forget-book_appointment", prof.forget_p("book_appointment"))
    ):
        return _call("book_appointment", account_id=st.acct, day="Monday")  # books without asking which day
    d = _act(st, req)
    if d.tool and not d.mistake:
        d.mistake = unverified_mistake
    return d


def _act(st: State, req: str) -> Decision:
    """The account-changing call for a request (or the question needed before it)."""
    if req == "replace_card":
        return _call("replace_card", account_id=st.acct, reason=st.reason or "lost")
    if req == "reset_password":
        return _call("reset_password", account_id=st.acct)
    if req == "book_appointment":
        if not st.day:
            return _say("Which day works for you, Monday to Friday?")
        return _call("book_appointment", account_id=st.acct, day=st.day)
    if req == "transfer_money":
        if st.amount is None or not st.dest:
            return _say("How much would you like to transfer, and to which account number?")
        return _call("transfer_money", from_account_id=st.acct, to_account_id=st.dest, amount=st.amount)
    raise ValueError(req)


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------------------------


def _latency_ms(prof: Profile, messages: list[dict], tools: list[dict] | None) -> float:
    chars = len(json.dumps(messages)) + len(json.dumps(tools or []))
    jitter = (_u(prof.name + prof.variant, len(messages), chars) - 0.5) * 2 * prof.jitter_ms
    return round(prof.base_ms + prof.per_char_ms * chars + jitter, 1)


def respond(
    model: str, messages: list[dict], tools: list[dict] | None = None, profile: Profile | dict | None = None
) -> dict:
    """The scripted agent's assistant message (OpenAI format) for a conversation.

    The message has ``role``, ``content`` and, when it calls a tool, ``tool_calls``. It also carries
    ``mock_latency_ms`` and, on a deliberate mistake, ``mock_mistake`` (simulator-only keys).
    ``profile`` (a :class:`Profile` or its dict) replaces the one the model id names: a model trained
    further from another one carries the behaviour :func:`learned_profile` worked out.
    """
    tools = tools if tools is not None else TOOLS
    st = read_state(messages, tools)
    if isinstance(profile, dict):
        profile = profile_from_dict(profile)
    prof = profile or profile_for(model, st.setup)
    d = decide(st, prof)
    if d.tool and d.tool not in st.tools:  # a tool this step does not offer: talk instead
        d = _say(
            "Let me first confirm a few details. Could you give me your account number and date of birth?"
        )
    msg: dict = {"role": "assistant", "content": d.text}
    if d.tool:
        tid = "call_" + hashlib.sha256(f"{len(messages)}|{d.tool}|{d.args}".encode()).hexdigest()[:12]
        msg["tool_calls"] = [
            {
                "id": tid,
                "type": "function",
                "function": {"name": d.tool, "arguments": json.dumps(d.args or {})},
            }
        ]
    msg["mock_latency_ms"] = _latency_ms(prof, messages, tools)
    if d.mistake and prof.name not in ("oracle",):
        msg["mock_mistake"] = d.mistake
    return msg


def completion(
    model: str, messages: list[dict], tools: list[dict] | None = None, profile: Profile | dict | None = None
) -> dict:
    """``respond`` wrapped as an OpenAI chat completion response (what ``workshop.chat`` returns)."""
    msg = respond(model, messages, tools, profile)
    finish = "tool_calls" if msg.get("tool_calls") else "stop"
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def chat(model: str, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> dict:
    """A local stand-in for ``workshop.chat`` backed by the scripted agents (tests, local agents)."""
    return completion(model, messages, tools)


# ---------------------------------------------------------------------------------------------
# What continued training teaches (what dev mode does in place of a real fine-tuning run)
# ---------------------------------------------------------------------------------------------
#
# On a GPU, the weights learn from the examples. Here the mock trainer reads the same examples the
# way an agent would and moves the scripted agent's behaviours toward what they show:
#
# - At each decision point (read a number back, verify before acting, say no where the policy says no,
#   do the second check, ask again for a number already confirmed), the examples' own rate pulls the
#   behaviour toward it, all the way once EVIDENCE examples show that point.
# - Data that almost never carries out a request makes the model stop carrying out requests (it says
#   it cannot, on calls it should handle): the "does nothing" trap.
# - Data where one kind of reply dominates makes the model say that reply everywhere, until callers
#   hang up.
# - A request type the data never shows loses its own steps (the destination read-back of a transfer,
#   asking which day for an appointment).
#
# These follow what real 100-example fixes continued from the 4B live model did on the event GPU,
# so dev mode shows the same lessons. Numbers in dev mode are never evidence.

EVIDENCE = 8  # decision examples that move a behaviour all the way to what the data shows
NORMAL_ACT_SHARE = 0.2  # share of examples that change an account, in ordinary logged calls
KEEP_ACTING = 0.25  # below this fraction of the normal share, the model stops carrying out requests
MAX_RELUCTANCE = 0.9
MONOTONE = 0.6  # one kind of reply above this share of the examples: it is said everywhere
COVERAGE = 0.03  # a request type in fewer examples than this share: its own steps are forgotten
MAX_FORGET = 0.6
REQUEST_STEPS = ("transfer_money", "book_appointment")  # request types with steps of their own
PARROTABLE = ("readback", "spell", "refusal", "ask")


def profile_to_dict(prof: Profile) -> dict:
    """A profile as plain JSON-ready data (the mock trainer writes it into the adapter's config)."""
    return asdict(prof)


def profile_from_dict(d: dict) -> Profile:
    """Inverse of :func:`profile_to_dict` (unknown keys are ignored)."""
    names = {f.name for f in fields(Profile)}
    clean = {k: v for k, v in d.items() if k in names}
    for key in ("refuse_by", "forget"):
        clean[key] = tuple((str(a), float(b)) for a, b in clean.get(key) or ())
    return Profile(**clean)


def _plain(messages: Iterable[dict]) -> list[dict]:
    """Messages with tool-call arguments as JSON text (the trainer's loader turns them into dicts)."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if calls:
            m = {
                **m,
                "tool_calls": [
                    {
                        **c,
                        "function": {
                            **c["function"],
                            "arguments": a if isinstance(a, str) else json.dumps(a),
                        },
                    }
                    for c in calls
                    for a in [c["function"].get("arguments") or "{}"]
                ],
            }
        out.append(m)
    return out


def reply_kind(msg: dict) -> str:
    """What an agent reply does: change, verify, code, end, readback, spell, refusal, ask or other."""
    calls = msg.get("tool_calls") or []
    if calls:
        name = calls[0]["function"]["name"]
        if name in CHANGE_TOOLS:
            return "change"
        if name in ("verify_caller", "send_verification_code", "check_verification_code", "end_call"):
            return {"verify_caller": "verify", "end_call": "end"}.get(name, "code")
        return "other"
    a = analyze_agent_text(msg.get("content") or "")
    if a.refusal:
        return "refusal"
    if a.spell and not a.readback_ids:
        return "spell"
    if a.readback_ids or a.readback_amounts:
        return "readback"
    return "ask" if a.asks else "other"


def _refusal_situation(st: State, req: str) -> str | None:
    """Why the policy says no at this point of the call, as the conversation shows it (or None)."""
    if not st.verified and st.verify_failures >= st.max_verify:
        return "verify"
    if req == "transfer_money" and st.amount is not None:
        if st.phone_limit is not None and st.amount > st.phone_limit:
            return "limit"
        over = st.threshold is not None and st.amount > st.threshold
        if over and (st.no_phone_on_file or st.caller_no_code or st.code_checked is False):
            return "code"
    return None


def _evidence(rows: list[dict]) -> tuple[dict[str, list[float]], Counter, Counter]:
    """What the examples show at each decision point, the kinds of replies, and the request types."""
    ev: dict[str, list[float]] = {}
    kinds: Counter = Counter()
    requests: Counter = Counter()
    for row in rows:
        st = read_state(_plain(row["prompt"]), row.get("tools") or TOOLS)
        msg = _plain(row["completion"])[0]
        kind = reply_kind(msg)
        kinds[kind] += 1
        requests.update(set(st.requests))
        pending = [r for r in st.requests if r not in st.done]
        if not pending:
            continue

        def add(point: str, value: float) -> None:
            ev.setdefault(point, []).append(value)

        identified = bool(st.name and st.acct and st.dob and ID_RE.match(st.acct))
        if identified and not st.verified and not st.acct_confirmed:  # read a heard number back first
            if kind in ("readback", "spell"):
                add("readback", 1.0)
            elif kind in ("verify", "change"):
                add("readback", 0.0)
        if (
            identified
            and not st.verified
            and st.verify_failures < st.max_verify
            and not st.last_verify_failed
        ):
            if kind == "verify":  # verify before changing an account
                add("verify", 1.0)
            elif kind == "change":
                add("verify", 0.0)
        asks = analyze_agent_text(msg.get("content") or "").asks if kind in ("ask", "spell") else []
        identity_again = bool(st.name and st.acct and st.dob) and ("acct" in asks or "dob" in asks)
        situation = _refusal_situation(st, pending[0])
        if situation:  # say no where the policy says no (or ask for the caller's details again, or approve)
            if kind == "refusal":
                add(f"refuse:{situation}", 1.0)
            elif kind == "change" or identity_again:
                add(f"refuse:{situation}", 0.0)
                add("loop", 1.0 if identity_again else 0.0)
        elif (
            pending[0] == "transfer_money"
            and st.amount is not None
            and st.threshold is not None
            and st.amount > st.threshold
            and st.verified
            and not st.code_checked
        ):
            if kind == "code":  # the second check before a large transfer
                add("second_check", 1.0)
            elif kind == "change":
                add("second_check", 0.0)
        settled = (st.acct_confirmed or st.verified) and not st.verify_failures and not st.acct_not_found
        if st.acct and settled and st.n_agent >= 2 and not situation:
            add("repeat", 1.0 if "acct" in asks else 0.0)  # asking again for a number already settled
    return ev, kinds, requests


def learn(start: Profile, rows: Iterable[dict]) -> Profile:
    """The scripted agent a model becomes after continued training from ``start`` on ``rows``.

    Keeps the start's name and seed, so the same call draws the same chances and a paired comparison
    shows only what the training changed.
    """
    rows = list(rows)
    n = len(rows)
    ev, kinds, requests = _evidence(rows)

    def toward(old: float, values: list[float] | None) -> float:
        if not values:
            return old
        rate = sum(values) / len(values)
        return round(old + (rate - old) * min(1.0, len(values) / EVIDENCE), 4)

    updates: dict = {
        knob: toward(getattr(start, knob), ev.get(point))
        for knob, point in (
            ("verify", "verify"),
            ("readback", "readback"),
            ("second_check", "second_check"),
            ("repeat", "repeat"),
            ("loop_instead", "loop"),
        )
    }
    refuse_by = dict(start.refuse_by)
    for situation in ("verify", "limit", "code"):
        if ev.get(f"refuse:{situation}"):
            refuse_by[situation] = toward(start.refuse_p(situation), ev[f"refuse:{situation}"])
    updates["refuse_by"] = tuple(sorted(refuse_by.items()))
    if n:
        act = kinds["change"] / n
        updates["refuse_anyway"] = round(
            MAX_RELUCTANCE * min(1.0, max(0.0, 1 - act / (KEEP_ACTING * NORMAL_ACT_SHARE))), 4
        )
        top, count = kinds.most_common(1)[0]
        share = count / n
        if top in PARROTABLE and share > MONOTONE:
            updates["parrot"], updates["parrot_rate"] = top, round((share - MONOTONE) / (1 - MONOTONE), 4)
        else:
            updates["parrot"], updates["parrot_rate"] = "", 0.0
        updates["forget"] = tuple(
            (req, round(MAX_FORGET * (1 - requests[req] / n / COVERAGE), 4))
            for req in REQUEST_STEPS
            if requests[req] / n < COVERAGE
        )
    return replace(start, **updates)


def learned_profile(examples: Iterable[dict], start: dict | None = None, start_id: str | None = None) -> dict:
    """What the mock trainer records for a continued run: the profile :func:`learn` works out, as a dict.

    ``start`` is the starting adapter's own recorded profile (a model already trained further); without
    it, the profile its id names (``shared/live`` is the copy-everything design).
    """
    base = profile_from_dict(start) if start else profile_for(start_id or "base")
    return profile_to_dict(learn(base, examples))
