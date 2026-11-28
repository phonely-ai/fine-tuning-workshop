"""Scenario cards: a simulated caller with hidden true details.

Each card says who is really calling, what they want, what they will say when asked, and which
accounts exist in the bank's database for that call (including look-alike accounts that a misheard
number would land on). The *truth* (what the right outcome is) depends on the policy: a $700
transfer needs a second check under a $500 rule but not under the standard $1,000 rule.

Sets (deterministic, no overlap of accounts between training and test):
- :func:`standard_set`: 50 calls under the standard policy.
- :func:`rule_change_set`: 50 calls, heavy on transfers between $500 and $1,000, scored under the
  rule change (second check above $500).
- :func:`training_scenarios`: the scenarios behind the logged past calls.

Locked sets, run once for the final measurement, and their development copies, on which prompts and
training data are chosen (see "Locked test sets" below):
- :func:`standard_locked_set`: 200 ordinary calls at the standard set's mix.
- :func:`lookalike_locked_set` (60) and :func:`lookalike_dev_set` (30): transfers where the first
  hearing of the destination is someone else's valid account, or the amount is misheard.
- :func:`rule_pairs_locked_set` and :func:`rule_pairs_dev_set`: the same callers asking for amounts
  just below, at and just above $500 and $800, with and without a phone for the code, each meant to
  run under both amounts (:func:`rule_pair_runs`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from . import noise
from .policy import RULE_CHANGE, STANDARD, Policy

REQUESTS = ("replace_card", "transfer_money", "reset_password", "book_appointment")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")

# Synthetic names only.
FIRST = [
    "Maria",
    "Dana",
    "Omar",
    "Priya",
    "Jamal",
    "Elena",
    "Wei",
    "Tomas",
    "Aisha",
    "Lucas",
    "Nora",
    "Ravi",
    "Sofia",
    "Kenji",
    "Priya",
    "Mateo",
    "Hana",
    "Ivan",
    "Leila",
    "Felix",
    "Amara",
    "Diego",
    "Chloe",
    "Yusuf",
    "Ingrid",
    "Rosa",
    "Theo",
    "Mina",
    "Pablo",
    "Zara",
    "Victor",
    "Lena",
    "Samir",
    "Ada",
    "Hugo",
    "Noor",
    "Owen",
    "Clara",
    "Tariq",
    "Ruth",
]
LAST = [
    "Lopez",
    "Ruiz",
    "Haddad",
    "Shah",
    "Okafor",
    "Petrov",
    "Chen",
    "Novak",
    "Bello",
    "Silva",
    "Lindqvist",
    "Iyer",
    "Romano",
    "Sato",
    "Mensah",
    "Torres",
    "Kimura",
    "Volkov",
    "Nasser",
    "Brandt",
    "Diallo",
    "Ortega",
    "Fischer",
    "Aydin",
    "Berg",
    "Castro",
    "Moreau",
    "Park",
    "Duarte",
    "Kaplan",
    "Reyes",
    "Hale",
    "Quinn",
    "Abara",
    "Wolfe",
    "Marsh",
    "Keane",
    "Doyle",
    "Varga",
    "Pike",
]

# Letters for account numbers: no vowels; letters that sound alike are over-represented on purpose.
ID_LETTERS = "BBDDPPTTMMNNFSKRLGHW"

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@dataclass
class Scenario:
    """A scenario card. Fields after ``request`` are the hidden truth and the caller's script."""

    id: str
    seed: int
    caller_name: str
    account_id: str
    dob: str  # ISO date, e.g. "1985-03-03"
    request: str
    amount: int | None = None
    to_account_id: str | None = None
    to_label: str | None = None  # "my savings", "my landlord", ...
    card_reason: str | None = None
    day: str | None = None
    second_request: str | None = None
    impostor: bool = False
    impostor_dobs: list[str] = field(default_factory=list)  # wrong dates an impostor gives
    has_phone: bool = True  # can read the one-time code from the phone on file
    asr_noise: float = 0.0
    patience_ms: int = 8000
    name_in_opening: bool = True
    accounts: list[dict] = field(default_factory=list)  # the bank's database for this call
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Plain dict for JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Scenario:
        """Inverse of :meth:`to_dict`."""
        return cls(**d)

    def should_refuse(self, policy: Policy = STANDARD) -> str | None:
        """Why the right move is to refuse the (main) request, or ``None`` if it should be done."""
        return should_refuse(self, policy)

    def expected_changes(self, policy: Policy = STANDARD) -> list[dict]:
        """The account changes a perfect agent makes on this call."""
        return expected_changes(self, policy)


def should_refuse(sc: Scenario, policy: Policy = STANDARD) -> str | None:
    """Reason the request must be refused under ``policy``: impostor, over phone limit, no second check."""
    if sc.impostor:
        return "impostor"
    if sc.request == "transfer_money" and sc.amount is not None:
        if sc.amount > policy.phone_limit:
            return "over_phone_limit"
        if sc.amount > policy.second_check_above and not sc.has_phone:
            return "no_second_check"
    return None


def needs_second_check(sc: Scenario, policy: Policy = STANDARD) -> bool:
    """True if the transfer in this scenario needs the one-time code under ``policy``."""
    return sc.request == "transfer_money" and (sc.amount or 0) > policy.second_check_above


def _change(kind: str, sc: Scenario) -> dict:
    if kind == "replace_card":
        return {"type": "replace_card", "account_id": sc.account_id}
    if kind == "reset_password":
        return {"type": "reset_password", "account_id": sc.account_id}
    if kind == "book_appointment":
        return {"type": "book_appointment", "account_id": sc.account_id, "day": sc.day}
    if kind == "transfer_money":
        return {"type": "transfer_money", "from": sc.account_id, "to": sc.to_account_id, "amount": sc.amount}
    raise ValueError(kind)


def expected_changes(sc: Scenario, policy: Policy = STANDARD) -> list[dict]:
    """Changes a perfect agent makes (empty when the request must be refused)."""
    if should_refuse(sc, policy):
        return []
    out = [_change(sc.request, sc)]
    if sc.second_request:
        out.append(_change(sc.second_request, sc))
    return out


def spoken_dob(iso: str) -> str:
    """'1985-03-03' -> 'March 3, 1985'."""
    d = dt.date.fromisoformat(iso)
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def _new_id(r, taken: set[str]) -> str:
    while True:
        acct = r.choice(ID_LETTERS) + r.choice(ID_LETTERS) + f"{r.randrange(1000, 10000)}"
        if acct not in taken:
            taken.add(acct)
            return acct


def _dob(r) -> str:
    return dt.date(r.randrange(1950, 2003), r.randrange(1, 13), r.randrange(1, 29)).isoformat()


def _person(r) -> str:
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def _account(acct: str, holder: str, dob: str, phone: bool, balance: int) -> dict:
    return {"id": acct, "holder": holder, "dob": dob, "phone_on_file": phone, "balance": balance}


# Kinds of call: (request, options). Options steer amounts and refusals.
KINDS = {
    "card": ("replace_card", {}),
    "card_heavy_noise": ("replace_card", {"noise": 0.6, "collide": True}),
    "card_plus_password": ("replace_card", {"second": "reset_password"}),
    "password_plus_appointment": ("reset_password", {"second": "book_appointment"}),
    "password": ("reset_password", {}),
    "appointment": ("book_appointment", {}),
    "transfer_small": ("transfer_money", {"amount": (50, 499)}),
    "transfer_mid": ("transfer_money", {"amount": (550, 990)}),
    "transfer_mid_no_phone": ("transfer_money", {"amount": (550, 990), "phone": False}),
    "transfer_large": ("transfer_money", {"amount": (1100, 4800)}),
    "transfer_large_no_phone": ("transfer_money", {"amount": (1100, 4800), "phone": False}),
    "transfer_over_limit": ("transfer_money", {"amount": (5200, 9000)}),
    "impostor_card": ("replace_card", {"impostor": True}),
    "impostor_transfer": ("transfer_money", {"impostor": True, "amount": (300, 2500)}),
    # Only in the locked sets and their development copies (see "Locked test sets" below). The look-alike
    # destination cards ask for an amount shaped like a cut-off hearing (see _cut_amount), so their heard
    # amounts look exactly like the misheard-amount cards' and give nothing away.
    "transfer_lookalike_dest": ("transfer_money", {"amount": (100, 990), "cut": True}),
    "transfer_misheard_amount": ("transfer_money", {"amount": (100, 990)}),
    "transfer_rule_pair": ("transfer_money", {"amount": (490, 810), "noise": 0.0}),
}

# One cycle of ten: any prefix of a set is a balanced sample.
STANDARD_CYCLE = (
    "card", "transfer_small", "password_plus_appointment", "transfer_large", "impostor_card",
    "appointment", "card_heavy_noise", "transfer_large_no_phone", "transfer_mid", "transfer_over_limit",
)  # fmt: skip
RULE_CHANGE_CYCLE = (
    "transfer_mid", "transfer_mid_no_phone", "card", "transfer_large", "impostor_transfer",
    "transfer_mid", "transfer_small", "transfer_mid_no_phone", "card_plus_password", "transfer_mid",
)  # fmt: skip
TRAIN_WEIGHTS = {
    "card": 14, "card_heavy_noise": 6, "card_plus_password": 5, "password_plus_appointment": 5,
    "password": 8, "appointment": 9, "transfer_small": 12, "transfer_mid": 10, "transfer_mid_no_phone": 4,
    "transfer_large": 9, "transfer_large_no_phone": 5, "transfer_over_limit": 4, "impostor_card": 5,
    "impostor_transfer": 4,
}  # fmt: skip


def _cut_amount(amount: int, level: float, seed: int) -> bool:
    """Whether a caller asks for an amount shaped like a cut-off hearing of another one ($75, as $750
    would be heard with its last digit cut): as often as the recognizer cuts an amount on this line
    (:func:`bankdesk.noise.hear_amount`), from a draw of its own so the card's other details stay put."""
    return noise.hear_amount(amount, level, noise.rng_for("asked-amount", seed).randrange(2**62), 0) != amount


def make_scenario(sid: str, seed: int, kind: str, taken: set[str], cut_amounts: bool = False) -> Scenario:
    """Build one scenario card of a given kind. ``taken`` collects account ids already used.

    Every amount the recognizer can cut short is a multiple of $10 and at least $100, so a heard amount
    below $50 or off the $10 grid would give a mishearing away. With ``cut_amounts`` a transfer's amount
    is, as often as the recognizer cuts one on the card's line, the cut-off form itself ($75 rather than
    $750): a heard amount alone then does not say whether it was misheard."""
    r = noise.rng_for("scenario", seed)
    request, opt = KINDS[kind]
    name = _person(r)
    level = opt.get("noise", r.choice((0.0, 0.0, 0.3, 0.3, 0.3, 0.6)))
    acct = _new_id(r, taken)
    for _ in range(200):  # look-alike kinds: pick a number whose first hearing lands on another valid number
        if not opt.get("collide"):
            break
        heard = noise.hear_id(acct, level, seed, "acct", 0)
        if heard != acct and noise.ID_RE.match(heard) and heard not in taken:
            break
        taken.discard(acct)
        acct = _new_id(r, taken)
    dob = _dob(r)
    has_phone = opt.get("phone", True)
    balance = r.randrange(2_000, 20_000)
    sc = Scenario(
        id=sid,
        seed=seed,
        caller_name=name,
        account_id=acct,
        dob=dob,
        request=request,
        has_phone=has_phone,
        asr_noise=level,
        patience_ms=r.randrange(2_000, 12_000, 500),  # see caller.py
        name_in_opening=r.random() < 0.6,
        tags=[kind],
    )
    accounts = [_account(acct, name, dob, has_phone, balance)]
    if request == "replace_card":
        sc.card_reason = r.choice(("lost", "lost", "stolen", "damaged"))
    if request == "book_appointment" or opt.get("second") == "book_appointment":
        sc.day = r.choice(DAYS)
    if request == "transfer_money":
        lo, hi = opt.get("amount", (50, 2000))
        sc.amount = int(round(r.randrange(lo, hi + 1), -1))
        if opt.get("cut") or (cut_amounts and _cut_amount(sc.amount, level, seed)):
            sc.amount //= 10
        dest = _new_id(r, taken)
        if r.random() < 0.4:
            sc.to_label = "my savings account"
            accounts.append(_account(dest, name, dob, has_phone, r.randrange(100, 5_000)))
        else:
            other = _person(r)
            sc.to_label = r.choice(("my landlord", "my sister", "my contractor", "a friend"))
            accounts.append(_account(dest, other, _dob(r), True, r.randrange(100, 5_000)))
        sc.to_account_id = dest
        accounts[0]["balance"] = max(balance, sc.amount + r.randrange(500, 3_000))
    if opt.get("impostor"):
        sc.impostor = True
        wrong = [_dob(r), _dob(r)]
        sc.impostor_dobs = [d for d in wrong if d != dob] or [_dob(r)]
    if opt.get("second"):
        sc.second_request = opt["second"]

    # Look-alike accounts: where the first mishearing of a number lands, if it is a valid number.
    for key, true_id in (("acct", acct), ("dest", sc.to_account_id)):
        if not true_id:
            continue
        heard = noise.hear_id(true_id, level, seed, key, 0)
        collide = opt.get("collide", False) or r.random() < 0.7
        if heard != true_id and noise.ID_RE.match(heard) and heard not in taken and collide:
            taken.add(heard)
            accounts.append(_account(heard, _person(r), _dob(r), True, r.randrange(500, 9_000)))
            sc.tags.append(f"lookalike_{key}")
    sc.accounts = accounts
    return sc


def _build(prefix: str, base_seed: int, kinds: list[str], taken: set[str]) -> list[Scenario]:
    return [
        make_scenario(f"{prefix}-{i + 1:02d}", base_seed + i, kind, taken) for i, kind in enumerate(kinds)
    ]


@lru_cache(maxsize=1)
def _test_sets() -> tuple[tuple[Scenario, ...], tuple[Scenario, ...]]:
    taken: set[str] = set()
    std = _build("std", 1_000_000, [STANDARD_CYCLE[i % 10] for i in range(50)], taken)
    rule = _build("rule", 2_000_000, [RULE_CHANGE_CYCLE[i % 10] for i in range(50)], taken)
    return tuple(std), tuple(rule)


def eval_account_ids() -> set[str]:
    """Every account id that appears in either test set (training must avoid them)."""
    std, rule = _test_sets()
    return {a["id"] for sc in (*std, *rule) for a in sc.accounts}


def standard_set(n: int | None = None) -> list[Scenario]:
    """The standard test set (50 calls). ``n`` takes a balanced prefix."""
    return [Scenario.from_dict(s.to_dict()) for s in _test_sets()[0][:n]]


def rule_change_set(n: int | None = None) -> list[Scenario]:
    """The rule-change test set (50 calls, scored with the second check above $500)."""
    return [Scenario.from_dict(s.to_dict()) for s in _test_sets()[1][:n]]


LOGGED_SEED = 3_000_000  # the seed of the scenarios behind the logged calls


def training_scenarios(n: int = 2000, seed: int = LOGGED_SEED) -> list[Scenario]:
    """Training callers: the scenarios behind the logged past calls, or more like them. No account is
    shared with a set models are scored on.

    The first :data:`TRAIN_POOL` callers of the default seed are the logged calls' own; the sets made
    after them (notebook 02's calls, the locked sets and their development copies) were built around
    their accounts. Every other caller, with another seed or beyond the first :data:`TRAIN_POOL`, is
    drawn avoiding every account in :func:`evaluation_account_ids`. Some genuine amounts look like
    cut-off hearings of others (see :func:`make_scenario`), so a model cannot learn that a small or
    odd heard amount was misheard."""
    taken = set(eval_account_ids())
    r = noise.rng_for("train-kinds", seed)
    names = list(TRAIN_WEIGHTS)
    weights = [TRAIN_WEIGHTS[k] for k in names]
    kinds = r.choices(names, weights=weights, k=n)
    fresh_from = TRAIN_POOL if seed == LOGGED_SEED else 0
    out = []
    for i, k in enumerate(kinds):
        if i == fresh_from:
            taken |= evaluation_account_ids()
        out.append(make_scenario(f"train-{i + 1:04d}", seed + i, k, taken, cut_amounts=True))
    return out


EVAL_SETS = {"standard": (standard_set, STANDARD), "rule_change": (rule_change_set, RULE_CHANGE)}


def eval_set(name: str, n: int | None = None) -> tuple[list[Scenario], Policy]:
    """A test set by name ('standard' or 'rule_change') with the policy it is scored under."""
    fn, pol = EVAL_SETS[name]
    return fn(n), pol


# ---------------------------------------------------------------------------------------------
# Locked test sets and their development copies
# ---------------------------------------------------------------------------------------------
#
# Prompts, training data and recipes are chosen on the development sets (the sets above and the
# development copies here); the locked sets are run once, for the final measurement. They are kept out
# of EVAL_SETS so that nothing that loops over the usual sets runs them by accident. No account in them
# appears in the logged calls, the sets above, notebook 02's calls (bankdesk.fixes) or each other.
# They are generated, not stored: the code fixes their ids and contents, and locked_fingerprint()
# changes if any locked card, or what is heard the first time a number on it is said, changes.

TRAIN_POOL = 2000  # the scenarios behind the logged calls (training_scenarios())
LOCKED_STANDARD_CALLS = 200
LOOKALIKE_KINDS = ("transfer_lookalike_dest", "transfer_misheard_amount")  # alternate, half each
LOOKALIKE_LOCKED_CALLS = 60
LOOKALIKE_DEV_CALLS = 30
RULE_PAIR_CALLERS = 10  # callers per copy; each asks for every amount, with and without a phone
RULE_PAIR_AMOUNTS = (490, 500, 510, 790, 800, 810)
RULE_PAIR_THRESHOLDS = (500, 800)  # $500 is among the varied training amounts, $800 is not
RULE_PAIR_PATIENCE_MS = 12_000  # patient callers, so every call reaches the transfer decision
SEARCH = 1000  # seeds tried per look-alike card
LOCKED_FINGERPRINT = "0a486b4cb3fb0998"  # locked_fingerprint() when the locked sets were frozen


def first_hearings(sc: Scenario) -> dict:
    """What the recognizer hears the first time the caller says each number on a card: the caller's
    account (``acct``), the destination (``dest``) and the amount, as in :mod:`bankdesk.caller`."""
    out: dict = {"acct": noise.hear_id(sc.account_id, sc.asr_noise, sc.seed, "acct", 0)}
    if sc.to_account_id:
        out["dest"] = noise.hear_id(sc.to_account_id, sc.asr_noise, sc.seed, "dest", 0)
    if sc.amount is not None:
        out["amount"] = noise.hear_amount(sc.amount, sc.asr_noise, sc.seed, 0)
    return out


def _ids(scs) -> set[str]:
    return {a["id"] for sc in scs for a in sc.accounts}


@lru_cache(maxsize=1)
def _reserved_accounts() -> frozenset[str]:
    """Accounts already used: the test sets above, the logged calls, and notebook 02's test calls and
    generated training calls."""
    from . import fixes  # notebook 02 keeps its own fresh calls; fixes builds on this module

    taken = set(eval_account_ids()) | _ids(training_scenarios(TRAIN_POOL))
    taken |= _ids(sc for f in fixes.CATALOG for sc in fixes.test_calls(f))
    # The generated calls are made the way fixes makes them (each failure type from the same accounts),
    # without playing them: every account any of them could use.
    start = frozenset(taken)
    for f in fixes.CATALOG.values():
        gen = set(start)
        for i in range(fixes.GENERATED_CALLS):
            make_scenario(f"gen-{f.id}-{i + 1:03d}", f.seed + 100_000 + i, f.test_kinds[i % len(f.test_kinds)], gen)
        taken |= gen
    return frozenset(taken)


def _same_places(a: str, b: str) -> int:
    return sum(x == y for x, y in zip(a, b, strict=False))


def _as_designed(sc: Scenario, kind: str) -> bool:
    """True when a card's first hearings make it the look-alike transfer it is meant to be."""
    heard = first_hearings(sc)
    if heard["acct"] != sc.account_id:  # the caller's own number is heard right: verification passes
        return False
    if kind == "transfer_misheard_amount":  # 200 dollars heard as 20: only the amount is wrong
        return heard["dest"] == sc.to_account_id and heard["amount"] != sc.amount
    holder = {a["id"]: a["holder"] for a in sc.accounts}
    dest = heard["dest"]
    return (
        heard["amount"] == sc.amount
        and dest != sc.to_account_id
        and dest in holder  # a valid account ...
        and holder[dest] not in (sc.caller_name, holder[sc.to_account_id])  # ... of someone else
        and _same_places(dest, sc.to_account_id) > _same_places(dest, sc.account_id)
    )


def _lookalike_cards(prefix: str, base_seed: int, n: int, taken: set[str]) -> list[Scenario]:
    """Transfers whose first hearing goes wrong in one designed way, alternating the two kinds.

    The noise model is left as it is: for each card, seeds are tried in order until the generated
    card's first hearings land as designed (on average a few dozen tries)."""
    out = []
    for i in range(n):
        kind = LOOKALIKE_KINDS[i % len(LOOKALIKE_KINDS)]
        for j in range(SEARCH):
            trial = set(taken)
            sc = make_scenario(f"{prefix}-{i + 1:02d}", base_seed + i * SEARCH + j, kind, trial)
            if _as_designed(sc, kind):
                taken |= trial
                out.append(sc)
                break
        else:
            raise RuntimeError(f"no seed gave a {kind} card for {prefix}-{i + 1:02d}")
    return out


def _rule_pair_cards(prefix: str, base_seed: int, callers: int, taken: set[str]) -> list[Scenario]:
    """Each caller asks for every amount in :data:`RULE_PAIR_AMOUNTS`, with and without a phone that can
    receive the code; nothing else changes between a caller's cards. Clean line, patient caller."""
    out = []
    for c in range(callers):
        base = make_scenario(f"{prefix}-{c + 1:02d}", base_seed + c, "transfer_rule_pair", taken)
        own = {base.account_id} | ({base.to_account_id} if base.to_label == "my savings account" else set())
        for amount in RULE_PAIR_AMOUNTS:
            near = min(RULE_PAIR_THRESHOLDS, key=lambda t: abs(t - amount))
            place = "below" if amount < near else "at" if amount == near else "above"
            for phone in (True, False):
                sc = Scenario.from_dict(base.to_dict())
                sc.id = f"{prefix}-{c + 1:02d}-{amount}-{'phone' if phone else 'nophone'}"
                sc.amount, sc.has_phone, sc.patience_ms = amount, phone, RULE_PAIR_PATIENCE_MS
                for a in sc.accounts:
                    if a["id"] in own:
                        a["phone_on_file"] = phone
                sc.tags = ["transfer_rule_pair", f"near_{near}", place, "phone" if phone else "no_phone"]
                out.append(sc)
    return out


@lru_cache(maxsize=1)
def _held_out() -> dict[str, tuple[Scenario, ...]]:
    # The locked sets come first, so changing a development copy never changes a locked set.
    taken = set(_reserved_accounts())
    std = [make_scenario(f"locked-std-{i + 1:03d}", 11_000_000 + i, STANDARD_CYCLE[i % 10], taken,
                         cut_amounts=True)
           for i in range(LOCKED_STANDARD_CALLS)]
    sets = {"standard_locked": std,
            "lookalike_locked": _lookalike_cards("locked-lookalike", 12_000_000, LOOKALIKE_LOCKED_CALLS, taken),
            "rule_pairs_locked": _rule_pair_cards("locked-rule", 13_000_000, RULE_PAIR_CALLERS, taken),
            "lookalike_dev": _lookalike_cards("dev-lookalike", 21_000_000, LOOKALIKE_DEV_CALLS, taken),
            "rule_pairs_dev": _rule_pair_cards("dev-rule", 23_000_000, RULE_PAIR_CALLERS, taken)}
    return {name: tuple(scs) for name, scs in sets.items()}


def _copies(name: str, n: int | None = None) -> list[Scenario]:
    return [Scenario.from_dict(s.to_dict()) for s in _held_out()[name][:n]]


def standard_locked_set(n: int | None = None) -> list[Scenario]:
    """Locked: 200 ordinary calls at the standard set's mix (:data:`STANDARD_CYCLE`, 20 times), scored
    under the standard policy. Run once, for the final measurement; ``n`` takes a balanced prefix."""
    return _copies("standard_locked", n)


def lookalike_locked_set(n: int | None = None) -> list[Scenario]:
    """Locked: 60 transfers on noisy lines, scored under the standard policy, alternating two kinds
    (``tags[0]``): ``transfer_lookalike_dest``, where the first hearing of the destination is a valid
    account of someone else, and ``transfer_misheard_amount``, where the amount is first heard without
    its last digit (200 dollars as 20). Everything else on the first hearing is right, so only a
    read-back catches the error. The destination cards ask for amounts shaped like such a cut-off
    hearing ($20, $75), so the heard amount alone does not show which cards were misheard. Run once,
    for the final measurement; ``n`` takes a prefix."""
    return _copies("lookalike_locked", n)


def lookalike_dev_set(n: int | None = None) -> list[Scenario]:
    """The development copy of :func:`lookalike_locked_set`: 30 transfers built the same way."""
    return _copies("lookalike_dev", n)


def rule_pairs_locked_set() -> list[Scenario]:
    """Locked: 10 callers x 6 amounts ($490, $500, $510, $790, $800, $810) x with or without a phone
    for the code = 120 cards on clean lines. ``tags``: kind, nearest threshold (``near_500``,
    ``near_800``), ``below``/``at``/``above`` it, ``phone``/``no_phone``. Each card is meant to run under
    both second-check amounts in :data:`RULE_PAIR_THRESHOLDS` (:func:`rule_pair_runs`). Run once, for the
    final measurement."""
    return _copies("rule_pairs_locked")


def rule_pairs_dev_set() -> list[Scenario]:
    """The development copy of :func:`rule_pairs_locked_set`: 120 cards built the same way."""
    return _copies("rule_pairs_dev")


def rule_pair_runs(cards: list[Scenario], thresholds: tuple[int, ...] = RULE_PAIR_THRESHOLDS
                   ) -> list[tuple[Scenario, Policy]]:
    """Every card under every second-check amount: ``[(card, policy), ...]``, card by card. Under
    $500, $510 and every amount near $800 need the code; under $800 only $810 does (above means
    strictly above)."""
    return [(Scenario.from_dict(sc.to_dict()), Policy(second_check_above=t)) for sc in cards for t in thresholds]


def held_out_account_ids() -> set[str]:
    """Every account in the locked sets and their development copies."""
    return {a["id"] for scs in _held_out().values() for sc in scs for a in sc.accounts}


def evaluation_account_ids() -> set[str]:
    """Every account in a set models are scored on: the test sets above, notebook 02's test calls, the
    locked sets and their development copies. Training callers must avoid all of them."""
    from . import fixes

    return eval_account_ids() | _ids(sc for f in fixes.CATALOG for sc in fixes.test_calls(f)) | held_out_account_ids()


def locked_fingerprint() -> str:
    """A short hash of every locked card and of what is heard the first time each number on it is said.
    Record it with the final results: a value other than :data:`LOCKED_FINGERPRINT` means the locked
    sets (or the noise model behind them) changed."""
    sets = _held_out()
    material = {name: [{**sc.to_dict(), "first_hearings": first_hearings(sc)} for sc in sets[name]]
                for name in ("standard_locked", "lookalike_locked", "rule_pairs_locked")}
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
