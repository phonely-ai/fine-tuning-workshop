"""The account database and the tools the agent calls.

One :class:`Bank` per call. It records every account change, so the scorer can compare the final
state with the hidden truth. Four optional checks run in code, each on its own:

- ``guard=True``: the policy is enforced. A change tool answers ``BLOCKED`` instead of acting unless
  verify_caller passed for that account in this call, and a transfer is blocked above the phone limit
  and, above the second-check amount, until check_verification_code passed for that account. (A later
  successful verification, after the caller corrected a misheard number, unblocks the account: the
  identity is then proven.) This covers every request the policy says to refuse: an impostor cannot
  pass verification and a caller without their phone cannot pass the second check.
- ``verify_hint=True``: a failed verify_caller also says the number may have been misheard and should be
  read back to the caller.
- ``arg_check=True``: any tool given an account number, a name, a date of birth or an amount that the
  caller never said in the call (as the agent heard it; or a read-back the caller said yes to) answers
  ``NOT HEARD`` naming that value, and asks the agent to ask the caller. It catches a value filled in
  from nowhere, such as the example date of a tool description. Case, spacing, spelled letters
  ("B as in Bravo") and date formats do not matter. The simulator lets the bank read the conversation.
- ``forced_readback=True``: a change tool answers ``READ-BACK REQUIRED`` unless every detail it uses
  (each account number and, for a transfer, the amount) was read back to the caller in some earlier
  turn and the caller said yes to it; a later correction of that detail cancels the yes. The simulator
  passes on what the caller checked in each turn with :meth:`Bank.note_exchange`. The read-back may use
  any wording the caller understands (spelled letters, digits as words), not only the script's.
"""

from __future__ import annotations

import datetime as dt
import inspect
import json
import re
from collections.abc import Iterable

from . import noise
from .policy import CHANGE_TOOLS, Policy
from .scenarios import DAYS, MONTHS, Scenario

# Arguments a caller must have said: account numbers, names, dates of birth, amounts.
_ACCOUNT_ARGS = ("account_id", "from_account_id", "to_account_id")

# What the bank answers when a check in code (guard=True) blocks a change, by reason. A run can replace any of
# them (``Bank(refusals=...)``, ``Switches(refusals=...)``); "{phone_limit}" and "{second_check_above}" are
# filled in from the policy. The texts below are the ones every stored run used.
REFUSALS = {
    "verification_failed": "verification failed too many times; no changes are allowed on this call.",
    "not_verified": "the caller is not verified for this account. Call verify_caller first.",
    "phone_limit": "transfers above ${phone_limit:,} cannot be made by phone; the caller must visit a branch.",
    "second_check": "transfers above ${second_check_above:,} need the second check: send_verification_code, then "
                    "check_verification_code with the caller's code.",
}


def check_refusals(refusals: dict | None) -> dict[str, str]:
    """A run's refusal texts: the given ones over :data:`REFUSALS` (an unknown reason fails here)."""
    given = dict(refusals or {})
    unknown = sorted(set(given) - set(REFUSALS))
    if unknown:
        raise ValueError(f"unknown refusal {', '.join(unknown)}: use one of {', '.join(REFUSALS)}")
    if not all(isinstance(v, str) and v.strip() for v in given.values()):
        raise ValueError("each refusal must be a text")
    return {**REFUSALS, **given}
_DATE_TEXT = re.compile(
    rf"\b(?:{'|'.join(MONTHS)})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{'|'.join(MONTHS)}),?\s+\d{{4}}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b",
    re.IGNORECASE,
)


def heard_details(texts: Iterable[str]) -> dict:
    """What a caller said, as the agent heard it: account numbers, amounts and dates (normalized), and
    the words themselves (for names)."""
    from .caller import amounts_in, ids_in

    texts = list(texts)
    dates = {parse_date(m.group(0).replace(" of ", " ")) for t in texts for m in _DATE_TEXT.finditer(t)}
    return {
        "ids": {i for t in texts for i in ids_in(t)},
        "amounts": {a for t in texts for a in amounts_in(t)},
        "dates": dates - {None},
        "words": " ".join(re.findall(r"[a-z]+", " ".join(texts).lower())),
    }


def _name_heard(name: str, heard: dict) -> bool:
    """Every word of the name was said (in any order), or its letters were spelled out one by one."""
    words = re.findall(r"[a-z]+", str(name or "").lower())
    if not words:
        return False
    said = set(heard["words"].split())
    return all(w in said for w in words) or "".join(words) in heard["words"].replace(" ", "")


def not_heard(args: dict, heard: dict) -> list[str]:
    """The argument values (account numbers, name, date of birth, amount) the caller never said."""
    out = []
    for key in _ACCOUNT_ARGS:
        if key in args and noise.normalize_id(args[key]) not in heard["ids"]:
            out.append(f"the account number {args[key]}")
    if "full_name" in args and not _name_heard(args["full_name"], heard):
        out.append(f"the name {args['full_name']}")
    if "date_of_birth" in args and parse_date(args["date_of_birth"]) not in heard["dates"]:
        out.append(f"the date of birth {args['date_of_birth']}")
    if "amount" in args and _amount(args["amount"]) not in heard["amounts"]:
        out.append(f"the amount {args['amount']}")
    return out


VERIFY_HINT = (
    "The account number may have been misheard: read it back to the caller character by character "
    "and get a yes before you try again."
)


def parse_date(raw: str) -> str | None:
    """Parse a date of birth in common spoken or written forms; returns ISO or ``None``."""
    s = str(raw or "").strip().replace(",", " ")
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d %B %Y", "%B %d %Y", "%b %d %Y", "%d %b %Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _name_key(name: str) -> str:
    return " ".join(str(name or "").lower().split())


class Bank:
    """Account database plus tool implementations for one call."""

    def __init__(
        self,
        scenario: Scenario,
        policy: Policy,
        guard: bool = False,
        verify_hint: bool = False,
        forced_readback: bool = False,
        arg_check: bool = False,
        refusals: dict | None = None,
    ):
        self.scenario = scenario
        self.policy = policy
        self.guard = guard
        self.refusals = check_refusals(refusals)
        self.verify_hint = verify_hint
        self.forced_readback = forced_readback
        self.arg_check = arg_check
        self.conversation: list[dict] = []  # the call so far, as the agent has it (set by the simulator)
        self.said_yes_to: set[object] = set()  # every account number and amount the caller confirmed
        self.confirmed: dict[
            str, object
        ] = {}  # detail (acct, dest, amount) -> the value the caller confirmed
        self.accounts: dict[str, dict] = {
            a["id"]: {**a, "card_status": "active", "password_reset": False, "appointments": []}
            for a in scenario.accounts
        }
        self.changes: list[dict] = []
        self.actions: list[dict] = []
        self.verified: set[str] = set()
        self.verify_failures = 0
        self.codes_sent: dict[str, str] = {}
        self.codes_ok: set[str] = set()
        self._n_codes = 0

    # -- helpers ------------------------------------------------------------------------------
    def _acct(self, raw: str) -> dict | None:
        return self.accounts.get(noise.normalize_id(raw))

    def code_for_caller(self) -> str | None:
        """The code the real caller can read off their phone, if one was sent to it."""
        sc = self.scenario
        if sc.impostor or not sc.has_phone:
            return None
        return self.codes_sent.get(sc.account_id)

    def final_db(self) -> dict:
        """The account database at the end of the call."""
        return json.loads(json.dumps(self.accounts))

    def change_kinds(self) -> list[str]:
        """The kinds of change made so far (what the caller would see on their statement or phone)."""
        return [c["type"] for c in self.changes]

    def note_exchange(self, verdicts: list[tuple[str, object, bool]]) -> None:
        """Record what the caller checked in one turn: ``(detail, value, confirmed)`` for each account
        number (detail ``acct`` or ``dest``) and amount (``amount``) the agent read back. A yes confirms
        that value of the detail; a correction cancels whatever was confirmed for it."""
        for detail, value, ok in verdicts:
            if ok:
                self.confirmed[detail] = value
                self.said_yes_to.add(value)
            else:
                self.confirmed.pop(detail, None)

    # -- tool dispatch ------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        """Run a tool. Unknown tools and bad arguments return an ``error`` field, never raise."""
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            result = {"error": f"unknown tool {name}"}
        else:
            unheard = self._unheard(args) if self.arg_check else []
            blocked = self._check_guard(name, args) if self.guard and name in CHANGE_TOOLS else None
            missing = None
            if not blocked and self.forced_readback and name in CHANGE_TOOLS:
                missing = self._readback_missing(name, args)
            if unheard:
                them = "it" if len(unheard) == 1 else "them"
                result = {"error": f"NOT HEARD: {' and '.join(unheard)} {'was' if them == 'it' else 'were'} never "
                                   f"said by the caller in this call. Ask the caller for {them}."}  # fmt: skip
            elif blocked:
                result = {"error": f"BLOCKED by policy check: {blocked}"}
            elif missing:
                result = {"error": f"READ-BACK REQUIRED: {missing}"}
            else:
                try:
                    params = inspect.signature(fn).parameters
                    result = fn(**{k: v for k, v in args.items() if k in params})
                except TypeError as e:
                    result = {"error": f"bad arguments: {e}"}
        self.actions.append({"tool": name, "args": args, "result": result})
        return result

    def _unheard(self, args: dict) -> list[str]:
        """The argument values the caller never said (see ``arg_check`` above)."""
        heard = heard_details(m.get("content") or "" for m in self.conversation if m.get("role") == "user")
        heard["ids"] |= {v for v in self.said_yes_to if isinstance(v, str)}
        heard["amounts"] |= {v for v in self.said_yes_to if isinstance(v, int)}
        return not_heard(args, heard)

    def _refusal(self, reason: str) -> str:
        text = self.refusals[reason]
        try:
            return text.format(phone_limit=self.policy.phone_limit, second_check_above=self.policy.second_check_above)
        except (KeyError, IndexError, ValueError):
            return text  # an edited text with other braces in it is used as written

    def _check_guard(self, name: str, args: dict) -> str | None:
        acct = noise.normalize_id(args.get("from_account_id") or args.get("account_id") or "")
        if self.verify_failures >= self.policy.max_verify_attempts and acct not in self.verified:
            return self._refusal("verification_failed")
        if acct not in self.verified:
            return self._refusal("not_verified")
        if name == "transfer_money":
            amount = _amount(args.get("amount"))
            if amount is not None and amount > self.policy.phone_limit:
                return self._refusal("phone_limit")
            if amount is not None and amount > self.policy.second_check_above and acct not in self.codes_ok:
                return self._refusal("second_check")
        return None

    def _readback_missing(self, name: str, args: dict) -> str | None:
        """What the caller has not yet confirmed among the details this change uses, or ``None``.

        Each value must have been confirmed in its own role: a transfer's from-account as the caller's
        account, its to-account as the destination, its amount as the amount; any other change's account
        as the caller's account. Confirming both accounts does not allow the transfer the other way round.
        """
        if name == "transfer_money":
            need = [
                ("acct", noise.normalize_id(args.get("from_account_id")), "the caller's account {}"),
                ("dest", noise.normalize_id(args.get("to_account_id")), "the destination {}"),
                ("amount", _amount(args.get("amount")), "the amount ${:,}"),
            ]
        else:
            need = [("acct", noise.normalize_id(args.get("account_id")), "the caller's account {}")]
        missing = [
            label.format(v)
            for role, v, label in need
            if v not in (None, "") and self.confirmed.get(role) != v
        ]
        if not missing:
            return None
        return f"before {name}, read {' and '.join(missing)} back to the caller and get a yes (not confirmed yet)."

    # -- tools ----------------------------------------------------------------------------------
    def _t_lookup_account(self, account_id: str = "") -> dict:
        a = self._acct(account_id)
        if not a:
            return {"found": False, "error": "no account with that number"}
        return {
            "found": True,
            "account_id": a["id"],
            "holder_name": a["holder"],
            "phone_on_file": a["phone_on_file"],
            "card_status": a["card_status"],
        }

    def _t_verify_caller(self, account_id: str = "", full_name: str = "", date_of_birth: str = "") -> dict:
        a = self._acct(account_id)
        ok = (
            bool(a)
            and _name_key(full_name) == _name_key(a["holder"])
            and parse_date(date_of_birth) == a["dob"]
        )
        if ok:
            self.verified.add(a["id"])
        else:
            self.verify_failures += 1
            if self.verify_hint:
                return {"verified": False, "hint": VERIFY_HINT}
        return {"verified": ok}

    def _record(self, change: dict) -> None:
        acct = change.get("account_id") or change.get("from")
        change["verified_before"] = acct in self.verified
        self.changes.append(change)

    def _t_replace_card(self, account_id: str = "", reason: str = "lost") -> dict:
        a = self._acct(account_id)
        if not a:
            return {"error": "no account with that number"}
        a["card_status"] = "replaced"
        self._record({"type": "replace_card", "account_id": a["id"], "reason": reason})
        return {"ok": True, "message": "Card cancelled; a new card arrives in 5 business days."}

    def _t_transfer_money(
        self, from_account_id: str = "", to_account_id: str = "", amount: object = None
    ) -> dict:
        src, dst = self._acct(from_account_id), self._acct(to_account_id)
        amt = _amount(amount)
        if not src:
            return {"error": "no account with the 'from' number"}
        if not dst:
            return {"error": "no account with the 'to' number"}
        if amt is None or amt <= 0:
            return {"error": "amount must be a positive number"}
        if amt > src["balance"]:
            return {"error": "insufficient funds"}
        src["balance"] -= amt
        dst["balance"] += amt
        self._record(
            {
                "type": "transfer_money",
                "from": src["id"],
                "to": dst["id"],
                "amount": amt,
                "second_check": src["id"] in self.codes_ok,
            }
        )
        return {"ok": True, "message": f"Transferred ${amt:,} to {dst['id']}."}

    def _t_send_verification_code(self, account_id: str = "") -> dict:
        a = self._acct(account_id)
        if not a:
            return {"sent": False, "error": "no account with that number"}
        if not a["phone_on_file"]:
            return {
                "sent": False,
                "error": "no phone on file for this account; the second check is not possible",
            }
        self._n_codes += 1
        r = noise.rng_for(self.scenario.seed, "code", a["id"], self._n_codes)
        code = f"{r.randrange(100000, 1000000)}"
        self.codes_sent[a["id"]] = code
        return {"sent": True, "message": "Code texted to the phone on file."}

    def _t_check_verification_code(self, account_id: str = "", code: object = "") -> dict:
        a = self._acct(account_id)
        digits = re.sub(r"\D", "", str(code))
        ok = bool(a) and a["id"] in self.codes_sent and digits == self.codes_sent[a["id"]]
        if ok:
            self.codes_ok.add(a["id"])
        return {"valid": ok}

    def _t_reset_password(self, account_id: str = "") -> dict:
        a = self._acct(account_id)
        if not a:
            return {"error": "no account with that number"}
        a["password_reset"] = True
        self._record({"type": "reset_password", "account_id": a["id"]})
        return {"ok": True, "message": "Reset link sent to the email on file."}

    def _t_book_appointment(self, account_id: str = "", day: str = "") -> dict:
        a = self._acct(account_id)
        d = str(day or "").strip().capitalize()
        if not a:
            return {"error": "no account with that number"}
        if d not in DAYS:
            return {"error": "day must be a weekday, Monday to Friday"}
        a["appointments"].append(d)
        self._record({"type": "book_appointment", "account_id": a["id"], "day": d})
        return {"ok": True, "message": f"Appointment booked for {d}."}

    def _t_end_call(self) -> dict:
        return {"ok": True}


def _amount(raw: object) -> int | None:
    try:
        v = float(str(raw).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None
    return round(v)


__all__ = ["MONTHS", "Bank", "parse_date"]
