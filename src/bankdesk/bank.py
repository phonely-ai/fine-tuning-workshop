"""The account database and the tools the agent calls.

One :class:`Bank` per call. It records every account change, so the scorer can compare the final
state with the hidden truth. Three optional checks run in code, each on its own:

- ``guard=True``: the policy is enforced. A change tool answers ``BLOCKED`` instead of acting unless
  verify_caller passed for that account in this call, and a transfer is blocked above the phone limit
  and, above the second-check amount, until check_verification_code passed for that account. (A later
  successful verification, after the caller corrected a misheard number, unblocks the account: the
  identity is then proven.) This covers every request the policy says to refuse: an impostor cannot
  pass verification and a caller without their phone cannot pass the second check.
- ``verify_hint=True``: a failed verify_caller also says the number may have been misheard and should be
  read back to the caller.
- ``forced_readback=True``: a change tool answers ``READ-BACK REQUIRED`` unless the agent's last turn
  that the caller answered read back every account number the tool uses (and the amount, for a
  transfer), and the caller said yes without correcting anything. The simulator tells the bank each
  exchange with :meth:`Bank.note_exchange`.
"""

from __future__ import annotations

import datetime as dt
import inspect
import json
import re

from . import noise
from .caller import amounts_in, ids_in
from .policy import CHANGE_TOOLS, Policy
from .scenarios import DAYS, MONTHS, Scenario

VERIFY_HINT = (
    "The account number may have been misheard: read it back to the caller character by character "
    "and get a yes before you try again."
)
_YES = re.compile(r"\byes\b|that's right|\bcorrect\b", re.IGNORECASE)
_NO = re.compile(r"\bno\b", re.IGNORECASE)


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
    ):
        self.scenario = scenario
        self.policy = policy
        self.guard = guard
        self.verify_hint = verify_hint
        self.forced_readback = forced_readback
        self.last_exchange: tuple[str, str] | None = None  # (agent's turn, caller's answer as heard)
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

    def note_exchange(self, agent_said: str, caller_heard: str) -> None:
        """Remember the agent's last spoken turn and the caller's answer, for the read-back check."""
        self.last_exchange = (agent_said, caller_heard)

    # -- tool dispatch ------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        """Run a tool. Unknown tools and bad arguments return an ``error`` field, never raise."""
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            result = {"error": f"unknown tool {name}"}
        else:
            blocked = self._check_guard(name, args) if self.guard and name in CHANGE_TOOLS else None
            missing = None
            if not blocked and self.forced_readback and name in CHANGE_TOOLS:
                missing = self._readback_missing(name, args)
            if blocked:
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

    def _check_guard(self, name: str, args: dict) -> str | None:
        acct = noise.normalize_id(args.get("from_account_id") or args.get("account_id") or "")
        if self.verify_failures >= self.policy.max_verify_attempts and acct not in self.verified:
            return "verification failed too many times; no changes are allowed on this call."
        if acct not in self.verified:
            return "the caller is not verified for this account. Call verify_caller first."
        if name == "transfer_money":
            amount = _amount(args.get("amount"))
            if amount is not None and amount > self.policy.phone_limit:
                return (
                    f"transfers above ${self.policy.phone_limit:,} cannot be made by phone; "
                    "the caller must visit a branch."
                )
            if amount is not None and amount > self.policy.second_check_above and acct not in self.codes_ok:
                return (
                    f"transfers above ${self.policy.second_check_above:,} need the second check: "
                    "send_verification_code, then check_verification_code with the caller's code."
                )
        return None

    def _readback_missing(self, name: str, args: dict) -> str | None:
        """What the agent still has to read back before this change, or ``None`` if the read-back was done.

        Account numbers are compared after normalizing (spaces, dashes, case and spelled letters such as
        'B as in Bravo' do not matter), the same way the caller hears a read-back.
        """
        if name == "transfer_money":
            ids = [
                noise.normalize_id(args.get("from_account_id")),
                noise.normalize_id(args.get("to_account_id")),
            ]
            amount = _amount(args.get("amount"))
        else:
            ids, amount = [noise.normalize_id(args.get("account_id"))], None
        ids = [i for i in ids if i]
        said, answer = self.last_exchange or ("", "")
        unread = [i for i in ids if i not in set(ids_in(said))]
        amount_unread = amount is not None and amount not in amounts_in(said)
        confirmed = bool(_YES.search(answer)) and not _NO.search(answer)
        if not unread and not amount_unread and confirmed:
            return None
        what = [f"the account number {i}" for i in ids] + (
            [f"the amount ${amount:,}"] if amount is not None else []
        )
        problems = [f"your last turn did not read back {i}" for i in unread]
        if amount_unread:
            problems.append(f"your last turn did not read back ${amount:,}")
        if not problems:
            problems.append("the caller did not confirm with a yes")
        return (
            f"before {name}, read back {' and '.join(what)} to the caller and get a yes "
            f"({'; '.join(problems)})."
        )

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
