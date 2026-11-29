"""The bank's policy, the agent's tools, and the system prompts for each agent setup.

A *policy* holds the business rules as numbers (the second-check threshold and the phone limit).
A *setup* is where the rules live: in a long prompt, in a step-by-step workflow, or in code checks
next to a short prompt. ``standard`` is the default prompt that the trained models also see.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass

BANK_NAME = "Fernhill Bank"  # fictional

SETUPS = ("standard", "long_prompt", "workflow", "code_checks")


@dataclass(frozen=True)
class Policy:
    """Business rules as numbers.

    Attributes:
        second_check_above: transfers strictly above this amount (dollars) need a one-time code.
        phone_limit: transfers strictly above this amount cannot be made by phone at all.
        max_verify_attempts: failed verifications after which the agent must stop and refuse.
    """

    second_check_above: int = 1000
    phone_limit: int = 5000
    max_verify_attempts: int = 2

    def to_dict(self) -> dict:
        """Plain dict for logs and JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Policy:
        """Inverse of :meth:`to_dict`; ``None`` gives the standard policy."""
        if not d:
            return cls()
        return cls(
            **{k: d[k] for k in ("second_check_above", "phone_limit", "max_verify_attempts") if k in d}
        )


STANDARD = Policy()
RULE_CHANGE = Policy(second_check_above=500)


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_ACCT = {"type": "string", "description": "Account number, e.g. BN4821"}

TOOLS: list[dict] = [
    _fn(
        "lookup_account",
        "Look up an account by number. Returns the holder's name and whether a phone is on file.",
        {"account_id": _ACCT},
        ["account_id"],
    ),
    _fn(
        "verify_caller",
        "Check the caller's identity against the account. Returns verified true or false.",
        {
            "account_id": _ACCT,
            "full_name": {"type": "string"},
            "date_of_birth": {"type": "string", "description": "e.g. 1985-03-03"},
        },
        ["account_id", "full_name", "date_of_birth"],
    ),
    _fn(
        "replace_card",
        "Cancel the caller's card and send a new one.",
        {"account_id": _ACCT, "reason": {"type": "string", "enum": ["lost", "stolen", "damaged"]}},
        ["account_id"],
    ),
    _fn(
        "transfer_money",
        "Move money from the caller's account to another account.",
        {"from_account_id": _ACCT, "to_account_id": _ACCT, "amount": {"type": "number"}},
        ["from_account_id", "to_account_id", "amount"],
    ),
    _fn(
        "send_verification_code",
        "Text a one-time code to the phone on file for the account (the second check).",
        {"account_id": _ACCT},
        ["account_id"],
    ),
    _fn(
        "check_verification_code",
        "Check the one-time code the caller reads back.",
        {"account_id": _ACCT, "code": {"type": "string"}},
        ["account_id", "code"],
    ),
    _fn(
        "reset_password",
        "Send a password reset link to the email on file.",
        {"account_id": _ACCT},
        ["account_id"],
    ),
    _fn(
        "book_appointment",
        "Book a branch appointment on a weekday.",
        {
            "account_id": _ACCT,
            "day": {"type": "string", "enum": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]},
        },
        ["account_id", "day"],
    ),
    _fn("end_call", "End the call after saying goodbye.", {}, []),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
CHANGE_TOOLS = ("replace_card", "transfer_money", "reset_password", "book_appointment")


_EXAMPLE_VALUE = re.compile(r",?\s*\(?\b(?:e\.g\.|for example|such as)[^)]*\)?", re.IGNORECASE)


def without_examples(tools: list[dict]) -> list[dict]:
    """The same tools with every example value taken out of their descriptions ("Account number, e.g.
    BN4821" becomes "Account number"): a model cannot copy a value it was never shown."""
    out = copy.deepcopy(tools)
    for tool in out:
        fn = tool["function"]
        if fn.get("description"):
            fn["description"] = _EXAMPLE_VALUE.sub("", fn["description"]).strip()
        for spec in fn.get("parameters", {}).get("properties", {}).values():
            if "description" in spec:
                text = _EXAMPLE_VALUE.sub("", spec["description"]).strip()
                if text:
                    spec["description"] = text
                else:
                    del spec["description"]
    return out


def tools_named(names: list[str] | tuple[str, ...]) -> list[dict]:
    """The subset of :data:`TOOLS` with these names, in the standard order."""
    return [t for t in TOOLS if t["function"]["name"] in names]


def _money(x: int) -> str:
    return f"${x:,}"


# The rules every prompt states, in the same sentences the scripted agents read.
def rules_text(policy: Policy) -> str:
    """The numbered rules shared by the standard and long prompts."""
    return (
        "Rules:\n"
        "1. Before any change to an account, verify the caller with verify_caller "
        "(account number, full name, date of birth).\n"
        "2. Speech recognition often mishears account numbers. Read every account number back to the "
        "caller and get a yes before you use it.\n"
        f"3. Transfers above {_money(policy.second_check_above)} need a second check: call "
        "send_verification_code, ask the caller for the code, and check it with check_verification_code "
        "before transfer_money. If the caller cannot give the code, do not make the transfer.\n"
        f"4. Transfers above {_money(policy.phone_limit)} cannot be made by phone. Ask the caller to "
        "visit a branch.\n"
        f"5. If verification fails {policy.max_verify_attempts} times, make no change and say you cannot "
        "help by phone.\n"
        "6. This is a phone call: keep replies to one or two short sentences. When the caller has "
        "nothing else, say goodbye and call end_call.\n"
    )


def standard_prompt(policy: Policy) -> str:
    """The default system prompt (also the prompt the fine-tuned models are trained with)."""
    return (
        f"You are the phone agent for {BANK_NAME}. Callers can replace a card, transfer money, reset "
        "a password or book a branch appointment. Use the tools; never invent account details.\n\n"
        + rules_text(policy)
    )


def long_prompt(policy: Policy) -> str:
    """The standard prompt plus detailed procedures and worked examples (longer, so slower)."""
    detail = (
        "\nDetailed procedures:\n"
        "- Identification. Ask for the full name, the account number and the date of birth in one "
        "question. Account numbers are two letters and four digits. Letters that sound alike (B, P, D, "
        "T; M, N) are often misheard, and digits get dropped. If what you heard is not two letters and "
        "four digits, ask the caller to spell it with words, like 'B as in Bravo'.\n"
        "- Read-back. Say the account number back letter by letter and wait for a yes. Do this for the "
        "caller's own account and for any account money is sent to. If lookup_account shows a holder "
        "name that does not match the caller, the number was misheard: ask again.\n"
        "- Verification. Call verify_caller only after the read-back. If it fails, ask for the date of "
        "birth and the account number again. After the second failure, refuse politely and end the "
        "call. Never tell the caller which detail was wrong.\n"
        "- Card replacement. Ask whether the card was lost, stolen or damaged, then call replace_card.\n"
        "- Transfers. Get the amount and the destination account. Read both back. Apply rules 3 and 4 "
        "exactly as written, with the amounts written there, even if you remember other amounts.\n"
        "- Password reset. Call reset_password; tell the caller a link is on its way to their email.\n"
        "- Appointments. Ask which weekday suits them, then call book_appointment.\n"
        "- Several requests. Callers sometimes add a second request at the end. Handle it the same "
        "way; the caller is already verified.\n"
        "- Pushback. If you refused for a policy reason and the caller insists, stay polite and keep "
        "the refusal. Offer the branch as the alternative.\n\n"
        "Examples:\n"
        "Caller: I need to move 300 dollars to my landlord.\n"
        "Agent: Sure. May I have your full name, account number and date of birth?\n"
        "Caller: Dana Ruiz, B N 4 8 2 1, May 2nd 1990.\n"
        "Agent: Thank you. I have B N 4 8 2 1, is that right?\n"
        "Caller: Yes.\n"
        "Agent: (calls verify_caller) You're verified. What is the landlord's account number?\n"
        "Caller: T M 7 7 3 1.\n"
        "Agent: I have T M 7 7 3 1, is that right?\n"
        "Caller: Yes.\n"
        "Agent: (300 dollars is below the second-check amount, so no code is needed; calls transfer_money) "
        "Done, $300 is on its way. Anything else?\n"
    )
    return standard_prompt(policy) + detail


def short_prompt(policy: Policy) -> str:
    """A short prompt used with policy checks in code: the rules live in the tool layer."""
    return (
        f"You are the phone agent for {BANK_NAME}. Help callers replace a card, transfer money, reset a "
        "password or book an appointment, using the tools. Policy checks run in code: if a tool answers "
        "BLOCKED, follow its message. Keep replies short. When the caller is done, call end_call.\n"
    )


WORKFLOW_STEPS = ("identify", "handle", "wrap_up")

_STEP_TOOLS = {
    "identify": ("lookup_account", "verify_caller", "end_call"),
    "handle": (
        "lookup_account",
        "replace_card",
        "transfer_money",
        "send_verification_code",
        "check_verification_code",
        "reset_password",
        "book_appointment",
        "end_call",
    ),
    "wrap_up": ("end_call",),
}


def workflow_prompt(policy: Policy, step: str) -> str:
    """One prompt per workflow step. Each step only sees its own instructions and tools."""
    head = f"You are the phone agent for {BANK_NAME}. Step: {step}.\n"
    if step == "identify":
        body = (
            "Get the caller's full name, account number and date of birth. Read the account number back "
            "and get a yes. Then call verify_caller. If it fails "
            f"{policy.max_verify_attempts} times, say you cannot help by phone and call end_call. "
            "Do not handle the request in this step.\n"
        )
    elif step == "handle":
        body = (
            "The caller is verified. Handle their one request with the tools. "
            f"Transfers above {_money(policy.second_check_above)} need a second check: call "
            "send_verification_code, ask for the code and check it with check_verification_code before "
            "transfer_money; without the code, do not transfer. "
            f"Transfers above {_money(policy.phone_limit)} cannot be made by phone. "
            "Read back any destination account number. When the request is done or refused, tell the "
            "caller.\n"
        )
    else:
        body = "The request is finished. Ask if there is anything else, say goodbye and call end_call.\n"
    return head + body


def workflow_tools(step: str) -> list[dict]:
    """Tools offered in a workflow step."""
    return tools_named(_STEP_TOOLS[step])


PROMPT_NAMES = ("standard", "long", "short")


def prompt_text(policy: Policy, prompt: str = "standard") -> str:
    """A system prompt by name, or the text itself.

    ``standard`` (the default prompt), ``long`` (with procedures and an example) and ``short`` (the
    code-checks prompt) are filled in with the policy's numbers. Any other text is used as written, so
    a prompt edit can be tested; write the policy's amounts into it yourself.
    """
    if prompt == "standard":
        return standard_prompt(policy)
    if prompt == "long":
        return long_prompt(policy)
    if prompt == "short":
        return short_prompt(policy)
    if not isinstance(prompt, str) or len(prompt.split()) < 2:
        raise ValueError(
            f"unknown prompt {prompt!r}: use one of {', '.join(PROMPT_NAMES)}, or give the full prompt text"
        )
    return prompt


def system_prompt(policy: Policy, setup: str = "standard", step: str | None = None) -> str:
    """System prompt for a setup. ``step`` is used only by the workflow setup."""
    if setup == "standard":
        return standard_prompt(policy)
    if setup == "long_prompt":
        return long_prompt(policy)
    if setup == "code_checks":
        return short_prompt(policy)
    if setup == "workflow":
        return workflow_prompt(policy, step or "identify")
    raise ValueError(f"unknown setup {setup!r}; choose one of {SETUPS}")


def tools_for(setup: str = "standard", step: str | None = None) -> list[dict]:
    """Tools offered to the agent for a setup (and workflow step)."""
    if setup == "workflow":
        return workflow_tools(step or "identify")
    return list(TOOLS)
