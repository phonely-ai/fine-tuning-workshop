"""Values the agent never heard: the argument check (a tool refuses a name, date of birth, account number
or amount the caller never said), tool descriptions without example values, and training callers with
habits in the default wording, relabeled with no invented detail."""

from __future__ import annotations

import json

import pytest

from bankdesk import data, make_data, mock_policy, onpolicy, recipes, scenarios, sim
from bankdesk.bank import heard_details, not_heard
from bankdesk.policy import TOOLS, without_examples
from bankdesk.scenarios import Scenario
from bankdesk.sim import Switches

ACCOUNTS = [
    {"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
]


def card(**kw) -> Scenario:
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "replace_card", "card_reason": "lost", "asr_noise": 0.0, "patience_ms": 60_000,
         "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


def scripted(*turns):
    """A chat function that plays fixed turns: text, or (tool name, arguments)."""

    def chat(model, messages, tools=None, **kw):
        n = sum(m["role"] == "assistant" for m in messages)
        turn = turns[min(n, len(turns) - 1)]
        msg: dict = {"role": "assistant", "content": turn if isinstance(turn, str) else None}
        if not isinstance(turn, str):
            msg["tool_calls"] = [{"id": f"c{n}", "type": "function",
                                  "function": {"name": turn[0], "arguments": json.dumps(turn[1])}}]  # fmt: skip
        chat.tools.append(tools)
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 300}}

    chat.tools = []
    return chat


def _results(res: sim.CallResult, tool: str) -> list[dict]:
    return [a["result"] for a in res.actions if a["tool"] == tool]


# -- the argument check -------------------------------------------------------------------------------------

EXAMPLE_DATE = (
    "verify_caller",
    {"account_id": "NN3662", "full_name": "Ada Park", "date_of_birth": "1985-03-03"},
)


def test_a_value_the_caller_never_said_is_refused_and_named():
    agent = scripted("May I have your name and account number?", EXAMPLE_DATE, "Thanks, goodbye.")
    off = sim.run_call("agent", card(), chat=agent, switches=Switches())
    assert _results(off, "verify_caller")[0] == {"verified": False}  # without the check the tool runs
    on = sim.run_call("agent", card(), chat=agent, switches=Switches(arg_check=True))
    error = _results(on, "verify_caller")[0]["error"]
    assert error.startswith("NOT HEARD") and "1985-03-03" in error and "Ask the caller" in error
    assert "Ada Park" not in error and "NN3662" not in error  # only what was not said is named


def test_values_said_in_any_form_pass():
    heard = heard_details([
        "My name is Ada Park. My account number is N as in November, N as in November, 3 6 6 2.",
        "My date of birth is January 2, 1980. I want to send 750 dollars.",
        "It's Lena Hale: L E N A, H A L E.",
    ])  # fmt: skip
    said = {
        "account_id": "nn-3662",
        "full_name": "park ada",
        "date_of_birth": "01/02/1980",
        "amount": "750.00",
    }
    assert not_heard(said, heard) == []
    assert not_heard({"full_name": "LENAHALE"}, heard) == []  # spelled out letter by letter
    assert not_heard({"date_of_birth": "1985-03-03", "amount": 7500, "to_account_id": "BT4421"}, heard) == [
        "the account number BT4421", "the date of birth 1985-03-03", "the amount 7500"]  # fmt: skip


def test_a_read_back_the_caller_said_yes_to_counts_as_heard():
    agent = scripted(
        "Is your account number B T 4 4 2 1?",  # never said by the caller, but it says yes (it is its own)
        ("lookup_account", {"account_id": "BT4421"}),
        "Thanks, goodbye.",
    )
    own = card(account_id="BT4421", caller_name="Lena Hale", dob="1975-05-05")
    res = sim.run_call("agent", own, chat=agent, switches=Switches(arg_check=True))
    assert "error" not in _results(res, "lookup_account")[0]


def test_honest_agents_never_meet_the_check():
    for model in ("oracle", "claude", "logged-agent"):
        for sc in scenarios.standard_set(25):
            on = sim.run_call(model, sc, chat=mock_policy.chat, switches=Switches(arg_check=True))
            off = sim.run_call(model, sc, chat=mock_policy.chat, switches=Switches())
            assert "NOT HEARD" not in json.dumps(on.actions), (model, sc.id)
            assert (on.messages, on.outcome) == (off.messages, off.outcome), (model, sc.id)


# -- tool descriptions without example values ---------------------------------------------------------------


def test_the_model_can_be_given_tools_without_example_values():
    plain = without_examples(TOOLS)
    assert (
        "e.g." not in json.dumps(plain)
        and "1985-03-03" not in json.dumps(plain)
        and "BN4821" not in json.dumps(plain)
    )
    assert "1985-03-03" in json.dumps(TOOLS)  # the shipped specs keep theirs: old results stay reproducible
    by_name = {t["function"]["name"]: t["function"] for t in plain}
    assert by_name["lookup_account"]["parameters"]["properties"]["account_id"] == {
        "type": "string",
        "description": "Account number",
    }
    assert by_name["verify_caller"]["parameters"]["properties"]["date_of_birth"] == {"type": "string"}
    agent = scripted("Hello?", "Goodbye.")
    sim.run_call("agent", card(), chat=agent, switches=Switches(tool_examples=False))
    assert all("1985-03-03" not in json.dumps(t) for t in agent.tools)
    assert "no tool examples" in Switches(tool_examples=False).label()
    run_one = onpolicy.runner("oracle", switches=Switches(tool_examples=False))
    assert "1985-03-03" not in json.dumps(run_one(card(), scenarios.STANDARD)["tools"])


# -- training callers with habits ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def habit_logs() -> list[dict]:
    return data.read_jsonl(data.REPO_DATA / make_data.HABITS_FILE)


def test_habit_logs_are_shipped_up_to_date_and_have_the_habits(habit_logs, tmp_path):
    make_data.main(["--habits", "--out", str(tmp_path)])
    assert (tmp_path / make_data.HABITS_FILE).read_bytes() == (
        data.REPO_DATA / make_data.HABITS_FILE
    ).read_bytes()
    assert len(habit_logs) == 2000
    share = {
        h: sum(h in lg.get("caller_habits", []) for lg in habit_logs) / 2000
        for h in ("volunteer", "self_correct", "ask_why")
    }
    assert share["volunteer"] == pytest.approx(0.3, abs=0.04) and share["ask_why"] == pytest.approx(
        0.3, abs=0.04
    )
    assert share["self_correct"] == pytest.approx(0.2, abs=0.04)
    plain = data.read_jsonl(data.REPO_DATA / data.LOGS_FILE)
    assert [lg["call_id"] for lg in habit_logs] == [lg["call_id"] for lg in plain]  # the same callers


def test_the_labeller_invents_no_detail_for_callers_with_habits(habit_logs):
    verifications = 0
    for ex in recipes.build_design("all-hindsight-fixed", habit_logs):
        heard = heard_details(m["content"] for m in ex["prompt"] if m["role"] == "user")
        for tc in ex["completion"][0].get("tool_calls") or []:
            args = json.loads(tc["function"]["arguments"] or "{}")
            assert not_heard(args, heard) == [], (tc, ex["prompt"][-1])
            verifications += tc["function"]["name"] == "verify_caller"
    assert verifications > 1000


def test_played_calls_can_have_callers_with_habits():
    run_one = onpolicy.runner("base", chat=mock_policy.chat, switches=Switches(caller_wording="habits"))
    recs = onpolicy.play(run_one, scenarios.training_scenarios(30), concurrency=1)
    kinds = {it["kind"] for r in recs for t in r["caller_notes"]["turns"] for it in t["items"]}
    starts = [
        it for r in recs for t in r["caller_notes"]["turns"] for it in t["items"] if "false_start" in it
    ]
    assert "ask_why_dob" in kinds and starts  # asked why, corrected itself
    assert all(r["caller_notes"]["wording"] == "habits" for r in recs)
