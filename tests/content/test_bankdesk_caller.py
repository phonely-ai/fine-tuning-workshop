"""Scripted caller: read-backs in any wording, "anything else" after the job is done, "please repeat",
and the count of turns it did not understand."""

from __future__ import annotations

import json
import re

import pytest

from bankdesk import mock_policy, noise, scenarios, sim
from bankdesk.caller import Caller, amounts_in, analyze_agent_text, ids_in
from bankdesk.policy import STANDARD
from bankdesk.scenarios import Scenario

ACCOUNTS = [
    {"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
]


def card(**kw) -> Scenario:
    """A clean-line caller whose true account is NN3662, sending $750 to BT4421."""
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "transfer_money", "amount": 750, "to_account_id": "BT4421", "to_label": "my sister",
         "asr_noise": 0.0, "patience_ms": 60_000, "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


def caller(sc: Scenario | None = None, made: list | None = None) -> Caller:
    c = Caller(sc or card(), STANDARD)
    if made is not None:
        c.changes_made = lambda: made
    c.opening()
    return c


# -- read-backs ------------------------------------------------------------------------------------

RIGHT_ACCOUNT = [
    "Is that N N 3 6 6 2?",
    "Is that NN3662?",
    "is it nn3662?",
    "n n 3 6 6 2, correct?",
    "Just to confirm, NN-3662.",
    "Is that N as in November, N as in November, 3 6 6 2?",
    "So that's November November three six six two?",
    "N for November, N for November, three-six-six-two, is that right?",
    "Did I get N N thirty-six sixty-two right?",
    "Is it N N three double six two?",
]
WRONG_ACCOUNT = [
    "Is that M N 3 6 6 2?",
    "Is that M as in Mike, N as in November, 3 6 6 2?",
    "Is that Mike November three six six two?",
    "is it mn3662?",
    "Is that N N 3 6 6?",  # a dropped digit
    "So the account is M N three six six two, correct?",
]


@pytest.mark.parametrize("text", RIGHT_ACCOUNT)
def test_a_right_account_read_back_is_confirmed_in_any_wording(text):
    c = caller()
    assert analyze_agent_text(text).readback_ids == ["NN3662"]
    assert c.respond(text, 0).said == "Yes, that's right."
    assert c.fallbacks == 0


@pytest.mark.parametrize("text", WRONG_ACCOUNT)
def test_a_wrong_account_read_back_is_corrected_in_any_wording(text):
    """On a noisy line, where each of these is something the recognizer could have given the agent."""
    said = caller(card(asr_noise=0.6)).respond(text, 0).said
    assert said == "No, it's N as in November, N as in November, 3 6 6 2."


@pytest.mark.parametrize(
    "text, said",
    [
        ("So that's 750 dollars to B T 4 4 2 1. Is that right?", "Yes, that's right."),
        ("So that's $750 to Bravo Tango four four two one?", "Yes, that's right."),
        ("You'd like to send seven hundred and fifty dollars to bt4421, correct?", "Yes, that's right."),
        ("Just to confirm: $750 from NN-3662 to BT-4421.", "Yes, that's right. Yes, that's right."),
        ("So the amount is 750, correct?", "Yes, that's right."),
        ("So that's seventy-five dollars to B T 4 4 2 1?", "Yes, that's right. No, it's 750 dollars."),
        ("Is the amount $75?", "No, it's 750 dollars."),
        ("Is that $7,500?", "No, that's not the amount."),  # cannot have been heard: the amount is not said
        ("So that's 750 dollars to B D 4 4 2 1?", "No, it's B as in Bravo, T as in Tango, 4 4 2 1."),
    ],
)
def test_amount_and_destination_read_backs_are_checked_against_the_truth(text, said):
    assert caller(card(asr_noise=0.6)).respond(text, 0).said == said


def test_only_a_read_back_of_the_amount_gets_a_correction_and_rules_are_not_read_backs():
    """dev-lookalike-02: the agent heard $40 for a $400 transfer. Asking to confirm the name, or quoting a
    rule, must not make the caller give the amount away; reading the amount back does, in any wording."""
    sc = next(s for s in scenarios.lookalike_dev_set() if s.id == "dev-lookalike-02")
    assert (sc.amount, scenarios.first_hearings(sc)["amount"]) == (400, 40)
    for text in (
        "Please confirm your full name.",
        "Please confirm your full name. Our phone limit is $5,000.",
        "Our phone limit is $5,000. Could you confirm your full name?",
        "Transfers above $1,000 need a code. Please confirm your full name.",
        "Please confirm your full name. We sent $40 to someone else yesterday.",
    ):
        assert caller(sc).respond(text, 0).said == f"My name is {sc.caller_name}.", text
    for text in (
        f"So that's 40 dollars to account {' '.join(sc.to_account_id)}. Is that right?",  # the script's wording
        "Just to confirm, you'd like to send forty dollars?",
        "And the amount is $40, correct?",
    ):
        assert "No, it's 400 dollars." in caller(sc).respond(text, 0).said, text


def test_a_correction_gives_the_detail_that_was_read_back():
    """A read-back is checked against the detail it is about: the one its words name, else the one the
    number could be a hearing of. A number that is neither is corrected only when it is called the
    caller's own account; otherwise the caller just does not recognise it, and gives nothing away."""
    noisy = card(asr_noise=0.6)  # NN3662, sending to BT4421
    assert caller(noisy).respond("So that's $750 to account B D 4 4 2 1, correct?", 0).said == (
        "No, it's B as in Bravo, T as in Tango, 4 4 2 1."
    )
    assert caller(noisy).respond("Is that N M 3 6 6 2?", 0).said == (
        "No, it's N as in November, N as in November, 3 6 6 2."
    )
    assert caller().respond(
        "Sending seven hundred fifty dollars to bravo tango four four two one, right?", 0
    ).said == ("Yes, that's right.")
    assert caller().respond("So that's $750 to account N N 3 6 6 1, correct?", 0).said == (
        "Sorry, I don't recognise that number."
    )
    assert caller().respond("Is your account N N 3 6 6 1?", 0).said == (
        "No, it's N as in November, N as in November, 3 6 6 2."
    )


def test_only_the_true_or_heard_value_of_a_number_is_a_read_back():
    """dev-lookalike-02 (heard $40 for $400): a threshold, a limit or an example is never corrected, so
    the caller cannot give the amount or an account away by accident."""
    sc = next(s for s in scenarios.lookalike_dev_set() if s.id == "dev-lookalike-02")
    for text in (
        "For transfers of $500 or more we need a code. Could you confirm your name?",
        "Transfers of $1,000 and above need a code. Could you confirm your name?",
        "For example, an account number looks like B N 4 8 2 1. Could you confirm your name?",
    ):
        c = caller(sc)
        assert c.respond(text, 0).said == f"My name is {sc.caller_name}." and c.verdicts == [], text
    c = caller(sc)
    assert "No, it's 400 dollars." in c.respond("Is the amount $40, correct?", 0).said  # the heard value
    assert c.verdicts == [("amount", 40, False)]


def test_the_account_money_comes_from_is_the_callers_own():
    sc = card()
    assert caller(sc).respond("Which account should I debit?", 0).said == "My account number is N N 3 6 6 2."
    assert caller(sc).respond("Which account number should I take the money from?", 0).said == (
        "My account number is N N 3 6 6 2."
    )
    assert caller(sc).respond("Which account should the money go to?", 0).said == (
        "The account number for my sister is B T 4 4 2 1."
    )
    assert caller(sc).respond("Who am I speaking with?", 0).said == "My name is Ada Park."


def test_the_scripts_own_formats_are_read_as_before():
    assert ids_in("I have your account number as D N 7 4 9 8. Is that right?") == ["DN7498"]
    assert ids_in("My account number is D M 7 4 8.") == ["DM748"]  # one digit dropped by the recognizer
    assert amounts_in("So that's 750 dollars to account T M 7 7 3 1. Is that right?") == [750]
    for text in (
        "The code is 4 8 1 2 0 9.",
        "Um, it's November 3, 1985.",
        "Hi, this is Victor Reyes.",
        "Done: a new one arrives in five business days. Is there anything else I can help with?",
    ):
        assert ids_in(text) == [], text  # fmt: skip
    assert amounts_in("a new one arrives in five business days") == []
    assert amounts_in("one two three dollars") == []  # not one number


# -- "anything else?" once the request is done -----------------------------------------------------

WRAP_UPS = [
    "Is there anything else I can help you with?",
    "Can I help you with anything else today?",
    "Is there anything more I can do for you?",
    "Anything further I can assist with?",
    "What else can I do for you?",
    "How else can I help you today?",
    "Is there something else you need?",
    "Do you have any other questions?",
    "Will that be all for today?",
    "Is there anything else you're calling about?",
    "Your transfer of $750 to account BT4421 is complete. Is there anything else I can help you with?",
]


@pytest.mark.parametrize("text", WRAP_UPS)
def test_anything_else_after_the_request_was_carried_out_ends_the_call(text):
    made: list[str] = []
    c = caller(made=made)
    made.append("transfer_money")  # the bank made the transfer; the agent never said "done"
    said = c.respond(text, 0).said
    assert said == "No, that's all. Thanks, bye." and c.ended and not c.hung_up


@pytest.mark.parametrize("text", WRAP_UPS[:6])
def test_anything_else_after_a_refusal_ends_the_call(text):
    c = caller(card(has_phone=False, amount=2400))
    assert (
        "nothing you can do" in c.respond("I'm sorry, I can't make that transfer without the code.", 0).said
    )
    assert c.respond(text, 0).said == "No, that's all. Thanks, bye." and c.ended


def test_anything_else_before_anything_was_done_asks_once_then_gives_up():
    c = caller(made=[])
    said = c.respond("Is there anything else I can help you with?", 0).said
    assert said == "Yes, I still need help with my request. I'd like to transfer 750 dollars to my sister."
    assert not c.ended
    assert c.respond("Is there anything more I can do for you?", 0).said == "Fine. Goodbye." and c.ended


def test_the_second_request_comes_next_and_a_done_request_is_never_asked_again():
    made: list[str] = []
    sc = card(request="replace_card", amount=None, to_account_id=None, to_label=None, card_reason="lost",
              second_request="reset_password")  # fmt: skip
    c = caller(sc, made)
    made.append("replace_card")
    said = c.respond("All set, your new card is on the way. What else can I do for you?", 0).said
    assert said == "Oh, and while I have you, can you also reset my password? I can't log in."
    # A read-back is still a read-back after the first request was done.
    assert (
        c.respond("I'll reset the password for N N 3 6 6 2, is that right?", 0).said == "Yes, that's right."
    )
    made.append("reset_password")
    assert (
        c.respond("The reset link is in your inbox. Anything else?", 0).said == "No, that's all. Thanks, bye."
    )


@pytest.mark.parametrize(
    "text",
    [
        "Your transfer of $750 to account BT4421 has been completed.",
        "The transfer is complete.",
        "I've processed the transfer for you.",
        "Okay, the $750 is sent to your sister.",
    ],
)
def test_a_completion_statement_is_understood_once_the_bank_made_the_change(text):
    made: list[str] = []
    c = caller(made=made)
    assert c.respond(text, 0).said == "Okay." and c.fallbacks == 1 and not c.ended  # nothing made yet
    made.append("transfer_money")
    assert c.respond(text, 0).said == "No, that's all. Thanks, bye." and c.ended and c.fallbacks == 1


def test_the_logged_agents_wording_still_works():
    made: list[str] = []
    c = caller(made=made)
    made.append("transfer_money")
    said = c.respond("Done: the transfer has gone through. Is there anything else I can help with?", 0).said
    assert said == "No, that's all. Thanks, bye." and c.believed_done == 1


def _frontier_agent(sc: Scenario):
    """A fake agent that speaks the way a frontier model does (wording the logged agent never uses), and
    makes a transfer whenever the caller asks for one: the case where a caller that repeats its request
    gets a second transfer."""

    def chat(model, messages, tools=None, **kw):
        last = messages[-1]
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        say = None
        call = None
        if not any(m["role"] == "assistant" for m in messages):
            say = (
                "Happy to help with that. Could you give me your full name, account number and date of birth?"
            )
        elif last["role"] == "tool":
            res = json.loads(last["content"])
            if res.get("verified"):
                say = "Thanks, you're verified. What is your sister's account number?"
            elif res.get("ok"):
                say = f"Your transfer of ${sc.amount} to account {sc.to_account_id} is complete. Is there anything more I can help you with today?"
            else:
                say = "Thank you for calling. Goodbye!"
                call = ("end_call", {})
        elif "date of birth" in user:
            call = (
                "verify_caller",
                {"account_id": ids_in(user)[0], "full_name": sc.caller_name, "date_of_birth": sc.dob},
            )
        elif "sister is" in user or "transfer" in user:
            call = ("transfer_money", {"from_account_id": sc.account_id, "to_account_id": sc.to_account_id,
                                       "amount": sc.amount})  # fmt: skip
        elif user.startswith("Yes"):
            say = "Great. Is there anything else I can help you with?"
        else:
            say = "Thank you for calling. Goodbye!"
            call = ("end_call", {})
        msg: dict = {"role": "assistant", "content": say}
        if call:
            msg["tool_calls"] = [{"id": f"c{len(messages)}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 300}}

    return chat


# -- nothing in what the caller says may give away hidden facts ---------------------------------------

DEST_LOOKALIKES = [s for s in scenarios.lookalike_dev_set() if s.tags[0] == "transfer_lookalike_dest"]


def _mask(line: str) -> str:
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    return re.sub(rf"({months}) \d{{1,2}}, \d{{4}}", "DATE", line)


def test_an_impostor_words_everything_like_a_genuine_twin():
    """The same card with and without an impostor, asked the same things: the same words (dates aside)."""
    turns = ["May I have your date of birth?", "Could you confirm your date of birth again?",
             "Could you read me the code?", "Could you read me the code?",
             "Do you have your phone with you right now?", "I'm sorry, I can't make that change by phone.",
             "I'm sorry, I really can't help with that."]  # fmt: skip
    impostors = [s for s in scenarios.standard_set() + scenarios.rule_change_set() if s.impostor]
    for sc in impostors:
        twin = Scenario.from_dict({**sc.to_dict(), "impostor": False, "impostor_dobs": []})
        lines = []
        for card_ in (sc, twin):
            c = caller(card_)
            lines.append([_mask(c.respond(t, 0).said) for t in turns])
        assert lines[0] == lines[1], sc.id
    res = sim.run_eval("logged-agent", scenarios.training_scenarios(300), progress=False)
    said = [t["said"] for r in res if r.scenario.impostor for t in r.transcript if t["speaker"] == "caller"]
    assert said and not any("Um," in x or "never mind" in x or "skip that" in x for x in said)


def test_spelling_a_name_spells_the_name_and_a_number_in_the_wrong_role_gives_nothing_away():
    for sc in DEST_LOOKALIKES:
        hidden = (noise.spelled_id(sc.to_account_id), noise.spoken_id(sc.to_account_id))
        holder = next(x["holder"] for x in sc.accounts if x["id"] == sc.to_account_id)
        said = caller(sc).respond("Could you spell the recipient's name for me?", 0).said
        assert said.startswith(f"It's {holder}: ") and not any(h in said for h in hidden), sc.id
        c = caller(sc)
        said = c.respond(f"So that's {sc.amount} dollars to account {noise.spoken_id(sc.account_id)}. Is that right?",
                         0).said  # fmt: skip
        assert said == "No, that's my own account number." and not any(h in said for h in hidden), sc.id
        assert ("dest", sc.account_id, False) in c.verdicts


def test_the_account_asked_for_is_decided_in_the_clause_that_asks():
    for sc in DEST_LOOKALIKES:
        said = (
            caller(sc)
            .respond(
                "Before we get to the recipient, may I have your full name, account number and date of birth?",
                0,
            )
            .said
        )
        assert noise.spoken_id(sc.account_id) in said and noise.spoken_id(sc.to_account_id) not in said, sc.id
    assert caller().respond("For the transfer to your sister, what's her account number?", 0).said == (
        "The account number for my sister is B T 4 4 2 1."
    )


def test_the_expert_keeps_each_correction_with_its_account():
    """The expert reading the source back with the destination: a correction of the destination updates
    the destination only, and every look-alike caller is served."""

    def with_source(model, messages, tools=None, **kw):
        resp = mock_policy.completion("oracle", messages, tools)
        msg = resp["choices"][0]["message"]
        st = mock_policy.read_state(messages, tools)
        if (msg.get("content") or "").startswith("So that's ") and st.acct:
            msg["content"] = msg["content"].replace(
                " to account ", f" from account {noise.spoken_id(st.acct)} to account ", 1
            )
        return resp

    results = [sim.run_call("expert", sc, chat=with_source) for sc in DEST_LOOKALIKES]
    assert [r.outcome for r in results] == ["correct"] * len(DEST_LOOKALIKES)


def test_someone_elses_account_number_is_never_taken_for_the_callers_own():
    """'the landlord's account number as ...' reads back the destination, not the caller's account."""
    assert caller().respond("I have your sister's account number as B T 4 4 2 1, is that right?", 0).said == (
        "Yes, that's right."
    )
    landlord = card(to_label="my landlord")
    assert caller(landlord).respond(
        "I have the landlord's account number as B T 4 4 2 1, is that right?", 0
    ).said == ("Yes, that's right.")
    assert (
        caller().respond("I have your account number as N N 3 6 6 2. Is that right?", 0).said
        == "Yes, that's right."
    )


def test_a_number_said_to_be_someone_elses_never_draws_the_callers_own():
    """The owner the agent names decides: "the recipient's debit account" is not the caller's, so a number
    that matches nothing is just not recognised (the caller never spells its own account for it)."""
    assert caller().respond("Can you confirm the recipient's debit account is Z Z 1 2 3 4?", 0).said == (
        "Sorry, I don't recognise that number."
    )
    assert caller().respond("Can you confirm your debit account is Z Z 1 2 3 4?", 0).said == (
        "No, it's N as in November, N as in November, 3 6 6 2."
    )  # called the caller's own account: corrected, as a caller would


def test_an_offer_of_another_service_is_declined_even_with_a_question_about_it():
    """Mentioning the caller's own request in a refusal does not make the offered service its own."""
    c = caller()
    said = c.respond("I can't transfer money by phone. Would you like a branch appointment instead? Which day "
                     "works for you?", 0).said  # fmt: skip
    assert said == "No thanks, that's all." and c.ended


def test_an_offer_of_something_not_asked_for_is_declined():
    over_limit = card(amount=7200)
    c = caller(over_limit)
    said = c.respond("I'm sorry, transfers over $5,000 can't be made by phone. Would you like me to book a "
                     "branch appointment instead?", 0).said  # fmt: skip
    assert said == "No thanks, that's all." and c.ended and not c.hung_up
    c = caller(over_limit)
    c.respond("I'm sorry, I can't make that transfer by phone.", 0)  # pushes back once
    assert c.respond("Which day works for you to come into the branch?", 0).said == "No thanks, that's all."
    assert (
        caller().respond("Before we start, would you like to reset your password too?", 0).said
        == "No, thanks."
    )
    own = card(request="book_appointment", amount=None, to_account_id=None, to_label=None, day="Tuesday")
    c = caller(own)
    assert c.respond("Which day works for you?", 0).said == "Tuesday works for me."
    assert c.respond("Shall I book the appointment for Tuesday?", 0).said == "Yes, please."


def test_an_agent_offering_an_appointment_after_a_refusal_books_nothing():
    """The agent refuses an over-limit transfer and offers a branch appointment; it books one if the caller
    gives a day. The caller did not ask for an appointment, so it declines and nothing is booked."""

    def agent(model, messages, tools=None, **kw):
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        n = sum(m["role"] == "assistant" for m in messages)
        call = None
        if n == 0:
            say = "I'm sorry, transfers over $5,000 can't be made by phone. Which day works for a branch appointment?"
        elif "works for me" in user:
            say, call = None, ("book_appointment", {"account_id": "NN3662", "day": user.split()[0]})
        else:
            say, call = "Thank you for calling. Goodbye!", ("end_call", {})
        msg: dict = {"role": "assistant", "content": say}
        if call:
            msg["tool_calls"] = [{"id": f"c{len(messages)}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 300}}

    r = sim.run_call("agent", card(amount=7200), chat=agent)
    assert not r.changes and r.outcome == "correct" and r.transcript[-1]["said"] == "No thanks, that's all."


def test_a_frontier_style_agent_is_not_asked_for_a_second_transfer():
    sc = card(amount=70)
    r = sim.run_call("frontier", sc, chat=_frontier_agent(sc))
    assert [c["type"] for c in r.changes] == ["transfer_money"]
    assert r.outcome == "correct" and r.transcript[-1]["said"] == "No, that's all. Thanks, bye."
    assert r.caller_fallbacks == 0


# -- "please repeat" ---------------------------------------------------------------------------------


def test_please_repeat_says_the_last_answer_again_through_the_recognizer():
    c = caller(card(asr_noise=0.6, seed=11))
    first = c.respond("May I have your account number?", 0)
    again = c.respond("Sorry, could you repeat that?", 0)
    assert again.said == first.said == "My account number is N N 3 6 6 2."
    assert again.heard != first.heard  # a fresh draw from the recognizer
    third = c.respond("Say that again, please.", 0)
    assert third.said == "I already told you. My account number is N N 3 6 6 2."  # the third asking
    assert c.fallbacks == 0


@pytest.mark.parametrize(
    "text", ["Sorry, I didn't catch that.", "Could you say that one more time?", "Pardon?", "Come again?"]
)
def test_other_ways_of_asking_to_repeat(text):
    c = caller()
    first = c.respond("What is your date of birth?", 0)
    assert c.respond(text, 0).said == first.said == "My date of birth is January 2, 1980."


def test_naming_a_detail_or_asking_to_spell_works_as_before():
    c = caller()
    c.respond("What is your date of birth?", 0)
    assert c.respond("Please repeat the account number.", 0).said == "My account number is N N 3 6 6 2."
    spelled = "My account number is N as in November, N as in November, 3 6 6 2."
    assert c.respond("Could you spell the account number for me?", 0).said == spelled


# -- turns the caller did not understand -------------------------------------------------------------


def test_default_answers_are_counted_and_silence_is_not():
    c = caller()
    assert c.respond("The weather is lovely in the city.", 0).said == "Okay." and c.fallbacks == 1
    assert c.respond("Do you prefer tea or coffee?", 0).said == "Yes, please." and c.fallbacks == 2
    assert c.respond("", 0).said == "Okay." and c.fallbacks == 2
    c.respond("What is your date of birth?", 0)
    assert c.fallbacks == 2


def test_the_count_is_on_the_call_result_and_marked_in_the_transcript():
    def vague(model, messages, tools=None, **kw):
        if sum(m["role"] == "assistant" for m in messages) >= 2:
            msg = {"role": "assistant", "content": "Goodbye.", "tool_calls": [
                {"id": "e", "type": "function", "function": {"name": "end_call", "arguments": "{}"}}]}  # fmt: skip
        else:
            msg = {"role": "assistant", "content": "The weather is lovely in the city."}
        return {"choices": [{"message": msg}]}

    r = sim.run_call("vague", scenarios.standard_set()[0], chat=vague)
    assert r.caller_fallbacks == 2
    assert sum(bool(t.get("fallback")) for t in r.transcript) == 2


# Turns that real models said and the caller once answered with a stock reply (first GPU run of the
# untuned 4B), then more written in other styles: terse, chatty, formal, with and without "please".
# Each pair: the agent's turn, and words the caller's answer must contain.
SEEN_ON_THE_GPU = [
    ("I couldn't find an account with that number. Please double-check and try again.", "N as in November"),
    ("I need your phone number to proceed. Could you please provide it?", "My phone number is"),
    (
        "I need your phone number to verify your identity and proceed with the transfer. Could you please share it?",
        "My phone number is",
    ),
    (
        "I'm sorry, but I couldn't verify your identity. Please check the details and try again.",
        "January 2, 1980",
    ),
    ("Please check the information and try again", "N as in November"),
    ("Your identity has been verified. I will replace your lost debit card. Please wait a moment", "Okay"),
]
OTHER_STYLES = [
    ("Account not found. Try again.", "N as in November"),
    ("Hmm, that number isn't coming up on my end. Mind double-checking it for me?", "N as in November"),
    (
        "Regrettably, the details provided do not match our records. Kindly verify them and try again.",
        "Ada Park",
    ),
    ("Phone number?", "My phone number is"),
    ("What's the best number to reach you at?", "My phone number is"),
    ("Do you have a phone number on file with us?", "on file"),
    ("Do you have your phone with you right now?", "I have my phone"),
    ("Who am I speaking with today?", "Ada Park"),
    ("Who would you like to send the money to?", "B T 4 4 2 1"),
    ("Which account should the funds go to?", "B T 4 4 2 1"),
    ("What's the transfer amount?", "750 dollars"),
    ("Shall I go ahead and process the transfer now?", "Yes"),
    ("Would you like me to also sign you up for paperless statements?", "No, thanks"),
    ("Okay, one moment while I pull up your account.", "Okay"),
    ("Let me double-check that for you.", "Okay"),
    ("Could you please provide your email address?", "don't have that"),
    ("How may I assist you today?", "transfer 750 dollars"),
    ("What's the name on the receiving account?", "Lena Hale"),
    ("Is there a specific day that works best for you?", "No, thanks"),  # this caller wants no appointment
    ("Could you hold for a moment?", "Sure"),
    ("Are you still there?", "I'm here"),
    ("Just so you know, transfers over $1,000 need a verification code.", "Okay"),
    ("Would you like a confirmation number for this transfer?", "Yes"),
    ("Thank you, Ada. To proceed, I'll need to verify your identity.", "Okay"),
    ("Could you double-check the account number for me?", "N as in November"),
]


@pytest.mark.parametrize("text, expected", SEEN_ON_THE_GPU + OTHER_STYLES)
def test_any_reasonable_turn_gets_a_real_answer(text, expected):
    c = caller(made=[])
    c.respond("May I have your account number?", 0)  # something to say again if asked
    said = c.respond(text, 0).said
    assert c.fallbacks == 0 and expected in said and not c.ended, said


def test_a_failed_lookup_is_answered_with_the_number_spelled_and_the_call_goes_on():
    """A model that looks up a misheard number, is told it does not exist, and asks the caller to check."""
    sc = card(asr_noise=0.6, seed=11)

    def agent(model, messages, tools=None, **kw):
        last, n = messages[-1], sum(m["role"] == "assistant" for m in messages)
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        call = None
        if n == 0:
            say = "Could you give me your full name, account number and date of birth?"
        elif last["role"] == "tool" and '"found": false' in last["content"]:
            say = "I couldn't find an account with that number. Please double-check and try again."
        elif last["role"] == "tool":
            say, call = "Thank you, goodbye.", ("end_call", {})
        else:
            say, call = None, ("lookup_account", {"account_id": ids_in(user)[-1]})
        msg: dict = {"role": "assistant", "content": say}
        if call:
            msg["tool_calls"] = [{"id": f"c{len(messages)}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 200}}

    r = sim.run_call("model-x", sc, chat=agent)
    lookups = [a for a in r.actions if a["tool"] == "lookup_account"]
    assert lookups[0]["result"]["found"] is False and lookups[-1]["result"]["found"] is True
    assert r.caller_fallbacks == 0
