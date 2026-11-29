"""The caller's wording table: the default is the wording the simulator has always used, an alternative
table changes only the words (the same details, decisions and recognizer errors), and three habits an
unseen caller can have."""

from __future__ import annotations

import json
import re

import pytest

from bankdesk import mock_policy, noise, scenarios, sim, wording
from bankdesk.caller import MAX_CALLER_TURNS, Caller, amounts_in, ids_in
from bankdesk.data import REPO_DATA
from bankdesk.policy import STANDARD
from bankdesk.scenarios import Scenario, spoken_dob
from bankdesk.sim import Switches
from bankdesk.wording import DEFAULT, DEFAULT_WORDING, EXAMPLE_SLOTS

ACCOUNTS = [
    {"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
]


def card(**kw) -> Scenario:
    """A caller whose true account is NN3662, sending $750 to BT4421 (a clean line unless asked)."""
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "transfer_money", "amount": 750, "to_account_id": "BT4421", "to_label": "my sister",
         "asr_noise": 0.0, "patience_ms": 60_000, "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


DEFAULT_TEXT = {row["kind"]: row["default"] for row in wording.inventory()}

# Every kind rephrased ("Um, " before the default), and hand-written phrasings for the kinds that carry
# details, with the details in other places in the sentence.
ALT = {
    "name": "test-alt",
    "phrasings": {
        **{kind: ["Um, " + text] for kind, text in DEFAULT_TEXT.items()},
        "greet_named": ["Hello, {name} speaking.", "Hey, it's {name} here."],
        "request_transfer": ["I need to send {amount} over to {label}, please.", "Can you move {amount} to {label}?"],
        "give_name": ["It's {name}.", "{name}."],
        "give_account_number": ["Sure, it's {account}.", "{account}, that's mine.", "Okay so the number is {account}."],
        "give_destination_number": ["For {label} it's {account}.", "{account} is for {label}."],
        "spell_account_number": ["Let me spell it: {account_spelled}."],
        "give_dob": ["I was born on {date}.", "{date}."],
        "give_amount": ["{amount}, please.", "Just {amount}."],
        "confirm_readback": ["Yep, correct.", "That's it, yes.", "Correct."],
        "correct_account": ["Not quite. It's {account_spelled}.", "No no, {account_spelled}."],
        "correct_amount": ["No, I said {amount} dollars."],
        "self_correction": ["{slip}, no wait,", "{slip}... I mean,"],
        "close_call": ["Nope, that's everything. Bye now."],
    },
}  # fmt: skip


def table(tmp_path, d: dict = ALT, name: str = "test-alt") -> str:
    path = tmp_path / f"caller_wording_{name}.json"
    path.write_text(json.dumps(d))
    return str(path)


def never(n: int) -> int:
    raise AssertionError("the default table never draws a phrasing")


def segments(parts: list[tuple]) -> list[tuple]:
    """The account numbers and amounts an utterance says, in order (the parts the recognizer can garble)."""
    return [p for p in parts if p[0] in ("id", "amt")]


def recorded(c: Caller) -> list[list[tuple]]:
    """Keep the parts of everything ``c`` says."""
    log: list[list[tuple]] = []
    say = c._say

    def record(parts):
        log.append(list(parts))
        return say(parts)

    c._say = record
    return log


# -- the default table and its inventory -----------------------------------------------------------------


def test_the_default_table_is_the_wording_the_simulator_always_used():
    r = sim.run_call("oracle", card(), chat=mock_policy.chat)
    assert [t["said"] for t in r.transcript if t["speaker"] == "caller"] == [
        "Hi, this is Ada Park. I'd like to transfer 750 dollars to my sister.",
        "My account number is N N 3 6 6 2. My date of birth is January 2, 1980.",
        "Yes, that's right.",
        "The account number for my sister is B T 4 4 2 1.",
        "Yes, that's right.",
        "No, that's all. Thanks, bye.",
    ]
    assert DEFAULT_WORDING.parts("give_account_number", EXAMPLE_SLOTS, never) == [
        ("t", "My account number is"), ("id", "acct", "NN3662"), ("t", ".")]  # fmt: skip
    assert DEFAULT_WORDING.parts("request_transfer", EXAMPLE_SLOTS, never) == [
        ("t", "I'd like to transfer"), ("amt", 750), ("t", "to my sister.", (1, 2))]  # fmt: skip
    # (1, 2): the words of the destination, which the recognizer never drops


def test_a_table_that_rephrases_nothing_changes_nothing(tmp_path):
    same = Switches(caller_wording=table(tmp_path, {"name": "same"}, name="same"))
    for sc in scenarios.standard_set(20):
        a = sim.run_call("logged-agent", sc, chat=mock_policy.chat, switches=Switches())
        b = sim.run_call("logged-agent", sc, chat=mock_policy.chat, switches=same)
        assert (json.dumps(a.messages), a.outcome) == (json.dumps(b.messages), b.outcome), sc.id


def test_the_inventory_file_is_up_to_date_and_complete(tmp_path):
    shipped = REPO_DATA / wording.INVENTORY_FILE
    fresh = wording.write_inventory(tmp_path / wording.INVENTORY_FILE)
    assert shipped.read_text() == fresh.read_text(), "run: python -m bankdesk.wording"
    doc = json.loads(shipped.read_text())
    assert doc["kinds"] == len(DEFAULT) == len(doc["inventory"])
    assert doc["default_sentences"] == sum(row["sentences"] for row in doc["inventory"])
    for row in doc["inventory"]:
        assert row["note"] and row["default"] and row["example"], row["kind"]
        assert set(row["slots"]) == set(re.findall(r"\{(\w+)\}", row["default"])), row["kind"]
        assert "{" not in row["example"], row["kind"]


# -- an alternative table changes only the words ------------------------------------------------------------

# Agent turns that make the caller say most kinds: details, read-backs right and wrong, a number in the
# wrong role, an unknown number, a third asking, "please repeat", offers, small talk, a refusal.
SCRIPTS = [
    (card(asr_noise=0.6), [
        "Thanks for calling. Could I have your name please?",
        "And your account number?",
        "Could you spell that for me?",
        "What's your date of birth?",
        "Is that N N 3 6 6 2?",
        "Is that M N 3 6 6 2?",
        "How much would you like to send?",
        "Is that $700?",
        "What's the account number you're sending to?",
        "Just to confirm, that's 750 dollars to B T 4 4 2 1, is that right?",
        "Is that your own account, B T 4 4 2 1?",
        "Is that Z Z 1 2 3 4?",
        "Your account number?",
        "Could you repeat that?",
        "I'm sorry, I can't do that transfer by phone.",
    ]),
    (card(asr_noise=0.6), [
        "What's the recipient's name?",
        "Could you spell the recipient's name?",
        "What's the code we sent to your phone?",
        "What's the code?",
        "What's your phone number?",
        "Do you have a phone number on file with us?",
        "What's your email address?",
        "Are you still there?",
        "How are you today?",
        "Can you hold for a moment?",
        "One moment while I look that up.",
        "Would you like a receipt?",
        "Would you like to sign up for paperless statements?",
        "Hmm.",
        "I can't do that, sorry.",
        "I really cannot help with this.",
    ]),
    (card(second_request="reset_password", asr_noise=0.6), [
        "Is there anything else I can help with?",
        "The transfer is done. Anything else?",
        "Your password has been reset. Anything else?",
        "Goodbye, have a nice day.",
    ]),
    (card(request="replace_card", card_reason="stolen", amount=None, to_account_id=None, to_label=None,
          has_phone=False), [
        "What's the code?",
        "Would you like to book an appointment at a branch instead?",
        "Which day works for you?",
    ]),
]  # fmt: skip


def _state(c: Caller) -> tuple:
    return (list(c.verdicts), c.ended, c.hung_up, c.hangup_reason, dict(c.asked), sorted(c.turned_down),
            c.believed_done, c.pushbacks, c.fallbacks)  # fmt: skip


@pytest.mark.parametrize("trial", [0, 1])
@pytest.mark.parametrize("script", range(len(SCRIPTS)))
def test_an_alternative_table_changes_only_the_words(tmp_path, script, trial):
    sc, turns = SCRIPTS[script]
    alt = wording.load(table(tmp_path))
    a, b = Caller(sc, STANDARD, trial=trial), Caller(sc, STANDARD, trial=trial, wording=alt)
    parts_a, parts_b = recorded(a), recorded(b)
    details = [sc.caller_name, spoken_dob(sc.dob), noise.spelled_id(sc.account_id), "Lena Hale", "L E N A"]
    if sc.to_account_id:
        details.append(noise.spelled_id(sc.to_account_id))
    said = [(a.opening(), b.opening())]
    assert _state(a) == _state(b)
    for turn in turns:
        said.append((a.respond(turn, 500), b.respond(turn, 500)))
        assert _state(a) == _state(b), turn  # the same decisions: verdicts, hang-ups, refusals, counts
    for (ua, ub), pa, pb in zip(said, parts_a, parts_b, strict=True):
        assert ua.said != ub.said  # the words changed...
        assert segments(pa) == segments(pb), ua.said  # ...the account numbers and amounts did not,
        assert ids_in(ua.heard) == ids_in(ub.heard), (ua.heard, ub.heard)  # nor how they were heard,
        assert amounts_in(ua.heard) == amounts_in(ub.heard), (ua.heard, ub.heard)
        assert [d for d in details if d in ua.said] == [d for d in details if d in ub.said]  # nor the rest


def test_hang_ups_use_the_table_too(tmp_path):
    alt = wording.load(table(tmp_path))
    c = Caller(card(), STANDARD, wording=alt)
    c.opening()
    assert c.hang_up_waiting(60_000).said == "Um, This is taking too long. Forget it."
    c = Caller(card(), STANDARD, wording=alt)
    c.opening()
    for _ in range(MAX_CALLER_TURNS + 1):
        u = c.respond("Okay.", 500)
    assert (u.said, c.hangup_reason) == ("Um, I've been on the phone forever. Forget it.", "call too long")


def test_every_kind_can_be_rephrased_and_each_detail_keeps_how_it_is_heard():
    alt = wording.from_dict({"phrasings": {kind: ["Um, " + text] for kind, text in DEFAULT_TEXT.items()}})
    for row in wording.inventory():
        kind = row["kind"]
        new = alt.parts(kind, EXAMPLE_SLOTS, lambda n: 0)
        old = DEFAULT_WORDING.parts(kind, EXAMPLE_SLOTS, never)
        assert segments(new) == segments(old), kind
        assert {p[0] for p in new} <= {"w", "c", "id", "amt"} and "t" not in {p[0] for p in new}, kind
        plain = {"t": "plain", "w": "plain", "c": "exact"}
        for slot in row["slots"]:
            value = str(EXAMPLE_SLOTS[slot])
            heard_as = [
                {plain[p[0]] for p in parts if p[0] in plain and value in p[1]} for parts in (new, old)
            ]
            assert heard_as[0] == heard_as[1], (kind, slot)  # a spelled number stays exact, and so on


# -- the recognizer spares the key words of any wording ------------------------------------------------------

KEY_WORDS = "Yep, correct, that's it. Nope, wrong, actually wait, sorry, I haven't. Mike four oh two."


def test_key_words_of_any_wording_are_never_dropped():
    words = KEY_WORDS.split(" ")
    spared_text, plain_text = [], []
    for k in range(400):
        spared_text.append(noise.hear_text(KEY_WORDS + " really maybe perhaps", 1.0, 7, k, spare=True))
        plain_text.append(noise.hear_text(KEY_WORDS, 1.0, 7, k))
    assert all(heard.startswith(KEY_WORDS) for heard in spared_text)  # every key word, every time
    assert any("really" not in heard for heard in spared_text)  # other words still drop
    assert any(heard.split(" ") != words for heard in plain_text)  # the default's rule can drop them


def test_sparing_draws_the_same_errors_for_every_other_word():
    text = "Well, I think the branch on Main Street is fine for me."  # no key word
    for k in range(200):
        assert noise.hear_text(text, 1.0, 3, k, spare=True) == noise.hear_text(text, 1.0, 3, k)


def test_an_alternative_phrasing_never_loses_its_key_words(tmp_path):
    alt = wording.load(table(tmp_path))
    kinds = set()
    for seed in range(60):
        c = Caller(card(seed=seed, asr_noise=1.0), STANDARD, wording=alt)
        parts = recorded(c)
        c.opening()
        u = c.respond("Is that N N 3 6 6 2?", 500)
        kinds |= {p[0] for p in parts[-1]}
        assert u.heard == u.said, u  # "Yep, correct.", "That's it, yes." and "Correct." are all key words
    assert kinds == {"w"}  # another wording's plain words; the default's stay "t", under the old rule
    assert DEFAULT_WORDING.parts("confirm_readback", {}, never) == [("t", "Yes, that's right.")]


def test_sparing_key_words_leaves_the_2000_logged_calls_unchanged(monkeypatch):
    from bankdesk import make_data

    now = [json.dumps(x) for x in make_data.simulate_logs(2000)]
    key = re.compile(  # the words the default wording never drops, as they were before
        r"\d|\$|^[A-Z]$|card|transfer|password|appointment|account|code|phone|yes|no|not|don't|can't",
        re.IGNORECASE,
    )

    def before(text, level, seed, k, spare=False, keep=()):  # word dropping without spared key words
        _, _, p_word = noise.levels(level)
        if p_word <= 0:
            return text
        r = noise.rng_for(seed, "words", k)
        words = text.split(" ")
        kept = [w for i, w in enumerate(words) if key.search(w) or r.random() >= p_word or i in keep]
        return " ".join(kept) if kept else text

    monkeypatch.setattr(noise, "hear_text", before)
    assert now == [json.dumps(x) for x in make_data.simulate_logs(2000)]


def test_phrasings_are_chosen_per_call_and_trial(tmp_path):
    alt = wording.load(table(tmp_path))

    def dob_answers(seed: int, trial: int) -> list[str]:
        c = Caller(card(seed=seed), STANDARD, trial=trial, wording=alt)
        c.opening()
        return [c.respond("What's your date of birth?", 500).said for _ in range(2)]

    runs = {(s, t): dob_answers(s, t) for s in range(12) for t in range(12)}
    assert runs == {(s, t): dob_answers(s, t) for s in range(12) for t in range(12)}  # repeatable
    both = {"I was born on January 2, 1980.", "January 2, 1980."}
    assert {runs[s, 0][0] for s in range(12)} == both  # varies from call to call
    assert {runs[0, t][0] for t in range(12)} == both  # and from trial to trial of the same call


@pytest.mark.parametrize(
    "kind, text, error",
    [
        ("give_dob", "It's {dob}.", "slots"),  # a slot the kind does not have
        ("give_dob", "I'd rather not say.", "slots"),  # the detail left out
        ("give_account_number", "{account}, again {account}.", "once"),  # said twice: one hearing too many
        ("give_amount", "{amount} dollars.", "already said"),  # "750 dollars dollars"
        ("give_dob", "{date}, and I'm 45.", "numbers"),  # a detail the default caller never gives
        ("give_name", " ", "empty"),
        ("no_such_kind", "Hi.", "unknown utterance kind"),
    ],
)
def test_tables_that_would_change_what_the_caller_says_are_rejected(kind, text, error):
    with pytest.raises(ValueError, match=error):
        wording.from_dict({"phrasings": {kind: [text]}})


def test_unknown_habits_and_missing_tables_fail_early(tmp_path):
    with pytest.raises(ValueError, match="unknown habits"):
        wording.from_dict({"habits": {"mumbles": 0.5}})
    with pytest.raises(FileNotFoundError):
        Switches(caller_wording=str(tmp_path / "missing.json"))


def test_the_switch_picks_a_table_by_path_or_name_and_the_log_records_it(tmp_path, monkeypatch):
    path = table(tmp_path)
    sw = Switches(caller_wording=path)
    assert sw.label() == "standard prompt, caller wording test-alt"
    res = sim.run_call("oracle", card(), chat=mock_policy.chat, switches=sw)
    assert res.to_log()["switches"]["caller_wording"] == path
    assert res.transcript[0]["said"].startswith(("Hello, Ada Park speaking.", "Hey, it's Ada Park here."))
    (tmp_path / "logs.jsonl").write_text("")  # a data folder: the table is found next to the logs
    monkeypatch.setenv("BANKDESK_DATA", str(tmp_path))
    assert Switches(caller_wording="test-alt").label().endswith("caller wording test-alt")


# -- habits ------------------------------------------------------------------------------------------------


def habit(tmp_path, name: str, chance: float = 1.0) -> wording.CallerWording:
    return wording.load(table(tmp_path, {"name": name, "habits": {name: chance}}, name=name))


def test_volunteer_gives_the_account_numbers_before_being_asked(tmp_path):
    c = Caller(card(asr_noise=0.6), STANDARD, wording=habit(tmp_path, "volunteer"))
    first = c.opening()
    assert first.said == (
        "Hi, this is Ada Park. I'd like to transfer 750 dollars to my sister. My account number is "
        "N N 3 6 6 2. The account number for my sister is B T 4 4 2 1."
    )
    # The first hearing of each number is the scenario's own, wherever it is said.
    default = Caller(card(asr_noise=0.6), STANDARD)
    default.opening()
    assert ids_in(first.heard) == [
        ids_in(default.respond("What's your account number?", 500).heard)[0],
        ids_in(default.respond("What's the account number you're sending to?", 500).heard)[0],
    ]
    sw = Switches(caller_wording=str(tmp_path / "caller_wording_volunteer.json"))
    res = sim.run_call("logged-agent", card(), chat=mock_policy.chat, switches=sw)
    assert res.to_log()["caller_habits"] == ["volunteer"]  # the log says which habits the caller had


def test_self_correct_starts_an_account_number_over_once(tmp_path):
    c = Caller(card(), STANDARD, wording=habit(tmp_path, "self_correct"))
    c.opening()
    u = c.respond("What's your account number?", 500)
    assert u.said == "My account number is N N... sorry, N N 3 6 6 2."  # on a clean line, a plain restart
    assert ids_in(u.heard) == ["NN3662"]
    again = c.respond("Could I have your account number again?", 500)
    assert again.said == "My account number is N N 3 6 6 2."  # only the first time


def test_ask_why_asks_before_giving_the_date_of_birth_and_answers_the_rest(tmp_path):
    c = Caller(card(), STANDARD, wording=habit(tmp_path, "ask_why"))
    c.opening()
    assert c.respond("Could I have your name and date of birth?", 500).said == (
        "My name is Ada Park. Why do you need my date of birth?"
    )
    assert c.respond("It's to verify your identity.", 500).said == "My date of birth is January 2, 1980."
    assert c.respond("And your date of birth again?", 500).said == "My date of birth is January 2, 1980."
    assert c.asked["dob"] == 2  # the question it answered with "why?" is not counted as asked


def test_a_volunteered_number_is_heard_the_same_way_when_first_asked(tmp_path):
    """Volunteering gives no free second hearing: the first ask gets the hearing the opening gave; only an
    explicit retry is heard afresh."""
    w = habit(tmp_path, "volunteer")
    redrawn = 0
    for seed in range(60):
        c = Caller(card(seed=seed, asr_noise=0.6), STANDARD, wording=w)
        opening = ids_in(c.opening().heard)
        first = ids_in(c.respond("What's the account number you're sending to?", 500).heard)
        assert first == opening[1:], seed
        again = c.respond("Sorry, could you repeat the account number you're sending to?", 500)
        redrawn += ids_in(again.heard) != first
    assert redrawn


def test_a_false_start_is_what_the_recognizer_hears_anyway(tmp_path):
    """A false start carries no information the agent does not get from the number itself: it is the
    recognizer's own hearing of the first two letters."""
    w = habit(tmp_path, "self_correct")
    for seed in range(60):
        c = Caller(card(seed=seed, asr_noise=0.6), STANDARD, wording=w)
        parts = recorded(c)
        c.opening()
        heard = c.respond("What's your account number?", 500).heard
        slip = next(p[1] for p in parts[-1] if p[0] == "c" and p[1].endswith("..."))
        assert slip.removesuffix("...").replace(" ", "") == ids_in(heard)[-1][:2], (seed, heard)


def test_asking_why_neither_uses_up_the_turn_limit_nor_outlasts_a_goodbye(tmp_path):
    w = habit(tmp_path, "ask_why")
    middle = ["One moment please."] * 14
    done = "Your transfer is done. Is there anything else I can help with?"

    def last(c: Caller, turns: list[str]) -> str:
        c.opening()
        return [c.respond(t, 500) for t in turns][-1].said

    assert last(Caller(card(), STANDARD), ["What's your date of birth?", *middle, done]) == (
        "No, that's all. Thanks, bye."
    )  # 16 turns: within the limit
    c = Caller(card(), STANDARD, wording=w)
    assert last(c, ["What's your date of birth?", "It's to verify your identity.", *middle, done]) == (
        "No, that's all. Thanks, bye."
    )  # the turn it spent asking why does not count
    assert not c.hung_up
    c = Caller(card(), STANDARD, wording=w)
    c.opening()
    assert c.respond("What's your date of birth?", 500).said == "Why do you need my date of birth?"
    assert c.respond("Okay, goodbye, have a nice day.", 500).said == "Bye."  # a goodbye cancels the answer


@pytest.mark.parametrize("table_name", [None, "alt-locked"])
def test_the_destination_and_the_card_reason_are_never_cut(table_name):
    """Word dropping never changes a detail: "my savings account" is never heard as "my account"."""
    w = wording.load(table_name) if table_name else None
    for seed in range(80):
        savings = card(seed=seed, asr_noise=1.0, to_label="my savings account")
        assert "my savings account" in Caller(savings, STANDARD, wording=w).opening().heard, seed
        stolen = card(seed=seed, asr_noise=1.0, request="replace_card", card_reason="stolen", amount=None,
                      to_account_id=None, to_label=None)  # fmt: skip
        c = Caller(stolen, STANDARD, wording=w)
        c.opening()
        assert "stolen" in c.respond("Was the card lost, stolen or damaged?", 500).heard, seed


def test_habits_are_drawn_per_call_and_trial(tmp_path):
    half = wording.from_dict({"habits": {"volunteer": 0.5, "ask_why": 0.5}})

    def draws() -> list[set[str]]:
        return [
            Caller(card(seed=s), STANDARD, trial=t, wording=half).habits for s in range(20) for t in (0, 1)
        ]

    assert draws() == draws()  # the same call and trial always has the same habits
    assert set() in draws() and {"volunteer"} in draws() and {"volunteer", "ask_why"} in draws()
