"""Build the workshop notebooks from this readable script: ``python content/build_notebooks.py``.

Each notebook is a list of cells: ``md(...)`` for text and ``code(...)`` for code. Helpers live in
``bankdesk``.

Notebooks 00 to 02 go to ``content/notebooks/``. Notebook 03 goes to ``content/held/notebooks/``:
the hub installs it outside the live content until the organiser runs ``./workshop
release-notebooks`` (the speaker announces it; attendees then run ``ws.update_notebooks()``).
Optional notebooks off the main path go to ``content/extras/`` (attendees get them with the rest).
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from bankdesk.fixes import FIX_EXAMPLES
from bankdesk.recipes import SEEDS

OUT = Path(__file__).resolve().parent / "notebooks"
HELD = Path(__file__).resolve().parent / "held" / "notebooks"
EXTRAS = Path(__file__).resolve().parent / "extras"


def settings(*modules: str, sdk: bool = True, extra: str = "") -> str:
    """The first code cell of a notebook: the imports this notebook uses, then the sample size, which the
    organisers set for the whole event (``EVENT_CALLS`` on the hub, read from ``ws.status()``)."""
    lines = [
        *(["import workshop as ws"] if sdk else []),
        f"from bankdesk import {', '.join(sorted({*modules, 'nb'}))}",
        "",
        "# Calls per test set, the same for everyone (the organisers set it).",
        "N_CALLS = nb.event_calls()",
        *([extra] if extra else []),
        'print(f"Calls per test set: {N_CALLS}")',
    ]
    return "\n".join(lines)


def _words(xs) -> str:
    """(0, 1, 2) -> '0, 1 and 2'."""
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# Notebook text follows recipes.SEEDS. The size is the base model's standard size, read at run time
# (the text never names a number that depends on the base model).
SEED_TEXT = f"{len(SEEDS)} seeds ({_words(SEEDS)})"


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


# ---------------------------------------------------------------------------------------------
# 00 Start here
# ---------------------------------------------------------------------------------------------

NB00 = [
    md("""
# 0. Start here
*About 5 minutes.*

Today you take a small open model that answers the phone for a fictional bank, and you make it better
at the conversation.

You work alone, at your own pace. Each notebook has a main path from top to bottom, and extras at the
end if you finish early. Your table talks at set moments. On the room view (the projector), a table's
score is its best member's result.
"""),
    md("""
**How to run a notebook.** Click a code cell and press Shift+Enter. Run the cells from top to bottom.
If you would rather watch, use *Run > Run All Cells* and read along.
"""),
    code(settings("nb", "scenarios", "sim")),
    md("""
## Who am I?
Your username starts with your table number. You can use your own models and your tablemates'.
"""),
    code("ws.me()"),
    md("""
## The GPU pool
Nobody here touches a GPU. Your notebook talks to one service. It queues training runs on whichever
GPU is free, and it serves every person's model from one shared copy of the base model.
"""),
    code("nb.show_pool()"),
    code("nb.show_base_model()"),
    code("ws.models()[:8]"),
    md("""
## The task
Callers phone the bank to replace a card, move money, reset a password or book an appointment.
The agent verifies who they are, then uses tools such as `verify_caller` and `transfer_money`.
This is the policy the agent gets as its system prompt:
"""),
    code("nb.show_prompt()"),
    md("""
## A scenario card
Each simulated call comes from a card with hidden true details. The agent never sees the card.
Code checks the account database at the end of the call against it.
"""),
    code("""
calls = scenarios.standard_set()
card = calls[3]
nb.show_card(card)"""),
    md("""
## One call with the untuned base model
The calls are simulated. A script plays the caller, and text noise stands in for speech recognition:
it swaps letters and digits the way a phone line and a recognizer do. Lines marked `agent heard` show
the noisy text when it differs from what the caller said. The agent only ever sees the noisy text.
"""),
    code("""
r_base = sim.run_call("base", card)
r_base.show()"""),
    md("## The same call with Claude"),
    code("""
r_claude = sim.run_call("claude", card)
r_claude.show()"""),
    md("""
Look at three things: the outcome and its dollars, what the simulated noise changed, and the average
wait (how long the caller waited for each reply).
"""),
    md("""
### Your turn
Try another card. Card 4 is an impostor. Card 6 is a noisy line where a misheard account number
belongs to someone else.
"""),
    code("""
card = calls[6]  # try 4, 6 or 7
nb.show_card(card)
sim.run_call("base", card).show()"""),
    md("""
**Talk at your table (2 minutes).** What did the base model get wrong? Would you have caught it
from the transcript alone, without the card?

Next: `01_what_you_care_about`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 01 What you care about
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Decide what you care about
*About 10 minutes.*

Write the evaluation before you build anything. The way you score calls decides which agent looks best.
"""),
    code(settings("nb", "scenarios", "score", "sim", sdk=False)),
    md("""
## Three agents on the same calls
- `claude`: Claude Haiku 5.5 with the standard prompt.
- `base`: the untuned base model with the same prompt.
- `approve-everything`: a script that does whatever the caller asks and never checks anything.
"""),
    md("""
## Predict first
Before you run them, guess. Which agent makes the most dollars per call? Which one is right most
often? Answer each with `claude`, `base` or `approve-everything`. Your guesses go to the room view
(`nb.predict_choice` checks the answer, then calls `ws.predict`). Run the cell again to change a guess.
"""),
    code("""
MOST_DOLLARS = ""   # Your turn: "claude", "base" or "approve-everything"
MOST_ACCURATE = ""  # Your turn: the same three choices
nb.predict_choice("most-dollars", MOST_DOLLARS)
nb.predict_choice("most-accurate", MOST_ACCURATE)"""),
    md("## Run them"),
    code("""
calls = scenarios.standard_set(N_CALLS)
results = {
    "claude": sim.run_eval("claude", calls),
    "base": sim.run_eval("base", calls),
    "approve-everything": sim.run_eval("approve-everything", calls),
}"""),
    md("""
## Three ways to score them
- **Resolution rate**: share of calls where the agent carried out a request, right or wrong (calls
  that end in a hang-up do not count). Many dashboards show a number like this. It counts a wrong
  change as resolved.
- **Accuracy**: share of calls where the agent did the right thing, including saying no.
- **Dollars per call**: +$12 for a correct resolution, -$25 for a wrong change to an account,
  -$4 for a hang-up, $0 for a call that ends with nothing done.

The *90% interval* is a bootstrap over calls: resample the calls many times and see how far the
average moves. With few calls it is wide.

To compare two agents, do not compare their two intervals. Pair them instead: the same calls, the
difference call by call, and a bootstrap interval of that difference. Notebooks 2 and 3 do this. If the
interval of the difference includes zero, you have not shown a difference.

Next to the dollars, every table shows **requests carried out**: the calls where the agent changed an
account, right or wrong. A call where nothing happens costs $0, so an agent that does nothing can look
fine in dollars. This count shows it.
"""),
    code("""
table = score.compare(results)
table"""),
    md("## Rank them three ways"),
    code("nb.rankings(table)"),
    md("""
Did the order change? A wrong change costs as much as six hang-ups, so an agent that fails loudly
can fall below one that fails quietly.
"""),
    md("## Your guesses next to what happened, and the room's guesses"),
    code("nb.prediction_check(table)"),
    md("## Where did the money go?"),
    code('score.failures(results["approve-everything"])'),
    code('results["approve-everything"].worst(1)[0].show()'),
    md("""
### Your turn: change the prices
A wrong transfer at a real bank can cost far more than $25 (fraud losses, a complaint, a regulator).
A hang-up can cost more if the caller leaves the bank. Pick your own prices and see if the ranking moves.
No new calls are needed: the outcomes stay the same, only their prices change.
"""),
    code("""
prices = score.Prices(correct=12, wrong_change=-100, hang_up=-4)
nb.rankings(score.compare(results, prices=prices))"""),
    md("""
**Talk at your table (2 minutes).** Which number does your company's dashboard show today?
What would a wrong change to an account cost you? Were your guesses right?
"""),
    md("""
## One more prediction, for the next talk
The bank has 2,000 logged calls from its current agent. There are eight ways to turn them into
training data: keep every call or only the successful ones, keep the replies as logged or fix them
with hindsight, and show one rule or varied rules in the prompts. The organisers trained a model on
each before the event. Which way works best? Answer with its number. The speaker shows the room's
answers next to the results.
"""),
    code("nb.show_design_choices()"),
    code("""
BEST_DESIGN = None  # Your turn: a number from 1 to 8
nb.predict_design(BEST_DESIGN)"""),
    md("Next: `02_fix_one_failure`."),
]

# ---------------------------------------------------------------------------------------------
# Extra: design your data (off the main path; the organisers pre-trained every design and seed)
# ---------------------------------------------------------------------------------------------

EXTRA_DESIGN = [
    md("""
# Extra: design your training data
*Optional, about 25 minutes: design, predict, train, score, post.*

You have 2,000 logged calls from the bank's current agent. It is decent but makes mistakes.
How you turn these logs into training examples decides what your model learns. The live model in
notebook 2 is one of these designs: it copies every call as logged.
"""),
    code(settings("data", "nb", "recipes", "score", sdk=False)),
    code("""
logs = data.load_logs()
nb.show_logs_summary(logs)"""),
    md("""
## Two logged calls with the same mistake
The agent changed an account before verifying the caller. In the call log, both calls look resolved.
Against the hidden truth, the first was a wrong change.
"""),
    code('nb.show_log(nb.find_log(logs, "before verifying", scored="wrong_change"))'),
    md("""
The second went fine by luck: the caller was who they said, and the number was heard right.
Training data that keeps "successful" calls keeps this one, and teaches the model to skip verification.
"""),
    code('nb.show_log(nb.find_log(logs, "before verifying", scored="correct"))'),
    md("""
## Three choices
- **Keep**: `all` keeps every logged call. `successful` keeps only calls whose request was carried out
  and scored well.
- **Labels**: `logged` keeps the agent's replies as they were, mistakes included. `hindsight` rewrites
  every reply with a labeler that reads the whole call and knows how it should have ended (in practice
  a strong model or a person; here a script plays the labeler).
- **Rules**: `fixed` gives every example the bank's prompt with its one second-check amount. `varied`
  gives each call's prompt a different amount.

Every training run uses the standard size for today's base model (`SIZE` below). The three choices
together are your *design*, named `keep-labels-rules`, for example `all-hindsight-varied`.
"""),
    code("nb.show_choices()"),
    md("""
## Your design
Each person starts on a different design and training seed (more on seeds below), so that together the
room tries all of them. If you have a hunch, change the design.
"""),
    code("""
KEEP, LABELS, RULES, SIZE, SEED = nb.starting_design()
# Your turn: to choose yourself, remove the # on the next line and edit it.
# KEEP, LABELS, RULES = "all", "hindsight", "fixed"
DESIGN = nb.show_design(KEEP, LABELS, RULES, SIZE, SEED)"""),
    md("""
## What curation did: your design next to "copy everything"
`all-logged-fixed` copies every logged reply as it is. Compare the two columns: calls kept and dropped,
correct refusals kept, mistakes copied or fixed, and whether every label follows the amount written in
its own prompt. The last rows count the same things in the random examples your run trains on.
"""),
    code("recipes.compare_designs(logs, [DESIGN, recipes.COPY_EVERYTHING], size=SIZE)"),
    md("""
## Read a few examples
Each example is one agent turn: the conversation so far (the prompt) and the reply the model learns
(the completion).
"""),
    code("""
ts = recipes.training_set(DESIGN, SIZE, logs, seed=SEED)
print(f"{ts.name}: {len(ts.rows)} examples, training settings {ts.settings}")
nb.show_examples(ts.rows, k=2)"""),
    md("""
### Your turn
Look at refusals (`kind="refusal"`), copied mistakes (`kind="copied"`) or fixed ones (`kind="fixed"`).
With `logged` labels and `varied` rules, look at `kind="other-rule"`: the prompt says one amount and the
reply follows another. What would a model learn from that?
"""),
    code('nb.show_examples(ts.rows, k=2, kind="refusal")'),
    md("""
## Predict, then train
Guess your model's dollars per call on the standard calls before you see it. Notebook 1 has Claude's
and the base model's numbers for scale. Your guess goes to the room view, next to what you get.
"""),
    code("""
MY_GUESS = None  # Your turn: dollars per call, e.g. 3.5 or -1
nb.predict_number(f"score-{ts.recipe}", MY_GUESS)"""),
    md("""
Training is LoRA fine-tuning of the base model on your examples. A training run starts from random
numbers, set by its *seed*: the adapter's starting weights and the order it reads the examples in.
Every design was trained before the event with """ + SEED_TEXT + """, with exactly these examples and
settings, so yours is ready in seconds. Your seed is the `-s` number at the end of your adapter's
name. Someone with the same design may have another seed; the room view shows how far apart the
seeds land. Your own data (the extras at the end) trains live: a few minutes, in a queue for a free GPU.
"""),
    code("""
ADAPTER = nb.train_design(ts)
ADAPTER"""),
    md("""
## Score it on the standard calls
Calls that fail to run (a network error, no GPU free) are left out of every number and never count
against a model.
"""),
    code("""
mine = nb.evaluate(ADAPTER, n=N_CALLS, sets=("standard",))
nb.you_predicted(f"score-{ts.recipe}", score.summarize(mine["standard"])["dollars_per_call"])"""),
    md("""
## You, the base model and Claude
*baseline* rows were run before the workshop, on the same calls you just ran. *Calls completed* shows
completed out of attempted calls. `shared/live` is the live model from notebook 2.
"""),
    code('nb.comparison(mine, ADAPTER, baselines=("claude", "base", "shared/live"), tablemates=False)'),
    md("""
## Post to the leaderboard
The room view ranks by dollars per call on the standard calls. A table's score is its best member's result.
"""),
    code("nb.submit(mine, ts.recipe)"),
    md("""
**Talk at your table (3 minutes).** Which design did each of you train? Whose result surprised you,
compared with their guess? Which choice do you think mattered most? Find someone with your design but
another seed. How far apart are you?
"""),
    md("""
## Extras, if you finish early

### Try another design
Change `KEEP`, `LABELS`, `RULES` or `SEED` in the design cell and run from there down.
Pre-trained designs and seeds are ready in seconds. Changing only `SEED` shows how much the seed alone
moves your score.

### Your own data
Write your own filter over the logged calls (a function that gets one call and returns True to keep it),
then train it. It trains live, so it takes a few minutes: set `TRAIN_CUSTOM = True` when you want that.
`custom_rows` is a plain list of examples, so you can also edit replies in it yourself before training.
"""),
    code("""
def my_filter(log):
    # Your turn: return True to keep a logged call. This one keeps calls without a logged mistake.
    return not log["mistakes"]

custom = recipes.build_design(DESIGN, logs, keep=my_filter, name="custom")
custom_rows = recipes.sample(custom, SIZE)
recipes.describe(custom_rows)"""),
    code("""
TRAIN_CUSTOM = False  # Your turn: True trains it (live, a few minutes), scores it and posts it as "custom"
if TRAIN_CUSTOM:
    CUSTOM_ADAPTER = nb.train_rows(custom_rows, name=f"custom-{SIZE}")
    custom_mine = nb.evaluate(CUSTOM_ADAPTER, n=N_CALLS, sets=("standard",))
    nb.submit(custom_mine, "custom")"""),
]

# ---------------------------------------------------------------------------------------------
# 02 Fix one failure (the core hands-on)
# ---------------------------------------------------------------------------------------------

NB02 = [
    md("""
# 2. Fix one failure
*About 35 minutes: find what the live model gets wrong, try the obvious fix, then build your own.*

The bank already answers its phone with a small model: the *live model*. You find what it gets wrong,
pick one kind of failure, and train the live model a little further to fix it. First you see what the
obvious fix does. Then you build your own, train it, and check what it fixed and what it broke.
"""),
    code(settings("fixes")),
    md("""
## 1. Meet the live model
The live model is the base model trained by copying the old agent's logged calls as they were,
mistakes included (the design `all-logged-fixed`). The organisers trained it before the event and ran
it on every test call, so its numbers appear at once. *Ordinary calls* are the standard test calls: a
mix of everything callers ask for.
"""),
    code("fixes.live_table(n=N_CALLS, types=False)"),
    md("""
*Requests carried out* counts calls where the agent changed an account, right or wrong. *Said no*
counts calls that ended with the agent refusing. Read both next to the dollars.
"""),
    md("""
## 2. Find what goes wrong
Calls the live model got wrong, one per kind of failure, played again now. Each call's hidden truth is
at the top. Read them before you look at any table: what went wrong in each?
"""),
    code("MYSTERY = fixes.mystery_calls(k=4)"),
    code("""
MY_GUESSES = {  # Your turn: a few words per call
    1: "",
    2: "",
    3: "",
    4: "",
}
fixes.reveal(MY_GUESSES, MYSTERY)"""),
    md("""
The same failures, counted. Each failure type has 30 test calls of its own: fresh calls where that
failure can happen. For each type: how many of its own test calls the live model gets wrong, and what
the type cost on the ordinary calls. *Dollars lost* is what a correct call would have earned, minus what
the call earned.
"""),
    code("fixes.live_failures()"),
    md("""
## 3. Pick one failure
You start on a type the live model often gets wrong (*a default pick* above). Tablemates usually start
on different ones. To pick another type, remove the # on the second line.
"""),
    code("""
FAILURE = fixes.assigned_failure()
# FAILURE = "misheard"  # Your turn: impostor, misheard, second-check, phone-limit or repeats-itself
fixes.show_failure(FAILURE)"""),
    md("""
## 4. Round 1: the obvious fix
The obvious fix is to correct the logs: take the logged calls of this kind and rewrite the agent's
replies the way they should have gone. The organisers trained exactly that from the live model for
every failure type before the event, with the same """ + str(FIX_EXAMPLES) + """ examples for
everyone, so you see the result at once.

Before you look: will it fix your failure's test calls? Will it break ordinary calls? Answer `"yes"`
or `"no"`. Your answers go to the room view.
"""),
    code("""
FIXES_ITS_CALLS = ""        # Your turn: "yes" or "no"
BREAKS_ORDINARY_CALLS = ""  # Your turn: "yes" or "no"
fixes.predict(FAILURE, FIXES_ITS_CALLS, BREAKS_ORDINARY_CALLS)"""),
    md("""
A fix is checked on your failure's 30 test calls and on `N_CALLS` ordinary calls, each call paired with
the live model's result on the same call. *Fixed* is judged by your failure's own mistakes, counted
before (the live model) and after (the fix) on the calls both completed, with a 90% interval of the
drop. *Fixed*: clearly fewer. *Inconclusive*: fewer, but the interval includes zero. *Not fixed*: no
fewer. The change in dollars is reported next to it, with its own interval.
"""),
    code("""
FIRST = fixes.check(fixes.obvious_fix(FAILURE), FAILURE, n=N_CALLS, name="the obvious fix")
print(FIRST.verdict())
FIRST.table()"""),
    md("Your predictions next to what happened, and the room's:"),
    code("fixes.prediction_check(FIRST)"),
    md("Why? Look at what it learned from. *LEARNS* is the reply the model is trained to give."),
    code("""
FIRST_DATA = fixes.obvious_fix_data(FAILURE)
fixes.describe(FIRST_DATA, FAILURE)"""),
    code("fixes.show_examples(FIRST_DATA, k=2)"),
    md("""
**Talk at your table (2 minutes).** What did the obvious fix improve, and what did it break? Did your
tablemates' obvious fixes go the same way?
"""),
    md("""
## 5. Round 2: your fix
Now build data that keeps what worked and avoids what broke. Each building block is one line and gives
a list of examples:
- `fixes.relabeled(FAILURE)`: logged calls of your type, rewritten with hindsight, as in round 1. A
  rewritten call stops once a corrected reply would change what happens next, so the later steps of a
  call are rarely taught.
- `fixes.generated(FAILURE)`: new calls of your type, handled from start to end by a script that follows
  the policy exactly. Every step is shown, but only for this kind of call.
- `fixes.ordinary()`: ordinary logged calls, as logged. They remind the model of everything else, so it
  does not forget it.
- `fixes.from_logs(my_filter)`: logged calls you choose with your own function (see the extras).

`fixes.mix(...)` puts blocks together. A fix has 50 to 150 examples. Which calls go in is drawn at random
with a seed of your own (from your username), so your run differs from your tablemates' even on the
same failure type.
"""),
    code("""
MY_DATA = fixes.mix(  # Your turn: change the blocks or the numbers
    fixes.generated(FAILURE, n=60),
    fixes.ordinary(n=40),
)
fixes.describe(MY_DATA, FAILURE)"""),
    code("fixes.show_examples(MY_DATA, k=2)"),
    md("""
## 6. Train
This is real training on a GPU: the live model, trained further on your examples. One run takes about
80 seconds, and each GPU trains one run at a time. Everyone in the room trains about now, so your run
may wait in a queue. Here is the queue right now:
"""),
    code("nb.show_queue()"),
    md("""
While it waits, the line below shows its place. If you run the cell again with the same examples, you
get the model you already trained, at once.
"""),
    code("""
MY_FIX = fixes.train_fix(MY_DATA, FAILURE)
MY_FIX"""),
    md("""
## 7. Check it
The same check as round 1, on the same calls. Only your model runs now: the live model's results are
stored.
"""),
    code("""
check = fixes.check(MY_FIX, FAILURE, n=N_CALLS)
print(check.verdict())
check.table()"""),
    md("The live model, the obvious fix and your fix, on the same calls:"),
    code("fixes.side_by_side(FIRST, check)"),
    md("Why calls went wrong, before and after:"),
    code("check.causes()"),
    md("""
*Fix minus live*: the change in dollars per call, call by call, with a 90% interval. If the interval
includes zero, there is no clear difference.
"""),
    code("check.changes()"),
    md("The calls whose outcome changed: the ones your fix now gets right, and the ones it broke."),
    code("check.changed_calls()"),
    code("check.show_changed(k=1)"),
    md("""
## 8. Post to the room
The room view shows every fix: its failure type, where its data came from, the change on its own calls
and on ordinary calls, and how many requests it carried out.
"""),
    code("RECIPE = fixes.post(check, MY_DATA)"),
    md("""
**Talk at your table (3 minutes).** Who broke what? Whose fix kept the model helpful? What did you
change after round 1, and did it work?
"""),
    md("""
## 9. Go again (optional)
Go again if the queue is short. A second run joins the back of the queue, so look at it first:
"""),
    code("nb.show_queue()"),
    md("""
Look at what broke and change the data to avoid it. If it stopped carrying out requests, give it more
ordinary calls. If it loops or repeats itself, look at which reply dominates the data. Then set
`GO_AGAIN = True` to train, check and post again.
"""),
    code("""
GO_AGAIN = False  # Your turn: True trains another fix. Go again if the queue is short.
FIX_DATA_2 = fixes.mix(
    fixes.generated(FAILURE, n=50),
    fixes.ordinary(n=50),
)  # Your turn: change the blocks or the numbers
if GO_AGAIN:
    MY_FIX_2 = fixes.train_fix(FIX_DATA_2, FAILURE)
    check_2 = fixes.check(MY_FIX_2, FAILURE, n=N_CALLS)
    print(check_2.verdict())
    fixes.post(check_2, FIX_DATA_2)
else:
    fixes.describe(FIX_DATA_2, FAILURE)"""),
    md("""
## Extras, if you finish early

### Your own data
Write a function that gets one logged call and returns True to keep it. `fixes.from_logs` turns the
calls you keep into examples, rewritten with hindsight (or `labels="logged"` to keep them as logged).
"""),
    code("""
def my_calls(log):
    # Your turn: return True to keep a logged call. This one keeps calls that ended in a hang-up.
    return log["score"]["outcome"] == "hang_up"

OWN_DATA = fixes.mix(fixes.from_logs(my_calls, n=60), fixes.ordinary(n=40))
fixes.describe(OWN_DATA, FAILURE)"""),
    code("""
TRAIN_OWN = False  # Your turn: True trains it (about 80 s plus the queue), checks it and posts it
if TRAIN_OWN:
    OWN_FIX = fixes.train_fix(OWN_DATA, FAILURE)
    check_own = fixes.check(OWN_FIX, FAILURE, n=N_CALLS)
    print(check_own.verdict())
    fixes.post(check_own, OWN_DATA)"""),
    md("""
### Combine two fixes
Fix a second type, starting from your fixed model instead of the live model. Then check both types.
"""),
    code("""
SECOND = "phone-limit"  # Your turn: another type
COMBINE = False  # Your turn: True trains it and checks both types
if COMBINE:
    BOTH = fixes.train_fix(fixes.mix(fixes.generated(SECOND, n=60), fixes.ordinary(n=40)), SECOND, start=MY_FIX)
    for kind in (FAILURE, SECOND):
        print(fixes.check(BOTH, kind, n=N_CALLS).verdict())"""),
    md("""
### Design the whole training set
`extras/design_your_data` builds the live model's kind of training set from scratch: eight ways to
turn the logs into training data, each trained before the event.

**Notebook 3** arrives when the speaker announces it. Then run the cell below and open
`03_the_rule_changes`. It adds new notebooks and never overwrites your edits.
"""),
    code("ws.update_notebooks()"),
]

# ---------------------------------------------------------------------------------------------
# 03 The rule changes (held back until the speaker releases it)
# ---------------------------------------------------------------------------------------------

NB03 = [
    md("""
# 3. The bank changes a rule
*About 20 minutes.*

**The bank lowered the second-check amount from $1,000 to $500.** From today, every transfer above $500
needs the one-time code.

Your fix and the live model were both trained before the change. For Claude, only the number in its
prompt changes. Which one copes, and what would you do about it?
"""),
    code(settings("fixes", "nb", "score", sdk=False)),
    md("""
## Your model
Your newest adapter, usually your fix from notebook 2 (the live model if you have none). To evaluate
another one, put its full id in `MINE`.
"""),
    code("""
MINE = nb.my_latest_adapter() or fixes.LIVE
RUN = nb.recipe_of(MINE) or fixes.posted_recipe(MINE) or "custom"
print("Evaluating:", MINE, "| recipe:", RUN)"""),
    md("""
## Predict first
Guess your model's dollars per call on calls under the new rule. Your guess goes to the room view.
"""),
    code("""
MY_RULE_GUESS = None  # Your turn: dollars per call after the change, e.g. 1.5
nb.predict_number(f"rule-{fixes.question_slug(RUN)}", MY_RULE_GUESS)"""),
    md("""
## Run it on both test sets
- **Rule-change calls**: mostly transfers between $500 and $1,000, where the change matters. The prompt
  your model gets says $500.
- **Standard calls**: again, so your post carries both numbers (the room view plots one against the other).
"""),
    code("""
mine = nb.evaluate_mine(MINE, n=N_CALLS)
nb.you_predicted(f"rule-{fixes.question_slug(RUN)}", score.summarize(mine["rule_change"])["dollars_per_call"])"""),
    md("""
## Your model next to the live model
The same calls, paired, on both sets. The live model's results were run before the workshop.
"""),
    code("nb.versus_baseline(mine, fixes.LIVE)"),
    code("""
if MINE.startswith("shared/"):
    print("Not posting: this is the live model, not your adapter.")
else:
    nb.submit(mine, RUN)"""),
    md("""
## Where a rule lives
A rule can live in four places. Each has a cost:
- **The prompt**: easy to change, but every turn gets longer and slower.
- **A workflow** (one prompt per step): keeps the agent on script, breaks when callers go off script.
- **A check in code**: always applies, but only blocks bad actions. It cannot fix a misheard account number.
- **The model's weights**: fast and consistent, but needs training data, and retraining when rules change.

Your model is the fourth, with one addition: its prompt says $500 too. So its condition is
*trained weights plus the updated prompt*. Claude now tries the first three, with $500 in place of $1,000.
"""),
    code("nb.show_setups()"),
    md("Claude's answers are cached for the whole room, so these runs take seconds."),
    code("""
claude = nb.run_setups("claude", N_CALLS)
nb.setup_table(claude)"""),
    code("nb.failures_by(claude)"),
    md("""
## One table for everything
You, Claude in each setup, and the baselines run before the workshop: Claude with the standard prompt,
the base model, the live model (`shared/live`), and every design the organisers trained
(`shared/<design>-<size>-s<seed>`, one row per design). Each number is on the same calls you ran. Your own row is
trained weights plus the updated prompt. Each pre-trained design is one row: the mean over its seeds, and the seed range
(lowest to highest dollars per call) on each set. That range is the spread we observed across """ + str(len(SEEDS)) + """
training runs of the same design. A difference inside it is not shown to be real. *Median wait* is the
median time a caller waited for a reply. Which designs survived the rule change? Which did not, and why?
"""),
    code("nb.rule_change_table(mine, MINE, claude)"),
    md("""
## Failure clinic
Your model's failures on both sets, grouped by type, with the dollars each type lost.
"""),
    code("nb.failure_types(mine)"),
    code("nb.show_failure_examples(mine)"),
    md("""
For each type, where does the fix belong? One of `prompt`, `workflow`, `code-check`, `training-data`
or `weights`. Your votes go to the room view.
"""),
    code("""
VOTES = nb.blank_votes(mine)
VOTES"""),
    code("""
# Your turn: fill in each vote, e.g. VOTES["acted for an impostor"] = "training-data"
nb.vote_fixes(VOTES)
nb.fix_votes(VOTES)"""),
    md("""
## Is reinforcement learning worth it?
RL pays off when both of these hold:
1. **Code can compute the reward.** Here it can: the final account database.
2. **The simulated callers behave like real ones.** Simulated callers are clearer, more patient and
   more predictable than real ones. A policy trained against them can learn to
   exploit them (for example, asking every caller to spell everything).

If the second one is doubtful, stop at fine-tuning and spend the effort on better data.
"""),
    code('''
PLAN = """
Biggest failure: ...
Where the fix lives: ...
RL worth it? ... because ...
"""  # Your turn: fill this in. It goes to the leaderboard with your numbers.'''),
    md("""
## Post your plan
Posting again adds your plan to your numbers. The room view counts each person's best result once, and
a table's score is its best member's.
"""),
    code("""
if not MINE.startswith("shared/"):
    nb.submit(mine, RUN, notes=PLAN)
nb.table_leaderboard()"""),
    md("""
**Talk at your table (5 minutes).** Whose fix survived the rule change? Would you fix your biggest
failure in the prompt, a workflow, a code check, the training data or the weights? Is RL worth it here?
"""),
    md("""
## Extras, if you finish early

### Another model
Put the id of another fix (or a design from `extras/design_your_data`) in `MINE` at the top of this
notebook and run it again.

### Where Claude's setups broke
Find a call where the workflow broke because the caller added a second request, and a call where the
code checks blocked nothing because the account number itself was misheard.
"""),
    code("""
broke = claude[("workflow", "standard")].find("missed part")
broke[0].show() if broke else print("None in this sample.")"""),
    code("""
misheard = [r for (s, _), res in claude.items() if s == "code_checks" for r in res.find("misheard")]
misheard[0].show() if misheard else print("None in this sample.")"""),
]

NOTEBOOKS = {
    "00_start_here": NB00,
    "01_what_you_care_about": NB01,
    "02_fix_one_failure": NB02,
}
HELD_NOTEBOOKS = {
    "03_the_rule_changes": NB03,
}
EXTRA_NOTEBOOKS = {
    "design_your_data": EXTRA_DESIGN,
}


def _write(cells: list, name: str, out: Path) -> Path:
    nbk = new_notebook(cells=cells)
    nbk.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbk.metadata["language_info"] = {"name": "python"}
    for i, cell in enumerate(nbk.cells):
        cell["id"] = f"{name[:2]}-{i:02d}"  # stable ids: rebuilding gives the same bytes
    nbformat.validate(nbk)
    path = out / f"{name}.ipynb"
    nbformat.write(nbk, path)
    return path


def build(out: Path = OUT, held: Path = HELD, hold: bool = True, extras: Path = EXTRAS) -> list[Path]:
    """Write notebooks 00 to 02 to ``out``, 03 to ``held`` and the optional ones to ``extras``, removing
    stale ones; returns the paths.

    ``hold=False`` (``--no-hold``) publishes everything up front: notebook 03 goes to ``out`` too.
    """
    paths = []
    plan = ((out, NOTEBOOKS), (held, HELD_NOTEBOOKS)) if hold else ((out, {**NOTEBOOKS, **HELD_NOTEBOOKS}), (held, {}))
    for folder, books in (*plan, (extras, EXTRA_NOTEBOOKS)):
        folder.mkdir(parents=True, exist_ok=True)
        for stale in folder.glob("[0-9][0-9]_*.ipynb" if folder != extras else "*.ipynb"):
            if stale.stem not in books:
                stale.unlink()
        paths += [_write(cells, name, folder) for name, cells in books.items()]
    return paths


if __name__ == "__main__":
    import sys

    for p in build(hold="--no-hold" not in sys.argv[1:]):
        print("wrote", p)
