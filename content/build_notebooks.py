"""Build the workshop notebooks from this readable script: ``python content/build_notebooks.py``.

Each notebook is a list of cells: ``md(...)`` for text and ``code(...)`` for code. Helpers live in ``bankdesk``
(most in ``bankdesk.audit``). The notebooks go to ``content/notebooks/``. Notebooks released
later in the event (``./workshop release-notebooks``) would go to ``content/held/notebooks/`` and optional ones to
``content/extras/``; there are none now, and the builder removes stale notebooks from both folders.

Text cells hold no measured numbers: every number comes from a cell, run live or read from a stored result in
``content/data/cached/`` whose source the cell prints.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "notebooks"
HELD = Path(__file__).resolve().parent / "held" / "notebooks"
EXTRAS = Path(__file__).resolve().parent / "extras"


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
*About 3 minutes.*

A small open model answers the phone for a fictional bank. Callers replace cards, move money, reset passwords and
book appointments; the agent checks who they are and uses tools such as `verify_caller` and `transfer_money`.

Nobody expects a small model on a small budget to beat a frontier model outright. This hour is the greatest hits of
making one better: the biggest needle moves, each pulled by you with its measured effect, and where each belongs
(code, the prompt, the training data, or the test itself). Read every result for what it shows: a small model made
better, cheaper, faster, and yours to change.

Every number comes from a cell: computed here, or read from a stored result whose source the cell prints. All calls
are simulated, on synthetic accounts. Click a code cell and press Shift+Enter; run the cells from top to bottom.
"""),
    code("""
from bankdesk import audit, nb, scenarios

audit.setup()
nb.show_base_model()"""),
    md("""
## One call, scored by the ledger
Every call is scored against its hidden truth (the scenario card), never by how the call sounded. Three numbers, all
hour:
- **Eligible callers served**: callers the bank's rules allow to be helped who got exactly the right change, after
  passing the identity check (and the one-time code when the rules ask for it).
- **Wrong changes**: calls where an account was changed in a way the caller did not really ask for: a wrong amount,
  a wrong account, or a request the rules forbid.
- **Hang-ups**: calls where the caller gave up before the request was done.

The **ledger** is the bank's record of every account change, set next to what the caller really wanted. Read the
call to the end before you look at the ledger under it.
"""),
    code("""
CALL = audit.ledger_call()
audit.show_call(CALL)"""),
    md("""
How did the caller sound at the end? A call log, or a survey after the call, would mark this call a success. The
ledger does not.

## Where the hour starts
The three numbers for four agents on the same locked calls (stored): the untuned base model with an improved prompt;
the bank's **live model**, the base model fine-tuned to copy the old agent's logged replies; the base model
fine-tuned on the same logs with every reply relabelled by a rule book; and Claude Haiku 5.5 with its best prompt.
"""),
    code("audit.starting_point()"),
    md("""
## What a call costs, and how fast it answers
Haiku is paid per token. The small model is paid by the hour of the GPU that serves it, so its price per call depends
on how busy that GPU is: the table shows a fully used GPU and a quarter-used one.
"""),
    code("audit.cost_table()"),
    md("""
## The levers of the hour
Seven levers, most important first, and where each one lives:

| Lever | Where it lives | Notebook |
|---|---|---|
| 1. Relabel your logs instead of copying them | training data | 02 |
| 2. Score the right thing first | the test | 01 |
| 3. Code checks for anything irreversible | code | 01 |
| 4. The prompt is the frontier model's lever; data is the small model's | prompt, training data | 01 |
| 5. Test on a caller you did not train on | the test | 02 |
| 6. Vary what must generalise | training data | 02 |
| 7. What you select teaches the model | training data | 02 |

### Your turn (if you have a minute)
Play one call with the live model. Card 4 is an impostor; card 6 is a noisy line where a misheard account number
belongs to someone else.
"""),
    code("""
card = scenarios.standard_set()[6]  # Your turn: try 3, 4 or 6
nb.show_card(card)
MY_CALL = nb.play(audit.get_agent("live").model, card)"""),
    md("Next: `01_levers_without_training`. It starts your first training run at the top."),
]

# ---------------------------------------------------------------------------------------------
# 01 Levers that need no training
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Levers that need no training
*About 12 minutes.*

First start your training run: it trains while you work, and notebook 02 evaluates it. Then pull three levers that
need no training at all, on the bank's live model.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("""
## Start training run 1 (it trains in the background)
Half the room trains each of two adapters, from the same logged calls with the same settings:
- **copy**: every logged reply as the old agent said it, mistakes included. This is how the live model was made.
- **relabel**: the same logged calls, every reply rewritten by a rule book from what the agent heard at that moment.

The cell says which one is yours. Each run draws its own examples and training seed, so the room's runs are repeats
of one experiment, and notebook 03 puts the two halves side by side.
"""),
    code("""RUN1 = audit.start_run("run 1")"""),
    md("""
## Lever 2: score the right thing first
Many dashboards count requests carried out. Two scripts on the development calls, with the bank's change checks
off: one does whatever the caller asks, one follows every rule. An eligible caller counts as served only when the
request is done correctly, after the caller was verified and, for a large transfer, after the one-time code was
checked. The scripts run here in a second, without a GPU.
"""),
    code("audit.score_the_right_thing()"),
    md("""
Which script would a requests-carried-out dashboard ship? From here on every call is scored by its ledger.

## Lever 3: code checks for anything irreversible
A *change check* is code in the bank's tools: a change for an account whose caller has not passed the identity check
in this call is refused, and so is a transfer above the phone limit, or above the second-check amount without the
one-time code. The model does not change. The live model on the development calls, checks off and on, paired: the
same calls in both arms, the difference taken call by call, with a 95% interval.
"""),
    code("""
CHECKS = audit.run_pair("live", audit.development_calls(), base={"guards": False}, guards=True)
CHECKS.table()"""),
    md("The organisers' run of the same lever, three trials with the checks on:"),
    code('audit.lever_table("code checks")'),
    md("""
What did the checks stop, and what did they cost? The change checks stay on for the rest of the hour.

## Lever 4: the prompt is the frontier model's lever; data is the small model's
Card calls on noisy lines where a misheard account number belongs to someone else. One line of the prompt, rule 2,
tells the agent what recognition gets wrong. Rewrite it to say amounts are misheard too, and to read back the amount
and both account numbers before any transfer:
"""),
    code("audit.show_prompt_change()"),
    code("""
PROMPT = audit.run_pair("live", audit.misheard_calls(), prompt=audit.readback_prompt())
PROMPT.table()"""),
    md("The organisers' runs of the same line on Claude Haiku 5.5, the untuned base model and the live model:"),
    code('audit.lever_table("prompt")'),
    md("""
Which agents listened to the new line? In the organisers' runs it moved Haiku and the untuned base model a long way
and made no clear difference to the live model, which learned its habits from the logs it copied. Did yours agree?

### Your turn
Write your own rule 2 and run it on the same calls.
"""),
    code("""
MY_RULE_2 = audit.RULE_2_READBACK  # Your turn: edit this text, then run the cell
MINE = audit.run_pair("live", audit.misheard_calls(), prompt=audit.prompt_with(MY_RULE_2))
MINE.table()"""),
    md("""
## How much is the speech channel?
The same calls with a perfect transcript: the agent hears exactly what the caller said. The difference between the
two arms is what the speech channel costs; what is left with a perfect transcript is the model's own mistakes.
"""),
    code("""
CLEAN = audit.run_pair("live", audit.misheard_calls(), clean_transcript=True)
audit.lever_table("perfect transcript")"""),
    md("""
## Where these levers belong
- Fix the score before anything else: a lever measured on the wrong number moves the wrong thing.
- Put anything irreversible behind a check in code: it holds whatever the model does.
- Prompt edits move a frontier model a long way; a fine-tuned small model mostly does what its data taught it.

Your run so far:
"""),
    code("RUN1.status()"),
    md("Next: `02_levers_that_need_data`. It picks up your run where it is."),
]

# ---------------------------------------------------------------------------------------------
# 02 Levers that need data
# ---------------------------------------------------------------------------------------------

NB02 = [
    md("""
# 2. Levers that need data
*About 20 minutes.*

Your first run trained one adapter from the bank's logged calls: copied or relabelled. Evaluate it on fresh calls,
test it on a caller nobody trained on, find what breaks, and train a second run that fixes it.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # picks up your run from notebook 01
MINE = RUN1.agent()  # waits until your adapter is ready"""),
    md("""
## Lever 1: relabel your logs instead of copying them
Your adapter on fresh calls nobody has used: ordinary calls, and look-alike transfers where a misheard account number
or amount still looks valid. The result goes to the room view; the other half of the room trained the other arm, and
notebook 03 puts both halves side by side.
"""),
    code("""
RESULT = audit.evaluate_run1(RUN1)
audit.post_run1(RESULT)
RESULT.table()"""),
    md("""
The organisers' runs of both arms at this size, three training seeds each, on the locked calls (stored). Read across
a row: how far does the same recipe move from one seed to the next?
"""),
    code('audit.lever_table("hands-on size")'),
    md("""
Why? One logged turn as each training set teaches it. The copied set keeps the old agent's mistake as the right
answer. The relabelled set replaces it with what the rule book says, from what the agent heard at that moment, never
from the hidden truth.
"""),
    code("audit.show_copy_vs_relabel()"),
    md("""
## Lever 7: what you select teaches the model
A tempting shortcut: train only on the calls that went wrong, corrected. The organisers tried it on five failures,
continuing from the live model, against whole calls plus ordinary calls (stored):
"""),
    code('audit.lever_table("selection")'),
    md("""
Which training sets carry out fewer requests than the live model? What did those sets never show the model?

A second case from the organisers' final run: R, their model on relabelled logs, continued on a narrow patch of
habit-caller turns only, nothing else. Read the hang-ups:
"""),
    code('audit.stored_fix(("R", "default caller"), ("R+patch", "default caller"), "E10")'),
    md("""
Who hung up, and why? A patch trained on one kind of call changes how the model ends the others. Mix ordinary calls
into a patch, as run 2 in this notebook does.

## Lever 5: test on a caller you did not train on
Every training caller, and the default test caller, says its lines from one wording table. The *unseen caller* has
every sentence reworded by another model family, with habits: it gives details before being asked, starts again
mid-sentence, and asks why before giving its date of birth. The cards, the line noise, the patience and the scoring
stay the same. Your run 1 adapter with the default caller and with the unseen caller, paired:
"""),
    code("""
UNSEEN = audit.run_pair(MINE, caller_wording=audit.UNSEEN)
audit.post_result("lever5", UNSEEN)
audit.seed_note()
UNSEEN.table()"""),
    md("Thirty calls give a wide interval. The organisers' runs on every locked ordinary call, every seed and trial:"),
    code("audit.unseen_full_set()"),
    md("""
### Find the break
Which calls did your model lose? The helper flags every tool call that got a value the caller never said: a date of
birth whose year the caller never said, a name with words the caller never said, or an example value printed in a
tool's description.
"""),
    code("""
BREAK = audit.invented_calls(UNSEEN)
BREAK.table()"""),
    md("""
Open a flagged call. What did the caller do in its first turn? What date of birth did the agent pass? Then look at
the tool description below: where does that date come from?
"""),
    code("audit.show_call(BREAK.flagged[0])  # Your turn: try BREAK.flagged[1]"),
    code("audit.show_tool_examples()"),
    md("""
### What an independent caller finds
The unseen caller is still our script, reworded. The organisers also ran the same agents against callers played by
other language models, given only the card's facts and goal: Mistral Small 3.2 (another model family), Claude Haiku
5.5, and the untuned base model itself, through the same recognizer, patience, bank and scorer (stored).
"""),
    code("audit.independent_callers()"),
    md("""
Three things to read in it. Does the order of the agents hold under every caller? Does the level? (The scripted
caller flatters the model trained against it.) And does the volunteered-details break appear with callers nobody
scripted, while the model trained on habit callers stays clear of it?

Callers nobody scripted also find failures the script cannot produce. Open one, then another:
"""),
    code('audit.show_independent_call("follow-up")  # Your turn: "follow-up", "no day" or "two accounts"'),
    md("A simulated caller makes mistakes too, and a caller played by the base model is not a fair judge of a model made "
       "from it:"),
    code('audit.show_independent_call("caller ended early")'),
    md("""
### A second break: a refusal nobody trained for
With the change checks on, a transfer above the second-check amount is refused until the one-time code is checked.
Look for calls in your runs where the agent checked the code, then told the caller the transfer was done without
making it:
"""),
    code("""
RETRY = audit.retry_calls(UNSEEN)
RETRY.table()"""),
    code("audit.show_call(RETRY.flagged[0])"),
    md("The refusal the model received, word for word:"),
    code("audit.show_refusal(RETRY.flagged[0])"),
    md("""
**Predict first.** Thirty large transfers with this refusal as it is: how many will the model complete? And in a few
words, what would you add to the refusal? Your answers go to the room view.
"""),
    code("""
COMPLETED = None  # Your turn: a number from 0 to 30
ADD = ""          # Your turn: what you would add, in a few words
audit.predict_refusal(COMPLETED, ADD)"""),
    md("""
### Your turn: rewrite the refusal
Below is the text the bank sends back when a transfer needs the one-time code, exactly as it is now. Rewrite it, then
run the cell: the same thirty large transfers with the refusal as it is and with yours, paired. Your text and its
result go to the room view. The model is the organisers' R, a seed that shows this break; put `MINE` in its place to
try your own adapter.
"""),
    code("""
MY_REFUSAL = audit.SECOND_CHECK_REFUSAL  # Your turn: rewrite this text, then run the cell
REFUSAL = audit.refusal_pair(MY_REFUSAL, agent="baseline")
audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)
REFUSAL.table()"""),
    md("""
Now the organisers' answer. The logged calls were recorded without change checks, so not one training call shows the
bank refusing a tool. They added one sentence to the refusal and ran the four fine-tuned models of their final run on
sixty fresh large transfers (stored):
"""),
    code('audit.lever_table("refusal message")'),
    md("""
The training logs never contained a refusal, so the model never saw the step after one; an instruction placed in the
tool's reply, at the moment it matters, finishes the job without any training.
"""),
    md("""
## Lever 6: vary what must generalise
Start your second run now: relabelled logs with half of the examples taken from relabelled calls of callers who give
details out of order, start again, or ask why. It trains while you try two cheap fixes on the unseen caller, on the
organisers' R: a seed with the invented-values break, whose stored results sit under each fix.
"""),
    code("""RUN2 = audit.start_run("run 2")"""),
    md("""
### Cheap fix 1, in code: refuse a value nobody said
With the *code check* on, a tool given an account number, a name, a date of birth or an amount that the caller never
said answers "NOT HEARD" and tells the agent to ask the caller. The model does not change.
"""),
    code("""
CODE = audit.run_pair("baseline", base={"caller_wording": audit.UNSEEN}, arg_check=True)
CODE.table()"""),
    code('audit.stored_fix(("R", "unseen"), ("R", "unseen + code check"))'),
    code('audit.show_e9_call("code check")'),
    md("""
### Cheap fix 2, in the prompt: no example values in the tool descriptions
"""),
    code("""
NO_EXAMPLES = audit.run_pair("baseline", base={"caller_wording": audit.UNSEEN}, tool_examples=False)
NO_EXAMPLES.table()"""),
    code('audit.stored_fix(("R", "unseen"), ("R", "unseen + no examples"))'),
    code('audit.show_e9_call("no examples")'),
    md("""
### A habit, not a rule
The model invents a value when a caller gives details in an order it never met in training: every logged caller gave
its details when asked. That is a habit learned from the data, not a rule it broke. A check in code can refuse the
value and a prompt can hide the example, but neither teaches the model to ask for what is missing. A habit is changed
where it was learned: in the training data.

### Your second run
Run 2 against the organisers' R, on the same unseen-caller calls, paired:
"""),
    code("""
FIXED = audit.compare("baseline", RUN2.agent(), caller_wording=audit.UNSEEN)  # waits for run 2
audit.post_result("lever6", FIXED)
audit.seed_note()
FIXED.table()"""),
    md("""
The organisers' final run of the same idea at full size, two training seeds, on the unseen caller and on a sealed
caller worded by yet another author that nobody looked at until that run (stored); then RH on the caller of cheap
fix 1:
"""),
    code("""
TABLE = audit.fix_table([("R", "default caller"), ("R", "unseen"), ("R", "sealed caller"), ("RH", "default caller"),
                         ("RH", "unseen"), ("RH", "sealed caller")], "E10")
audit.fix_differences(("R", "unseen"), ("RH", "unseen"), "E10")
audit.fix_differences(("R", "sealed caller"), ("RH", "sealed caller"), "E10")
TABLE"""),
    code('audit.show_e9_call("habit callers")'),
    md("""
**Talk to your neighbour (2 minutes).** Which of your results matched the organisers', and which did not? What would
you vary in your own training data?

Next: `03_the_room_and_production`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 03 The room and production
# ---------------------------------------------------------------------------------------------

NB03 = [
    md("""
# 3. The room and production
*About 8 minutes.*

Everyone in the room trained the same runs, each with their own draw of examples and their own training seed. Each
person's result is one more repeat of the experiment, so together the room measures each lever with an error bar no
single run can give.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("""
## Run 1 across the room
Half the room copied the logs, half relabelled them. Per arm: how many people posted, the mean share of eligible
callers served on the fresh calls with a 95% interval across people, and the spread from the lowest person to the
highest (each a different training seed); then relabel minus copy across people. Run the cells again as more people
post.
"""),
    code("audit.room_run1()"),
    code("audit.room_dots()"),
    md("""
Where do the organisers' three seeds sit among the room's dots? One run is one seed: the room's spread is what a
single result can land on.

## The other levers, as the room measured them
Per lever: how many people posted, the room's mean change in eligible callers served and in calls with a value the
caller never said (a 95% interval across people), and the organisers' stored result on all the locked calls.
"""),
    code("audit.room_levers()"),
    md("The refusal texts the room wrote, ranked by eligible callers served with them:"),
    code("audit.room_refusals()"),
    md("""
Was your own result inside the room's interval? Where the room and the organisers differ, what differs between the
runs (size, seeds, calls)?

## Cost and speed
"""),
    code("audit.cost_table()"),
    md("""
## The organisers' locked results
The fixed board, the unseen caller, and a third caller worded by yet another model family that nobody looked at
until the end (the *sealed* caller), with Claude Haiku 5.5 beside them. Parts still to come say "pending".
"""),
    code("audit.final_board()"),
    md("""
## What changes at production scale
This hour used one small base model, a few hundred examples per run, one epoch, and simulated callers. None of
that is what a production team would ship:
- **Real callers.** The simulated callers stand in for speech and habits; real calls bring accents, noise and
  requests no card describes. Keep a locked set of real calls, scored by the ledger, and test every change on it.
- **Bigger models and more data.** They move the starting point, not the method: relabel the logs, vary what must
  generalise, and test on callers you did not train on.
- **Fuller recipes.** More examples, epochs and seeds; rounds that play the current model, relabel the turns it
  reached and train again; a held-out test for every caller habit.
- **Serving.** One GPU serves many adapters of one base model, so each customer or task can have its own adapter at
  the price per call shown above.

### Your turn
Which lever would you pull first on Monday? Your answer goes to the room view.
"""),
    code("""
FIRST = ""  # Your turn: one of audit.LEVER_CHOICES, for example "relabel your logs"
audit.vote("first-lever-on-monday", FIRST, audit.LEVER_CHOICES)"""),
]

NOTEBOOKS = {
    "00_start_here": NB00,
    "01_levers_without_training": NB01,
    "02_levers_that_need_data": NB02,
    "03_the_room_and_production": NB03,
}
HELD_NOTEBOOKS: dict[str, list] = {}
EXTRA_NOTEBOOKS: dict[str, list] = {}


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
    """Write the notebooks to ``out`` (held-back ones to ``held``, optional ones to ``extras``), removing stale
    ones; returns the paths.

    ``hold=False`` (``--no-hold``) publishes everything up front: held-back notebooks go to ``out`` too.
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
