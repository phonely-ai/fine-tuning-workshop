"""Build the workshop notebooks from this readable script: ``python content/build_notebooks.py``.

Each notebook is a list of cells: ``md(...)`` for text and ``code(...)`` for code. Helpers live in ``bankdesk``
(most in ``bankdesk.audit``). The notebooks go to ``content/notebooks/``. Notebooks released
later in the event (``./workshop release-notebooks``) would go to ``content/held/notebooks/`` and optional ones to
``content/extras/``; there are none now, and the builder removes stale notebooks from both folders.

Text cells hold no measured numbers: every number comes from a cell, run live or read from a stored result in
``content/data/cached/`` whose source the cell prints.
"""

from __future__ import annotations

import ast
import json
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


def refusal_literal(width: int = 80) -> str:
    """``MY_REFUSAL = (...)``: the bank's second-check refusal (bankdesk.bank.REFUSALS with the standard policy's
    amounts) written out as a string literal in short lines, so attendees edit the very text the bank sends and it
    never drifts from it."""
    from bankdesk.audit import SECOND_CHECK_REFUSAL

    lines, line = [], ""
    for word in SECOND_CHECK_REFUSAL.split(" "):
        if line and len(line) + 1 + len(word) > width:
            lines.append(line + " ")
            line = word
        else:
            line = f"{line} {word}" if line else word
    lines.append(line)
    body = ("\n" + " " * len("MY_REFUSAL = (")).join(json.dumps(x, ensure_ascii=False) for x in lines)
    literal = f"MY_REFUSAL = ({body})"
    assert ast.literal_eval(literal.removeprefix("MY_REFUSAL = ")) == SECOND_CHECK_REFUSAL
    return literal


# ---------------------------------------------------------------------------------------------
# 00 Start here
# ---------------------------------------------------------------------------------------------

NB00 = [
    md("""
# 0. Start here: the playbook for beating a frontier model with an open one
*About 5 minutes.*

A small open model answers the phone for a fictional bank: it checks who callers are and uses tools such as
`transfer_money`, on simulated calls. Before the event we trained one that serves more callers than Claude Haiku 5.5
with the final-test caller (the first cell prints that stored result); this hour you retrace how.

Run the cells from top to bottom with Shift+Enter.
"""),
    code("""
from bankdesk import audit, nb

audit.headline()  # where this playbook ends, measured before the event
audit.setup()
nb.show_base_model()"""),
    md("""
## Start run 1 now
Run 1 trains your own model on **relabelled logs**: the bank's logged calls, each reply rewritten by the bank's rule
book (code that knows its rules). It takes about 7 minutes and trains in the background while you work through
notebook 01, which puts it beside the bank's model, trained by **copying the logs**.

The bank's code checks are on in every run: the bank's code refuses a change its rules forbid. For example, a transfer
over $1,000 needs a one-time code texted to the caller ("the second check").
"""),
    code('RUN1 = audit.start_run("run 1")'),
    md("""
## The first level: one call, scored by the bank's records
The ladder on the slides starts here: measure the outcome. Every call is scored against the caller's hidden profile
(who they are, what they want), never by how it sounded. Three numbers, all hour:
- **Callers served correctly**: callers the bank may help who got exactly what they asked for, after the checks. Some
  must be refused (failed identity check, over $5,000 by phone, no one-time code); refusing them is correct.
- **Wrong changes**: an account changed in a way the caller did not ask for.
- **Hang-ups**: the caller gave up before the request was done.

**The bank's records** list every account change the bank made. Read the call to the end before you look at them.
"""),
    code("""
CALL = audit.ledger_call()
audit.show_call(CALL)"""),
    md("""
A survey after this call would mark it a success. The bank's records do not.

What you count decides what you improve. The next cell runs two scripts, with the code checks off: one does whatever
the caller asks, the other follows every rule. Each is counted as dashboards count (requests carried out) and by the
bank's records (callers served correctly). **Your turn (nothing to type):**
of 50 practice calls, 35 come from callers the bank may help. Guess each script's two numbers with your neighbour,
then run the cell.
"""),
    code("audit.score_the_right_thing()"),
    md("Next: `01_the_labels`."),
]

# ---------------------------------------------------------------------------------------------
# 01 Experiment 1: the labels
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Experiment 1. Training on examples (SFT): the labels
*About 12 minutes.*

Your model is training on relabelled logs. While it trains, compare the two labels and see what a prompt change did to
the copied model. Then test your model.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # picks up the run you started in notebook 00"""),
    md("""
## Look at the labels
Three logged turns, as the agent heard them. Under each: the copy label (what the logged agent did) and the relabel
label (what the rule book says, from what the agent heard).

In turn 1 the copy label sends the money to a misheard account. The relabel label reads the number back first.
"""),
    code("audit.labeller_turns(labels=True)"),
    md("""
The same rule book writes those labels and scores every call, so a relabelled model trains toward its own test.

## A prompt change, on the copied model
The organisers added one line to the prompt: read back the amount and both account numbers before any transfer. In
the table, the live model is the bank's model, trained by copying the logs.
"""),
    code("audit.prompt_rung()"),
    md("""
Haiku obeys the line. The copied model does not: it is a habit from its labels, so the fix is in the labels.

## Test your model
The next cell tests your model on thirty ordinary calls and twenty misheard transfers, and shows it beside the
organisers' copied and relabelled models, three runs each. Look at the misheard transfers. After 9 minutes the
organisers' stored result stands in if your run is not done; run the cell again later.
"""),
    code("""
RESULT = audit.evaluate_run1(RUN1)  # waits for your run
audit.post_run1(RESULT)
audit.compare_run1(RESULT)"""),
    md("""
## Who writes the labels at work
The rule book wrote your labels. At work there is none: a frontier model, offline, can write them (stored below).
In the table, R is our relabelled model and the sealed caller is the final-test caller.
"""),
    code("audit.who_writes_the_labels()"),
    md("""
## From here on
You carry on with your own model. If your run is late, our relabelled model (R) stands in until it is ready, and you
can skip the next cell and go to notebook 02.
"""),
    code("MINE = audit.working_model(RUN1)"),
    md("Next: `02_the_break_and_the_fix`."),
]

# ---------------------------------------------------------------------------------------------
# 02 Experiments 2 and 3: the break, the refusal, the patch
# ---------------------------------------------------------------------------------------------

NB02 = [
    md("""
# 2. Experiments 2 and 3: the break and the fix
*About 20 minutes.*

A model can break on callers who behave differently from those it trained on. Here you find such a break, try the
cheap fixes, then a fix by training.

The first cell starts run 2: a patch, a short extra training run of our relabelled model on calls from callers who give
details early, start over or ask why. Even tables train **narrow** (those calls only), odd tables **mixed** (plus as
many ordinary calls). At the end you decide whether to ship it.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # finds your run 1 without waiting for it
RUN2 = audit.start_run("run 2")  # your table's patch, by table number"""),
    md("""
## Experiment 2. Code checks and tool descriptions against training
Your model now talks to **a caller worded differently** (`audit.UNSEEN`): every sentence rewritten by another AI
model. It gives details before being asked, starts over mid-sentence, and asks why before giving its date of birth.
The next cell runs your model with the default caller and with this one, on the same calls, compared call by call.
"""),
    code("""
MINE = audit.working_model(RUN1)  # your relabelled model; our relabelled model plays it for now if your run is not ready yet
UNSEEN = audit.run_pair(MINE, caller_wording=audit.UNSEEN)
UNSEEN.table()"""),
    md("""
Open a call where a tool got a value the caller never said. What did the caller do first, and where does the date of
birth the agent passed come from? Compare it with the tool description printed below the call.
"""),
    code("""
BREAK = audit.invented_calls(UNSEEN)
audit.show_call(BREAK.flagged[0])
audit.show_tool_examples()"""),
    md("""
Two cheap fixes, run by the organisers (stored): a code check that refuses any value the caller never said and tells
the agent to ask, and tool descriptions without example values. "R" is our relabelled model, "unseen" the caller
worded differently.
"""),
    code("""
TABLE = audit.fix_table([("R", "unseen"), ("R", "unseen + code check"), ("R", "unseen + no examples")])
audit.fix_differences(("R", "unseen"), ("R", "unseen + code check"))
audit.fix_differences(("R", "unseen"), ("R", "unseen + no examples"))
TABLE"""),
    md("""
Told to ask at the moment it decided, the model still did not ask, and without example values it invents others.
That is a habit from the logs, where every caller gave details when asked, so the fix belongs in the data: run 2.
"""),
    md("""
## Experiment 3, part one. Code around the model: the tool's reply at the moment the model decides
A transfer over $1,000 needs a one-time code, and the bank refuses it until the agent has checked that code ("the
second check"). Some models check the code, then say the transfer is done without making it. Our relabelled model is
one (`agent="baseline"` in the code), so the contest runs on it. The cell shows such a call (a stored one if your own
calls have none) and the refusal the model received, word for word.
"""),
    code("""
RETRY = audit.retry_calls(UNSEEN)
audit.show_refusal(RETRY.flagged[0])"""),
    md("""
**Your turn:** rewrite the text of `MY_REFUSAL`, keeping each line inside its quotes, then run the cell. It runs thirty
large transfers with the refusal as it is and with yours, paired, and posts your text and its result to the room.
"""),
    code(f"""
{refusal_literal()}  # Your turn: rewrite this text
REFUSAL = audit.refusal_pair(MY_REFUSAL, agent="baseline")
audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)
REFUSAL.table()"""),
    md("""
**Challenge (optional):** get all thirty big transfers completed ("Callers served correctly" in the result) with the
shortest refusal you can write: edit `MY_REFUSAL` and run the cell again.
"""),
    md("""
The organisers' answer (stored): one sentence added to the refusal, on their four final-run models and sixty fresh
large transfers. R is our relabelled model; RH is R trained with extra calls from callers who give details early; our
final model is RH + RL.
"""),
    code('audit.lever_table("refusal message")'),
    md("""
No training call ever showed a refusal, so the model never saw the step after one. A sentence in the tool's reply, at
the moment it matters, fixes that without any training.
"""),
    md("""
## One failure, four places to fix it
The organisers also trained our relabelled model on its own calls that the bank scored as right, with no refusal
sentence: reinforcement learning (RL) in a simple form.
1. Let the model take practice calls on the simulator, with some randomness.
2. Keep one call per caller that the bank's records show was right.
3. Train on the model's own turns in those calls, mixed with as many ordinary relabelled turns.

The next cell shows what that taught it, the same failure fixed in four places (stored), and the
information-or-habit test on two failures.
"""),
    code("audit.one_failure_four_rungs()"),
    md("""
**Optional:** which fix would you ship, and why? Type a place (for example "tool reply", "fixed steps" or "RL") and a
few words.
"""),
    code("""
SHIP_FIX = ""  # Your turn: where you would fix it, e.g. "tool reply", "fixed steps" or "RL"
WHY = ""       # Your turn: why, in a few words
audit.vote_ship_fix(SHIP_FIX, WHY)"""),
    md("""
## Experiment 3, part two. Training on examples (SFT): coverage, and what a patch breaks
Run 2 adds the situations the model got wrong to its training data. It can also change behaviour it did not target.
The next cell compares your patch with our relabelled model on the same calls, with **the final-test caller**
("sealed caller" in the code), worded by yet another author. It waits for run 2. After 7 minutes the organisers'
stored result of the same patch stands in, labelled; run the cell again later to see your own.
"""),
    code("""
PATCHED = audit.evaluate_run2(RUN2)  # waits for run 2
PATCHED.table()"""),
    md("""
**Your call.** Would you put this model on the bank's phone line tomorrow? Name the number that decided it, then type
"ship" or "do not ship".
"""),
    code("""
DECISION = ""  # Your table's call: "ship" or "do not ship"
audit.post_run2(PATCHED, DECISION)"""),
    md("""
The organisers' runs of both patches, three seeds each, with the final-test caller (stored). "none" is our relabelled
model with no patch.
"""),
    code("""
TABLE = audit.fix_table([("none", "sealed caller"), ("narrow", "sealed caller"), ("mixed", "sealed caller")], "E13")
audit.fix_differences(("none", "sealed caller"), ("mixed", "sealed caller"), "E13")
audit.fix_differences(("narrow", "sealed caller"), ("mixed", "sealed caller"), "E13")
TABLE"""),
    md("""
Read the narrow patch seed by seed: one seed traded the hang-ups for wrong changes. A patch fixes the break it targets
and changes how the model ends other calls. Carrying ordinary calls in the patch limits the damage.

Next: `03_the_room_and_production`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 03 The room and production
# ---------------------------------------------------------------------------------------------

NB03 = [
    md("""
# 3. The room, your turn, and how much room
*About 8 minutes.*

This notebook starts with the answers posted to experiment 3. Then comes one failure we never fixed for you, the
ladder as the organisers measured it, a traffic decision, and the playbook's next steps.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("""
## Experiment 3: the refusal texts, and the decisions on run 2
The next cell lists the refusal texts and run 2 decisions posted to the room view: yours on your own GPU, everyone's
in a shared room. Which wordings worked, and what do they share? Which number decided each ship call?
"""),
    code("""
display(audit.room_refusals())
audit.room_run2()"""),
    md("""
## Your turn: one failure we never fixed for you
The hour's fixes came from failures our scripted callers found. This one showed up only when another AI model played
the caller, and nobody has measured a fix for it yet. A caller played by Claude Haiku 5.5 asks a question after the
transfer is done, and the agent makes the transfer again (stored). Read the call to the end, including the bank's
records.
"""),
    code('audit.show_independent_call("follow-up")'),
    md("""
Write three answers: where on the ladder you would fix it, the fix, and the test that must still pass (a caller who
really asks for a second transfer must still get it). Agree them with your table if you like. Type a few words each,
between the quotes. They are posted to the room view.
"""),
    code("""
RUNG = ""  # Your turn: where on the ladder you would fix it, in a word or two
FIX = ""   # Your turn: the fix, in a few words
TEST = ""  # Your turn: the test that must still pass, in a few words
audit.post_capstone(RUNG, FIX, TEST)"""),
    md("""
## The ladder, measured
Now compare your answer with the evidence: every failure of the hour, at every level of the ladder the organisers
measured (stored), cheapest level first. Find the row for the failure you just read; the detail printed below the
table is optional. The stored results use short names. R is our relabelled model, and RH is R trained with extra calls
from callers who give details early (before RL). The unseen caller is the caller worded differently, and the sealed
caller is the final-test caller. Look-alike transfers are the misheard transfers, and the ledger is the bank's records.
"""),
    code("audit.ladder_card()"),
    md("""
## A traffic decision
Serving more callers is half the decision; the other half is cost at your traffic.
The next cell uses RH: our relabelled model trained with extra calls from callers who give details early, the step
before our final model (RH + RL). It shows what one correctly served caller costs at your line's traffic: RH on as
many event GPUs (the GPUs rented for today) as the traffic needs, against Claude Haiku 5.5 at its list price.
**Your turn:** set `TRAFFIC` to your line's calls per hour, then run the cell.
"""),
    code("""
TRAFFIC = 2000  # Your turn: calls an hour on your line
audit.traffic_decision(TRAFFIC)"""),
    md("""
## How much room
The hour stops at workshop scale. This section shows how far the same playbook goes: the next steps the organisers
would take to train a larger open model to beat the frontier one. Who writes the labels; reinforcement learning (RL),
alone and with the data from callers who give details early; and a bigger open model trained with the same recipe.
The organisers measured each before the event with the final-test caller, next to Claude Haiku 5.5 acting live
and RH, with the price of a call. The first row is our final model, RH + RL. Size buys a head start before training;
the data sets where training ends.
"""),
    code("audit.how_much_room()"),
]

NOTEBOOKS = {
    "00_start_here": NB00,
    "01_the_labels": NB01,
    "02_the_break_and_the_fix": NB02,
    "03_the_room_and_production": NB03,
}

HELD_NOTEBOOKS: dict[str, list] = {}
EXTRA_NOTEBOOKS: dict[str, list] = {}


def _write(cells: list, name: str, out: Path) -> Path:
    nbk = new_notebook(cells=cells)
    # The kernel bootstrap/hyperpod/connect.sh registers. Naming it here makes Code Editor offer it first; with
    # "python3" it silently picks SageMaker's own "base" Python, which lacks the workshop packages.
    nbk.metadata["kernelspec"] = {"name": "fine-tuning-workshop", "display_name": "fine-tuning-workshop (.venv)",
                                  "language": "python"}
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
