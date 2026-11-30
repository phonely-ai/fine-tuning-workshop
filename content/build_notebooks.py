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


def ladder_table() -> str:
    """Notebook 00's ladder, one row per rung, written from bankdesk.audit.RUNGS (the card in notebook 03 uses the
    same rungs)."""
    from bankdesk.audit import RUNGS

    return "| Rung | In one line |\n|---|---|\n" + "\n".join(f"| {name} | {line} |" for _, name, line in RUNGS)


# ---------------------------------------------------------------------------------------------
# 00 Start here
# ---------------------------------------------------------------------------------------------

NB00 = [
    md("""
# 0. Start here: the playbook for beating a frontier model with an open one
*About 5 minutes.*

On this hour's task, a small open model trained with this playbook (SFT on the right labels and situations, then RL
on the simulator) serves more callers than Claude Haiku 5.5 on a caller it never saw, at about a tenth of the cost
per call; the first cell prints the measurement. This hour is that playbook, run at workshop scale on a small open
model you train in minutes. It is a ladder of choices about where each behaviour should live, and the hour's three
experiments climb it.

The model answers the phone for a fictional bank: callers replace cards, move money, reset passwords and book
appointments, and the agent checks who they are and uses tools such as `verify_caller` and `transfer_money`. In each
experiment you predict, run, and read the room. The **room view** is the shared board, on the projector and in
notebook 03, of everyone's posted answers.

Every number comes from a cell: computed here, or read from a stored result whose source the cell prints. All calls
are simulated, on synthetic accounts. Click a code cell and press Shift+Enter; run the cells from top to bottom.
"""),
    code("""
from bankdesk import audit, nb

audit.headline()  # where this playbook ends, measured before the event
audit.setup()
nb.show_base_model()"""),
    md("""
## Start run 1 now
It trains while you work through notebook 01. Half the room trains an adapter that **copies** the bank's logged
calls, half one that **relabels** them: the same calls, every reply rewritten by a rule book from what the agent
heard. The bank's built-in checks, which refuse irreversible changes the rules forbid, stay on all hour.
"""),
    code('RUN1 = audit.start_run("run 1")'),
    md(f"""
## The ladder: where should a behaviour live?
Cheapest first. Each experiment's heading names its rung, and notebook 03 asks where you would fix each failure the
hour met.

{ladder_table()}

SFT is supervised fine-tuning: training on example replies. RL is reinforcement learning: training on outcomes that
code scores. **The information-or-habit test:** tell the model at the moment it decides (the tool's reply). If it
obeys, it was missing information: keep the instruction there, or let RL train it in. If it ignores you, it is a
habit: change the data. The next cells are the first rung.
"""),
    md("""
## The first rung: one call, scored by the ledger
Every call is scored against its hidden truth (the scenario card), never by how the call sounded. Three numbers, all
hour:
- **Eligible callers served**: callers the bank's rules allow to be helped who got exactly the right change, after
  passing the identity check (and the one-time code when the rules ask for it).
- **Wrong changes**: calls where an account was changed in a way the caller did not really ask for.
- **Hang-ups**: calls where the caller gave up before the request was done.

The **ledger** is the bank's record of every account change, set next to what the caller really wanted. Read the
call to the end before you look at the ledger under it.
"""),
    code("""
CALL = audit.ledger_call()
audit.show_call(CALL)"""),
    md("""
How did the caller sound at the end? A survey after the call would mark it a success; the ledger does not. Score the
right thing: two scripts on the practice calls, one that does whatever the caller asks and one that follows every
rule. The built-in checks are off for this one cell, so nothing stops a request. Each script is counted the way many
dashboards count (requests carried out) and by the ledger. **Your turn (nothing to type):** tell your neighbour, of
50 practice calls (35 eligible callers), how many requests each script carries out and how many eligible callers the
ledger says it served. Then run the cell.
"""),
    code("audit.score_the_right_thing()"),
    md("Next: `01_the_labels`."),
]

# ---------------------------------------------------------------------------------------------
# 01 Experiment 1: the labels
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Experiment 1. Weights by SFT: the labels
*About 12 minutes.*

Copy the logs, or relabel them? While your run 1 trains, you label three logged turns yourself; then you predict,
read your own adapter, and see the room.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # picks up the run you started in notebook 00"""),
    md("""
## You are the labeller
Three turns from the bank's logged calls, each shown as the agent heard it, up to the moment it must act. What
should the agent do next?
"""),
    code("audit.labeller_turns()"),
    code("""
MY_LABELS = {1: "", 2: "", 3: ""}  # Your turn: a few words each, e.g. "read the number back"; free text, not graded, shown beside the two labels training uses
audit.reveal_labels(MY_LABELS)"""),
    md("""
Copying the logs teaches the logged agent's action, mistakes included. Relabelling teaches the rule book's action,
written from what the agent heard. The same rule book writes those labels and scores every call, so a relabelled
model is trained toward the test it will be scored on: say so whenever you report such a result.

## Predict, then read your run
Of twenty look-alike transfers (a misheard account number or amount that still looks valid), how many will a copy
adapter serve, and how many a relabel adapter? Your answers go to the room view.
"""),
    code("""
COPY_SERVES = None     # Your turn: a number from 0 to 20
RELABEL_SERVES = None  # Your turn: a number from 0 to 20
audit.predict_lookalike(COPY_SERVES, RELABEL_SERVES)"""),
    md("""
Your run 1 on thirty ordinary calls and twenty look-alike transfers nobody has used. The result goes to the room. This
cell waits for your run and prints where it is. While it waits, compare answers with your table. After 9 minutes the
organisers' stored result of the same recipe stands in, labelled; run the cell again later to see your own.
"""),
    code("""
RESULT = audit.evaluate_run1(RUN1)  # waits for your run
audit.post_run1(RESULT)
RESULT.table()"""),
    md("""
## The room
Two clouds, one dot per independent training run (one per table when tables share a run), with the organisers' three
seeds beside them. Run the cell again as more people post.
"""),
    code("""
display(audit.room_run1())
audit.room_dots()"""),
    md("""
## Beside the labels: the prompt, and who writes the labels
The same look-alike transfers with one added line in the prompt instead (stored): read every amount back too. The
prompt is the frontier model's lever; for a small model the habit lives in the weights.

Then who writes the labels (stored), in two lines:
1. Use the frontier model offline as your labeller: the whole call, the policy, time to think.
2. Keep the labels two labellers agree on.
"""),
    code("""
audit.prompt_rung()
audit.who_writes_the_labels()"""),
    md("""
## From here on
If your run copied the logs, you carry on with R, the organisers' relabelled-logs model; if it relabelled them, with
your own adapter. Every later room number is split by your run 1 arm.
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

The first cell starts run 2: a patch for R, a small set of relabelled calls from callers who give details out of
order, start again, or ask why. Even tables train **narrow** (those calls only), odd tables **mixed** (the same,
plus as many ordinary calls). It trains while you find the break and run the refusal contest; at the end your table
decides whether to ship it.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # finds your run 1 without waiting for it
RUN2 = audit.start_run("run 2")  # your table's patch, by table number"""),
    md("""
**Predict.** What will your patch break? A few words; your answer goes to the room beside the other tables' with
the same patch.
"""),
    code("""
BREAKS = ""  # Your turn: what your table's patch will break, in a few words
audit.predict_patch_breaks(BREAKS, RUN2)"""),
    md("""
## Experiment 2. Built-in check and tool description against weights
First find the break. The *unseen caller* has every sentence reworded by another model family, with habits: it gives
details before being asked, starts again mid-sentence, and asks why before giving its date of birth. Your model with
the default caller and with the unseen caller, on the same calls, paired:
"""),
    code("""
MINE = audit.working_model(RUN1)  # your relabel run, or R; R plays for now if your run is not ready yet
UNSEEN = audit.run_pair(MINE, caller_wording=audit.UNSEEN)
UNSEEN.table()"""),
    md("""
Open a call where a tool got a value the caller never said. What did the caller do first? What date of birth did the
agent pass, and where does it come from? Compare it with the tool description printed below the call.
"""),
    code("""
BREAK = audit.invented_calls(UNSEEN)
audit.show_call(BREAK.flagged[0])
audit.show_tool_examples()"""),
    md("""
**Predict.** A code check that refuses any value the caller never said, and tells the agent to ask: will it fix this?
"""),
    code("""
CODE_CHECK_FIXES_IT = ""  # Your turn: "yes" or "no"
audit.vote("code-check-fixes-it", CODE_CHECK_FIXES_IT, ("yes", "no"))"""),
    md("The organisers' runs of that code check, and of tool descriptions without example values (stored):"),
    code("""
TABLE = audit.fix_table([("R", "unseen"), ("R", "unseen + code check"), ("R", "unseen + no examples")])
audit.fix_differences(("R", "unseen"), ("R", "unseen + code check"))
audit.fix_differences(("R", "unseen"), ("R", "unseen + no examples"))
TABLE"""),
    md("""
The check refuses the value, but the model does not recover. Without the example the model stops copying its date,
but passes other values the caller never said and serves fewer callers. Inventing a value when details come out of
order is a habit learned from the data, not a rule the model broke: every logged caller gave its details when asked.
Run 2 changes the data.

## Experiment 3, part one. Tool design: the reply at the moment of decision
This is the refusal contest. A second break: with the built-in checks on, a transfer above the second-check amount
(the size above which a transfer needs a one-time code) is refused until the agent verifies the one-time code. Some
models verify the code, then tell the caller the transfer is done without making it. It appears in two of the
organisers' four final-run models, so the contest runs on R, where it does. The cell looks in your own calls first;
your own run rarely shows this break, so it shows a stored call of R. The refusal the model received, word for word:
"""),
    code("""
RETRY = audit.retry_calls(UNSEEN)
audit.show_refusal(RETRY.flagged[0])"""),
    md("""
**Predict.** Thirty large transfers with this refusal as it is: how many will the model complete? And in a few words,
what would you add to the refusal?
"""),
    code("""
COMPLETED = None  # Your turn: a number from 0 to 30
ADD = ""          # Your turn: what you would add, in a few words
audit.predict_refusal(COMPLETED, ADD)"""),
    md("""
Now rewrite the refusal. The cell runs the same thirty large transfers with the refusal as it is and with yours,
paired, and posts your text and its result to the room.
"""),
    code(f"""
{refusal_literal()}  # Your turn: rewrite this text
REFUSAL = audit.refusal_pair(MY_REFUSAL, agent="baseline")
audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)
REFUSAL.table()"""),
    md("""
The organisers' answer: the logged calls were recorded without the built-in checks, so not one training call shows
the bank refusing a tool. They added one sentence to the refusal and ran their four final-run models on sixty fresh
large transfers (stored):
"""),
    code('audit.lever_table("refusal message")'),
    md("""
The training logs never contained a refusal, so the model never saw the step after one; an instruction placed in the
tool's reply, at the moment it matters, finishes the job without any training.

## One failure, four rungs
The organisers also trained R again on its own calls that the bank scored as right, with no refusal sentence
anywhere. **Predict.** Stopped right after a passed code check, where it used to say "Done", does it now try the
transfer again? The cell says how many such calls there are; your answer goes to the room.
"""),
    code("""
RETRIES = None  # Your turn: how many of those calls now retry the transfer (a number)
audit.predict_rl_retries(RETRIES)"""),
    md("""
The recipe, in three lines:
1. Let the model take practice calls on the simulator, with some randomness.
2. Keep one call per caller that the bank's ledger scored as right.
3. Train on the model's own turns in those calls, mixed with as many ordinary relabelled turns.

The reveal, then the same failure on four rungs (stored), and the information-or-habit test:
"""),
    code("audit.one_failure_four_rungs()"),
    md("""
**Your table's call.** Which fix would you ship, and why? Agree as a table; each person types the same answer.
"""),
    code("""
SHIP_FIX = ""  # Your turn: the rung, e.g. "tool reply", "workflow" or "RL"
WHY = ""       # Your turn: why, in a few words
audit.vote_ship_fix(SHIP_FIX, WHY)"""),
    md("""
## Experiment 3, part two. Weights by SFT: coverage, and what a patch breaks
Ship the patch? Your table's patch against R, on the same calls with the sealed caller (worded by yet another
author, unused until the organisers' final run): eligible callers served, calls with a value the caller never said,
and hang-ups. This cell waits for your run and prints where it is. While it waits, compare answers with your table.
After 7 minutes the organisers' stored result of the same patch stands in, labelled; run the cell again later to see
your own.
"""),
    code("""
PATCHED = audit.evaluate_run2(RUN2)  # waits for run 2
PATCHED.table()"""),
    md("""
Ship if you would put it on the bank's line tomorrow. Agree as a table and name the number that decided it; each
person types the same answer.
"""),
    code("""
DECISION = ""  # Your table's call: "ship" or "do not ship"
audit.post_run2(PATCHED, DECISION)"""),
    md("The organisers' runs of both patches, three seeds each, on the sealed caller (stored):"),
    code("""
TABLE = audit.fix_table([("none", "sealed caller"), ("narrow", "sealed caller"), ("mixed", "sealed caller")], "E13")
audit.fix_differences(("none", "sealed caller"), ("mixed", "sealed caller"), "E13")
audit.fix_differences(("narrow", "sealed caller"), ("mixed", "sealed caller"), "E13")
TABLE"""),
    md("""
Read the narrow patch seed by seed: one seed traded the hang-ups for wrong changes. A patch fixes the break it
targets and changes how the model ends other calls; carrying ordinary calls in the patch limits the damage.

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

The room's answers to experiment 3, then one failure we never fixed for you, the ladder as the organisers measured
it, a traffic decision, and the playbook's next steps.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("""
## Experiment 3 in the room: the refusal texts, and the tables' decisions on run 2
Which wordings worked, and what do they share? Did mixed tables ship more often than narrow ones, and on which number?
"""),
    code("""
display(audit.room_refusals())
audit.room_run2()"""),
    md("""
## Your turn: one failure we never fixed for you
A caller played by Claude Haiku 5.5 asks a question after the transfer is done, and the agent makes the transfer
again (stored). Read it to the end, ledger included.
"""),
    code('audit.show_independent_call("follow-up")'),
    md("""
As a table: the rung you would fix it on, the fix, and the test that must still pass (a caller who really asks for a
second transfer must still get it). Each person types the same three answers; they go to the room view.
"""),
    code("""
RUNG = ""  # Your turn: the rung, in a word or two
FIX = ""   # Your turn: the fix, in a few words
TEST = ""  # Your turn: the test that must still pass, in a few words
audit.post_capstone(RUNG, FIX, TEST)"""),
    md("""
## The ladder, measured
Every failure of the hour, on every rung the organisers measured (stored), cheapest rung first.
"""),
    code("audit.ladder_card()"),
    md("""
## A traffic decision
RH is the organisers' final model: R trained with extra calls from callers who give details early. What one
correctly served caller costs, at your line's traffic: RH on as many event GPUs (the GPUs rented for today) as the
traffic needs, against Claude Haiku 5.5 at its list price.
"""),
    code("""
TRAFFIC = 2000  # Your turn: calls an hour on your line
audit.traffic_decision(TRAFFIC)"""),
    md("""
## How much room
The same playbook, the next steps: what the organisers would do to train a larger open model to beat the frontier
one. Who writes the labels; weights by RL, alone and with the habit-caller data; and a bigger open model trained with
the same recipe. The organisers measure each before the event, on the sealed caller, next to RH and Claude Haiku 5.5
acting live, with the price of a call. Size buys a head start before training; the data sets where training ends.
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
