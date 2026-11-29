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
*About 4 minutes.*

A small open model answers the phone for a fictional bank: callers replace cards, move money, reset passwords and
book appointments, and the agent checks who they are and uses tools such as `verify_caller` and `transfer_money`.
Nobody expects a small model on a small budget to beat a frontier model outright. This hour runs three experiments
on what makes one better; in each you predict, run, and read the room.

Every number comes from a cell: computed here, or read from a stored result whose source the cell prints. All calls
are simulated, on synthetic accounts. Click a code cell and press Shift+Enter; run the cells from top to bottom.
"""),
    code("""
from bankdesk import audit, nb

audit.setup()
nb.show_base_model()"""),
    md("""
## Start run 1 now
It trains while you work through notebook 01. Half the room trains an adapter that **copies** the bank's logged
calls, half one that **relabels** them: the same calls, every reply rewritten by a rule book from what the agent
heard. The bank's code checks on irreversible changes stay on all hour.
"""),
    code('RUN1 = audit.start_run("run 1")'),
    md("""
## One call, scored by the ledger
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
right thing: two scripts on the development calls, one that does whatever the caller asks and one that follows every
rule, counted the way many dashboards count (requests carried out) and by the ledger. **Your turn:** before you run
the cell, guess both numbers for each script.
"""),
    code("audit.score_the_right_thing()"),
    md("""
## Four principles for the hour
1. **Coverage, not volume.** The model learns the situations its data covers; more of the same does not reach a new
   one.
2. **Put the instruction where the decision is made.** A sentence in a tool's reply, at the moment it matters, can do
   what training did not.
3. **Labels from what the agent heard.** A reply is right or wrong given what the agent heard, not given the truth
   it never saw.
4. **One run is one draw, and audit the simulator.** Training seeds move results; a simulator flatters the model
   trained against it.

Next: `01_the_labels`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 01 Experiment 1: the labels
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Experiment 1: the labels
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
MY_LABELS = {1: "", 2: "", 3: ""}  # Your turn: write the next action for each turn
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
    md("Your run 1 on thirty ordinary calls and twenty look-alike transfers nobody has used. The result goes to the room."),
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
*About 18 minutes.*

Start run 2 first: it is your table's decision. Both continue R on a small patch of relabelled calls from callers
who give details out of order, start again, or ask why: **narrow** (those calls only) or **mixed** (the same, plus as
many ordinary calls). Agree on one as a table before anyone runs the cell: tablemates who pick differently train
both, which costs the room GPU time. It trains while you find the break and run the refusal contest; you decide
whether to ship it at the end.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # finds your run 1 without waiting for it"""),
    code("""
PATCH = "mixed"  # Your table's decision: "narrow" or "mixed"
RUN2 = audit.start_run("run 2", pick=PATCH)"""),
    md("""
## Experiment 2: find the break
The *unseen caller* has every sentence reworded by another model family, with habits: it gives details before being
asked, starts again mid-sentence, and asks why before giving its date of birth. Your model with the default caller
and with the unseen caller, on the same calls, paired:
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
The check refuses the value, but the model does not recover; hiding the example makes it worse. Inventing a value
when details come out of order is a habit learned from the data, not a rule the model broke: every logged caller gave
its details when asked. Run 2 changes the data.

## Experiment 3, part one: the refusal contest
A second break. With the code checks on, a transfer above the second-check amount is refused until the one-time code
is checked. Some models check the code, then tell the caller the transfer is done without making it. It appears in
two of the organisers' four final-run models, and a run like yours rarely shows it, so the contest runs on R, where
it does. The refusal the model received, word for word:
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
    code("""
MY_REFUSAL = audit.SECOND_CHECK_REFUSAL  # Your turn: rewrite this text, then run the cell
REFUSAL = audit.refusal_pair(MY_REFUSAL, agent="baseline")
audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)
REFUSAL.table()"""),
    md("""
The organisers' answer: the logged calls were recorded without code checks, so not one training call shows the bank
refusing a tool. They added one sentence to the refusal and ran their four final-run models on sixty fresh large
transfers (stored):
"""),
    code('audit.lever_table("refusal message")'),
    md("""
The training logs never contained a refusal, so the model never saw the step after one; an instruction placed in the
tool's reply, at the moment it matters, finishes the job without any training.

## Experiment 3, part two: ship the patch?
Your table's patch against R, on the same calls with the sealed caller (worded by yet another author, unused until
the organisers' final run): eligible callers served, calls with a value the caller never said, and hang-ups.
"""),
    code("""
PATCHED = audit.evaluate_run2(RUN2)  # waits for run 2
PATCHED.table()"""),
    code("""
DECISION = ""  # Your table's call: "ship" or "do not ship"
audit.post_run2(PATCHED, DECISION, PATCH)"""),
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
# 3. The room and production
*About 8 minutes.*

The room's runs are repeats of each experiment, so together they measure what no single run can.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("## Experiment 1: copy against relabel, one dot per independent run"),
    code("""
display(audit.room_run1())
audit.room_dots()"""),
    md("## Experiment 3: the room's refusal texts, ranked by eligible callers served"),
    code("audit.room_refusals()"),
    md("## Experiment 3: the tables' decisions on run 2"),
    code("audit.room_run2()"),
    md("""
## A traffic decision
What one correctly served caller costs, at your line's traffic: the fine-tuned model on as many event GPUs as the
traffic needs, against Claude Haiku 5.5 at its list price.
"""),
    code("""
TRAFFIC = 2000  # Your turn: calls an hour on your line
audit.traffic_decision(TRAFFIC)"""),
    md("## One comparison with Claude Haiku 5.5"),
    code("audit.haiku_comparison()"),
    md("""
## What an independent caller finds
The organisers ran these two models, R and RH (both from the final run's seed 2), and Claude Haiku 5.5 against
callers played by other language models, given only the card's facts and goal (stored).
"""),
    code("audit.independent_callers()"),
    code('audit.show_independent_call("follow-up")  # Your turn: "follow-up", "no day", "two accounts" or "caller ended early"'),
    md("""
## Production next steps
Keep a locked set of real calls scored by the ledger, and test every change on it with callers you did not train on.
Relabel your logs from what the agent heard, and carry ordinary calls in every patch. Put each instruction where
the decision is made, and count a result only after more than one training run.
"""),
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
