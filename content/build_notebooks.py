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
    """Notebook 00's ladder, one row per place to fix a behaviour, written from bankdesk.audit.RUNGS (the card in
    notebook 03 uses the same rows)."""
    from bankdesk.audit import RUNGS

    return "| Where to fix it | In one line |\n|---|---|\n" + "\n".join(f"| {name} | {line} |" for _, name, line in RUNGS)


# ---------------------------------------------------------------------------------------------
# 00 Start here
# ---------------------------------------------------------------------------------------------

NB00 = [
    md("""
# 0. Start here: the playbook for beating a frontier model with an open one
*About 5 minutes.*

## Before you run a cell
In SageMaker Code Editor, set up once. (If you opened this notebook from the event's JupyterHub link, it is set up
already: go on to "The task".)

1. Open a terminal (Terminal > New Terminal) and run, with your table number, a dash and your first name in
   lowercase:

   ```bash
   cd ~/fine-tuning-workshop && git pull
   bootstrap/hyperpod/start.sh 07-maria
   ```

   It starts the workshop on your GPU, prints its progress and ends with "Done". It also installs two coding
   agents, Claude Code and Codex, if you want help: open a new terminal, run `claude` or `codex` in
   `~/fine-tuning-workshop` and sign in with your own account. Both read `AGENTS.md`, which tells them how this
   setup works.
2. Pick this notebook's kernel, at the top right: Select Kernel > Jupyter Kernel... > `fine-tuning-workshop (.venv)`.
   If it is not listed, click the refresh arrow.

If the first cell says `No module named 'bankdesk'`, the notebook is on another kernel: pick the one above and rerun
the cell. If a cell says it cannot reach the workshop service or a GPU, run `bootstrap/hyperpod/connect.sh 07-maria`
in the terminal and rerun the cell.

## The task
A small open model answers the phone for a fictional bank. Callers replace cards, move money, reset
passwords and book appointments. The agent, the model on the phone, checks who they are and uses tools such as
`verify_caller` and `transfer_money`. All calls are simulated: a scripted caller talks to the agent, and a simulated
bank runs the tools on made-up accounts.

Before the event we, the organisers, trained a small open model, first on examples (SFT) and then by reinforcement
learning (RL), and it serves more callers than Claude Haiku 5.5 with the final-test caller; the first cell prints
that stored result and its source.

Click a code cell and press Shift+Enter, and run the cells from top to bottom. Then start run 1 below.
"""),
    code("""
from bankdesk import audit, nb

audit.headline()  # where this playbook ends, measured before the event
audit.setup()
nb.show_base_model()"""),
    md("""
## Start run 1 now
Training takes several minutes, so start it now. It trains in the background while you work through notebook 01.

Run 1 asks whether to train on the bank's logged calls as they are, or to relabel them first. The logged calls are
past calls taken by the bank's old agent, mistakes included. Half the room trains an adapter that **copies** them. An adapter is a small set of LoRA
weights trained on top of the base model. The other half trains one that **relabels** them: the same calls, each reply
rewritten by the bank's rule book from what the agent heard. The rule book is code that knows the bank's rules.

The bank's code checks are on in every run of your model (one demonstration cell below turns them off). A code
check is the bank's code refusing a change its rules forbid. For
example, a transfer over $1,000 needs a one-time code texted to the caller, and the bank refuses the transfer until
the agent has checked that code. The bank's messages call this code "the second check".
"""),
    code('RUN1 = audit.start_run("run 1")'),
    md(f"""
## The ladder: where should a behaviour live?
When the model gets something wrong, you can fix it in several places, and they differ a lot in cost. The ladder lists
them, cheapest first. Each experiment's heading names the level it tests, and notebook 03 asks where you would fix
each failure the hour met.

{ladder_table()}

SFT is supervised fine-tuning: training on example replies. RL is reinforcement learning: training on outcomes that
code scores.

To choose between telling the model and training it, use **the test**. Tell the model at the moment it decides, for
example in the tool's reply. If it obeys, it was missing information: keep the instruction there (RL can also train it
in). If it ignores you, it is a habit from its training data: change the data.

The next cells are the ladder's first level: measure the outcome.
"""),
    md("""
## The first level: one call, scored by the bank's records
A call that sounds fine can still be wrong. So every call is scored against its hidden truth, never by how it sounded.
The hidden truth is the caller's profile: who the caller really is and what they really want. Three numbers, all hour:
- **Callers served correctly**: callers the bank's rules allow it to help, who got exactly what they asked for, after
  the identity check (and the one-time code when the rules ask for it). Some callers must be refused: they fail the
  identity check, want more than $5,000 by phone, or cannot get the one-time code. Refusing them is correct.
- **Wrong changes**: calls where an account was changed in a way the caller did not ask for.
- **Hang-ups**: calls where the caller gave up before the request was done.

**The bank's records** list every account change the bank made. After the call, code compares them with what the
caller really wanted. Read the call to the end before you look at the bank's records under it.
"""),
    code("""
CALL = audit.ledger_call()
audit.show_call(CALL)"""),
    md("""
How did the caller sound at the end? A survey after the call would mark it a success. The bank's records do not.

What you count decides what you improve. The next cell runs two scripts on the practice calls. One does whatever the
caller asks; the other follows every rule. The code checks are off for this one cell, so nothing stops a request. Each
script is counted two ways: as many dashboards count (requests carried out), and by the bank's records (callers served
correctly). **Your turn (nothing to type):** of 50 practice calls, 35 come from callers the bank may help. Tell your
neighbour how many requests each script will carry out, and how many callers each will serve correctly. Then run the
cell.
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

A model trained on examples learns whatever the examples show, mistakes included. So the first choice is the labels:
copy the bank's logs as they are, or relabel them? While your run 1 trains, you label three logged turns yourself.
Then you predict, and read your own adapter beside the organisers' runs.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # picks up the run you started in notebook 00"""),
    md("""
## You are the labeller
Before you compare two ways of labelling, try it yourself. Here are three turns from the bank's logged calls, each
shown as the agent heard it, up to the moment it must act. What should the agent do next? Write a few words for each
turn between the quotes in `MY_LABELS`, in the cell after the turns, then run that cell.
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
Turn 1 showed the logged agent sending money to a misheard account. Your run is tested on twenty such calls. In a
misheard transfer, the phone line mishears the account number or the amount, and the misheard value is still valid:
another real account, or a plausible amount. Of twenty misheard transfers, how many will a copy adapter serve
correctly, and how many a relabel adapter? Type a number from 0 to 20 for each in the next cell. Your answers are
posted to the room view.
"""),
    code("""
COPY_SERVES = None     # Your turn: a number from 0 to 20
RELABEL_SERVES = None  # Your turn: a number from 0 to 20
audit.predict_lookalike(COPY_SERVES, RELABEL_SERVES)"""),
    md("""
The next cell tests your run 1 on calls held out from training: thirty ordinary calls and twenty misheard transfers.
The result is posted to the room view. This cell waits for your run and prints where it is.
While it waits, compare answers with your table. After 9 minutes the organisers' stored result of the same recipe
stands in, labelled; run the cell again later to see your own.
"""),
    code("""
RESULT = audit.evaluate_run1(RUN1)  # waits for your run
audit.post_run1(RESULT)
RESULT.table()"""),
    md("""
## The room
One training run is one seed, and one seed can mislead, so compare your run with others of the same two recipes.
The plot shows one dot per training run, with the organisers' three seeds as hollow dots. On your own GPU it shows
your run beside the organisers' seeds. In a shared room it shows everyone's runs (one per table when tables share a
run), and running the cell again adds new posts.
"""),
    code("""
display(audit.room_run1())
audit.room_dots()"""),
    md("""
## Beside the labels: the prompt, and who writes the labels
Training is not the only lever, and the prompt is cheaper. The first table shows the same misheard transfers with one
line added to the prompt instead of training (stored): read every amount back too. The prompt is the frontier model's
lever; for a small model, the habit lives in the weights.

Then who writes the labels (stored), in two lines:
1. Use the frontier model offline as your labeller. It sees the whole call and the bank's rules, and has time to think.
2. Keep only the labels two labellers agree on.

The stored tables use short names. R is our relabelled model, trained on relabelled logs. The sealed caller is the
final-test caller: worded by yet another author and used only for the final test.
"""),
    code("""
audit.prompt_rung()
audit.who_writes_the_labels()"""),
    md("""
## From here on
The rest of the hour needs a model trained on good labels. If your run copied the logs, you carry on with our
relabelled model (R in the stored results). If it relabelled them, you carry on with your own adapter. Every later
result you post carries your run 1 arm, copy or relabel, so the two groups can be compared.

If your run is late, skip the next cell and go straight to notebook 02: it picks up your run there.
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

A model that does well on the callers it trained on can break on callers who behave differently. This notebook finds
such a break, tries the cheap fixes first, then a fix by training.

The first cell starts run 2, a patch for our relabelled model. A patch is a short extra training run on calls that
cover a situation the model got wrong. This one is a small set of relabelled calls from callers who give details
early, start over or ask why. Even tables train **narrow** (those calls only), odd tables **mixed** (the same, plus as
many ordinary calls). It trains while you find the break and run the refusal contest. At the end you decide whether
to ship it.
"""),
    code("""
from bankdesk import audit

audit.setup()
RUN1 = audit.start_run("run 1")  # finds your run 1 without waiting for it
RUN2 = audit.start_run("run 2")  # your table's patch, by table number"""),
    md("""
**Predict.** What will your patch break? New training can change behaviour it did not target. Write a few words
between the quotes; your answer is posted to the room view.
"""),
    code("""
BREAKS = ""  # Your turn: what your table's patch will break, in a few words
audit.predict_patch_breaks(BREAKS, RUN2)"""),
    md("""
## Experiment 2. Code checks and tool descriptions against training
Real callers do not follow the script, so first find where the model breaks. Your model talks to **a caller worded
differently**: every sentence rewritten by another AI model, with habits real callers have. It gives details before
being asked, starts again mid-sentence, and asks why before giving its date of birth. The code calls it the unseen
caller (`audit.UNSEEN`). The next cell runs your model with the default caller and with this caller, on the same
calls, paired: compared call by call.
"""),
    code("""
MINE = audit.working_model(RUN1)  # your relabel run, or our relabelled model, which also plays for now if your run is not ready yet
UNSEEN = audit.run_pair(MINE, caller_wording=audit.UNSEEN)
UNSEEN.table()"""),
    md("""
To fix a break, first see how it happens. Open a call where a tool got a value the caller never said. What did the
caller do first? What date of birth did the agent pass, and where does it come from? Compare it with the tool
description printed below the call.
"""),
    code("""
BREAK = audit.invented_calls(UNSEEN)
audit.show_call(BREAK.flagged[0])
audit.show_tool_examples()"""),
    md("""
**Predict.** A code check that refuses any value the caller never said, and tells the agent to ask: will it fix this?
Type "yes" or "no".
"""),
    code("""
CODE_CHECK_FIXES_IT = ""  # Your turn: "yes" or "no"
audit.vote("code-check-fixes-it", CODE_CHECK_FIXES_IT, ("yes", "no"))"""),
    md("""
The organisers ran that code check, and tool descriptions without example values (stored). In the code below, "R" is
our relabelled model and "unseen" is the caller worded differently.
"""),
    code("""
TABLE = audit.fix_table([("R", "unseen"), ("R", "unseen + code check"), ("R", "unseen + no examples")])
audit.fix_differences(("R", "unseen"), ("R", "unseen + code check"))
audit.fix_differences(("R", "unseen"), ("R", "unseen + no examples"))
TABLE"""),
    md("""
The check refuses the value, but the model does not recover. Without the example, the model stops copying the example
date, but passes other values the caller never said and serves fewer callers. Inventing a value when details come out
of order is a habit learned from the data, not a rule the model broke: every logged caller gave its details when
asked. The code check told the model to ask, at the moment it decided, and the model did not. By the test in notebook
00, that points to a habit, so the fix belongs in the data. Run 2 changes the data.

## Experiment 3, part one. Code around the model: the tool's reply at the moment the model decides
Some failures are missing information, not habits. A tool's reply can give that information at the moment it is
needed, with no training at all.

This is the refusal contest, on a second break. A transfer over $1,000 needs a one-time code texted to the caller.
With the code checks on, the bank refuses such a transfer until the agent has checked the code. The bank's message
calls this "the second check". Some models check the code, then tell the caller the transfer is done without making
it. Two of the organisers' four final-run models do this, so the contest runs on our relabelled model, one of the two
(`agent="baseline"` in the code). The cell looks in your own calls first. Your own run rarely shows this break, so it
shows a stored call of our relabelled model. The refusal the model received, word for word:
"""),
    code("""
RETRY = audit.retry_calls(UNSEEN)
audit.show_refusal(RETRY.flagged[0])"""),
    md("""
**Predict.** Take thirty large transfers, each over $1,000, with this refusal as it is. How many will the model
complete? And in a few words, what would you add to the refusal?
"""),
    code("""
COMPLETED = None  # Your turn: a number from 0 to 30
ADD = ""          # Your turn: what you would add, in a few words
audit.predict_refusal(COMPLETED, ADD)"""),
    md("""
Now rewrite the refusal. **Your turn:** in the next cell, rewrite the text of `MY_REFUSAL`, keeping each line inside
its quotes, then run the cell. It runs the same thirty large transfers with the refusal as it is and with yours,
paired, and posts your text and its result to the room.
"""),
    code(f"""
{refusal_literal()}  # Your turn: rewrite this text
REFUSAL = audit.refusal_pair(MY_REFUSAL, agent="baseline")
audit.post_result("refusal", REFUSAL, notes=MY_REFUSAL)
REFUSAL.table()"""),
    md("""
The organisers' answer. The logged calls were recorded without the code checks, so not one training call shows the
bank refusing a tool. The organisers added one sentence to the refusal and ran their four final-run models on sixty
fresh large transfers (stored). In the table, R is our relabelled model, and RH is our relabelled model trained with
extra calls from callers who give details early. RH is trained on examples only: our final model is RH followed by
reinforcement learning (RH + RL).
"""),
    code('audit.lever_table("refusal message")'),
    md("""
The training logs never contained a refusal, so the model never saw the step after one. An instruction placed in the
tool's reply, at the moment it matters, finishes the job without any training.

## One failure, four places to fix it
One failure can often be fixed at several levels of the ladder, at very different costs. Side by side, you can see
what each level buys.

The organisers also trained our relabelled model again on its own calls that the bank scored as right, with no
refusal sentence anywhere. This is reinforcement learning (RL) in a simple form: the model learns from outcomes, not
from labels. **Predict.** Stop the model right after the one-time
code was checked and passed, where it used to say "Done". Does it now try the transfer again? The cell says how many
such calls there are. Type your guess as a number; it goes to the room.
"""),
    code("""
RETRIES = None  # Your turn: how many of those calls now retry the transfer (a number)
audit.predict_rl_retries(RETRIES)"""),
    md("""
The recipe, in three lines:
1. Let the model take practice calls on the simulator, with some randomness.
2. Keep one call per caller that the bank's records show was right.
3. Train on the model's own turns in those calls, mixed with as many ordinary relabelled turns.

The next cell shows the reveal, then the same failure fixed in four places (stored), then the test from notebook 00
on two failures.
"""),
    code("audit.one_failure_four_rungs()"),
    md("""
**Your call.** Which fix would you ship, and why? Talk it over with your table if you like, then type where you would
fix it (for example "tool reply", "fixed steps" or "RL"), and why, in a few words.
"""),
    code("""
SHIP_FIX = ""  # Your turn: where you would fix it, e.g. "tool reply", "fixed steps" or "RL"
WHY = ""       # Your turn: why, in a few words
audit.vote_ship_fix(SHIP_FIX, WHY)"""),
    md("""
## Experiment 3, part two. Training on examples (SFT): coverage, and what a patch breaks
Run 2 adds calls from callers who give details early, start over or ask why. That is coverage: which situations the
training data contains. New training can also change behaviour you did not target, so the patch is tested on callers
nobody trained or tuned on.

Ship the patch? The next cell compares your patch (set by your table number) with our relabelled model on the same
calls, with **the
final-test caller**: worded by yet another author and used only for the final test ("sealed caller" in the code). It
shows callers served correctly, calls with a value the caller never said, and hang-ups. This cell waits for your run
and prints where it is. While it waits, compare answers with your table. After 7 minutes the organisers' stored result
of the same patch stands in, labelled; run the cell again later to see your own.
"""),
    code("""
PATCHED = audit.evaluate_run2(RUN2)  # waits for run 2
PATCHED.table()"""),
    md("""
**Your call.** Ship if you would put this model on the bank's phone line tomorrow. Name the number that decided it
(agree with your table if you like), then type "ship" or "do not ship".
"""),
    code("""
DECISION = ""  # Your table's call: "ship" or "do not ship"
audit.post_run2(PATCHED, DECISION)"""),
    md("""
The organisers' runs of both patches, three seeds each, with the final-test caller (stored). In the code, "none" is
our relabelled model with no patch.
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
