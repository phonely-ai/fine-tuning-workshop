"""Build the workshop notebooks from this readable script: ``python content/build_notebooks.py``.

Each notebook is a list of cells: ``md(...)`` for text and ``code(...)`` for code. Helpers live in ``bankdesk``
(``bankdesk.audit`` for notebooks 01 and 02). The notebooks go to ``content/notebooks/``. Notebooks released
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
*About 5 minutes.*

Today you audit a result and then fix what the audit finds. The result: a small open model, fine-tuned to answer
the phone for a fictional bank, beat Claude Haiku 5.5 on a simulated phone line.

You work alone, at your own pace. Each notebook runs from top to bottom. Your table talks at set moments, and the
room view (the projector) shows what the room posts.
"""),
    md("""
**How to run a notebook.** Click a code cell and press Shift+Enter. Run the cells from top to bottom.
If you would rather watch, use *Run > Run All Cells* and read along.
"""),
    code("""
import workshop as ws
from bankdesk import nb, scenarios, sim"""),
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
Look at three things: how the call ended (the right change, a wrong change, a hang-up, or nothing done), what
the simulated noise changed, and the average wait (how long the caller waited for each reply).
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

Next: `01_audit_the_win`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 01 Audit the win
# ---------------------------------------------------------------------------------------------

NB01 = [
    md("""
# 1. Audit the win
*About 20 minutes.*

On 28 November our small fine-tuned model beat Claude Haiku 5.5 on the simulated bank line: it served every
eligible caller, and Haiku did not. Before you sign a result like that, audit it. Four checks: how a call is
scored, how speed is judged, how mistakes are counted, and who the test callers are.

Every number here is computed in this notebook or read from a stored result; such cells print their source.
All calls are simulated, on synthetic accounts.
"""),
    code("""
from bankdesk import audit

audit.setup()"""),
    md("""
## 1. One call, scored by the ledger
Every call is scored against its hidden truth (the scenario card), never by how the call sounded. Three numbers,
all hour:
- **Eligible callers served**: callers the bank's rules allow to be helped who got exactly the right change,
  after passing the identity check (and the one-time code when the rules ask for it).
- **Wrong changes**: calls where an account was changed in a way the caller did not really ask for: a wrong
  amount, a wrong account, or a request the rules forbid.
- **Hang-ups**: calls where the caller gave up before the request was done.

The **ledger** is the bank's record of every account change, set next to what the caller really wanted. Read
the call to the end before you look at the ledger under it.
"""),
    code("""
CALL = audit.ledger_call()
audit.show_call(CALL)"""),
    md("""
How did the caller sound at the end? A call log, or a survey after the call, would mark this call a success.
The ledger does not.
"""),
    md("""
## 2. The board we got on 28 November
Two agents on the same locked calls: ordinary calls, and transfers on noisy lines where a misheard account
number or amount still looks valid (*look-alike* calls). A *trial* is a repeat run of the same calls with fresh
speech-recognition errors.
"""),
    code("audit.old_board()"),
    md("""
**Would you sign this?** Answer `"yes"` or `"no"`. Your answer goes to the room view.
"""),
    code("""
SIGN = ""  # Your turn: "yes" or "no"
audit.vote("sign-the-28-november-board", SIGN, ("yes", "no"))"""),
    md("""
## 3. Attack 1: the judge of speed
A slow reply can lose a caller. How much it costs depends on a rule inside the simulator: how waiting turns
into hang-ups.
"""),
    code("audit.patience_rules()"),
    md("""
The *scripted expert* is a script that follows the bank's rules perfectly; the fine-tuned model was trained to
copy agents like it. Run it on the first 30 locked calls at the fine-tuned model's reply time and at Haiku's,
under each rule. It runs here in about a second, without a GPU.
"""),
    code("audit.judge_of_speed()"),
    md("""
Does a perfect agent lose callers at Haiku's speed? Under which rule?

Now judge Haiku's own recorded calls from the old board again: the same 30 callers, the same waits, the two
rules. Compare its waits and turns per call with the expert's above.
"""),
    code("audit.rejudge_haiku()"),
    md("""
Which rule made speed look expensive? The fixed board, used from here on, judges waits with the measured curve.
"""),
    md("""
## 4. Attack 2: the penalties
A wrong change is the worst outcome: the scorer counts any change the caller's true request did not call for. On
the old board the simulated caller also said yes to offers it had not asked for. What were Haiku's wrong
changes?
"""),
    code("audit.haiku_wrong_changes()"),
    code("audit.list_wrong_changes()"),
    md("""
Open one. Then read the same caller on the fixed board, where the simulated caller declines offers it did not
ask for.
"""),
    code("""
audit.show_wrong_change(0)  # Your turn: try another number from the list above"""),
    md("""
Whose mistake was it: the agent's, or the simulated caller's and the scoring rule's?
"""),
    md("""
## 5. Attack 3: a caller nobody trained on
The simulated caller says every sentence from one wording table, and the training data was made with the same
table. The *unseen caller* has every sentence reworded by another model family, with habits: it gives details
before being asked, starts again mid-sentence, and asks why before giving its date of birth. The cards, the line
noise, the patience and the scoring stay the same.

Run the fine-tuned model on the same 30 calls with the default caller and with the unseen caller, paired: the same
calls in both arms, the difference call by call, with a 95% interval.
"""),
    code("""
UNSEEN = audit.run_pair("fine_tuned", caller_wording=audit.UNSEEN)
UNSEEN.table()"""),
    md("""
The organisers' stored run of the fine-tuned model on the same 30 calls (on a laptop, this is the real model's
result; on the GPUs it should look like yours):
"""),
    code("audit.stored_tuned_pair().table()"),
    md("Claude Haiku 5.5 on the same 30 callers (stored; Haiku is not run live here):"),
    code("audit.haiku_same_calls().table()"),
    md("""
Thirty calls give a wide interval. The organisers ran all the locked ordinary calls, with three trials on the
unseen caller:
"""),
    code("audit.unseen_full_set()"),
    md("Does the fine-tuned model drop? Does Haiku?"),
    md("""
## 6. Find the break
Which calls did the fine-tuned model lose to the unseen caller? The helper lists them, and flags every tool call
that got a value the caller never said: a date of birth whose year the caller never said, a name with words the
caller never said, or an example value printed in a tool's description.
"""),
    code("""
BREAK = audit.invented_calls(UNSEEN)
BREAK.table()"""),
    md("""
Open two flagged calls. What did the caller do in its first turn? What did the agent pass as the date of birth,
and where does that value come from?
"""),
    code("audit.show_call(BREAK.flagged[0])"),
    code("audit.show_call(BREAK.flagged[1])"),
    md("""
## 7. Post to the room
Which board would you sign now, and where do you think the fix lives? *Code*: a check in the bank's tools.
*Prompt*: the instructions and tool descriptions the model reads. *Weights*: the training data.
"""),
    code("""
BOARD = ""  # Your turn: "the 28 november board", "fixed patience and penalties" or "fixed board and unseen caller"
FIX = ""    # Your turn: "code", "prompt" or "weights"
audit.vote("board-you-would-sign", BOARD, audit.BOARDS)
audit.vote("where-the-fix-lives", FIX, audit.FIX_PLACES)"""),
    md("""
**Talk at your table (3 minutes).** Which attack changed your mind most? Would your own dashboard have caught
any of the four?

Next: `02_fix_it_cheaply`.
"""),
]

# ---------------------------------------------------------------------------------------------
# 02 Fix it in the cheapest place that holds it
# ---------------------------------------------------------------------------------------------

NB02 = [
    md("""
# 2. Fix it in the cheapest place that holds it
*About 25 minutes.*

The break: when a caller gives details before being asked, the fine-tuned model sometimes fills a tool argument
with a value nobody said, often the example date printed in the tool's description. There are three places to
fix it, from cheapest to dearest: a check in **code**, the **prompt** (here, the tool descriptions), and the
**weights** (the training data). Measure each on the same 30 unseen-caller calls, paired.
"""),
    code("""
from bankdesk import audit, nb

audit.setup()"""),
    md("""
## 1. Code: refuse a value nobody said
With the *code check* on, a tool given an account number, a name, a date of birth or an amount that the caller
never said answers "NOT HEARD" and tells the agent to ask the caller. The model does not change.
"""),
    code("""
CODE = audit.run_pair("fine_tuned", base={"caller_wording": audit.UNSEEN}, arg_check=True)
CODE.table()"""),
    code('audit.e9_compare("unseen + code check")'),
    md("""
Did the check stop the invented values? Did it serve more callers, or did the agent stall after the refusal?
"""),
    md("""
## 2. Prompt: no example values in the tool descriptions
The tool descriptions print example values. Here is `verify_caller` with and without them:
"""),
    code("audit.show_tool_examples()"),
    code("""
PROMPT = audit.run_pair("fine_tuned", base={"caller_wording": audit.UNSEEN}, tool_examples=False)
PROMPT.table()"""),
    code('audit.e9_compare("unseen + no examples")'),
    md("Without the example, does the model still fill in a date? Which one?"),
    md("""
## 3. Weights: what data teaches the model to listen?
The fine-tuned model learned from logged calls whose replies a rule book rewrote, and every logged caller spoke
from the same wording table, giving details in the same order. The organisers' run E9 trains three sets of the
same size from the same start:
- **relabelled logs (the baseline)**: the logged calls, every reply rewritten by the rule book.
- **plus callers who give details early**: half of the turns come from logged calls made with habit callers
  (most of them give details before being asked, start again, or ask why).
- **plus callers worded by another author**: the same, with half of the turns' caller lines reworded by
  another author (the replies stay the same).

Which serves the unseen caller best? Predict first.
"""),
    code("""
WEIGHTS = ""  # Your turn: copy one of the three names in bold above
audit.vote("which-training-data", WEIGHTS, audit.WEIGHT_CHOICES)"""),
    md("The organisers' results for the three sets (three training seeds each, all the locked calls):"),
    code("audit.e9_table()"),
    md("""
## 4. A table patch
One run per table: about 150 relabelled turns from the logged calls made with habit callers, training
continued from the fine-tuned model. Each table draws its own turns. If two people at a table start it, the service trains it once and both get
it. A run should take a couple of minutes, plus the queue. Here is the queue:
"""),
    code("nb.show_queue()"),
    code("PATCH_RUN = audit.train_patch()"),
    md("""
While it trains, read one corrected turn from your table's patch. What did the caller say first? What did the
logged agent do, and what does the patch teach instead?
"""),
    code("audit.show_corrected_call(PATCH_RUN)"),
    code("PATCH = PATCH_RUN.wait()"),
    md("""
Test the patch on the same 30 unseen-caller calls, with and without the code check, paired against the fine-tuned
model alone.
"""),
    code("audit.patch_board(PATCH)"),
    md("The organisers' own patch of this kind, on all the locked calls:"),
    code("""
audit.e9_compare("unseen", arm="R+patch")
audit.e9_compare("unseen + code check", arm="R+patch")"""),
    md("""
Post your table's call: ship the patch, keep the current model, or ship the patch with the code check.
"""),
    code("""
VERDICT = ""  # Your turn: "ship", "keep" or "ship with the code check"
audit.vote("table-patch", VERDICT, audit.PATCH_VERDICTS)"""),
    md("""
## 5. The board we would sign
The organisers' locked results: the fixed board, the unseen caller, and a third caller worded by yet another
model family that nobody looked at until now (the *sealed* caller), with Claude Haiku 5.5 beside each. Parts
still to come say "pending".
"""),
    code("audit.final_board()"),
    md("""
**Three rules from this hour**
- Every constant in your training data becomes a law in the weights: the caller's wording, the order in which
  details come, the example in a tool description.
- Put each fix in the cheapest place that holds it: code first, then the prompt, then the weights.
- Audit a win before you believe it: the judge of speed, the penalties, and callers nobody trained on.

**Talk at your table (3 minutes).** Which fix would you ship on Monday, and what would you measure first?
"""),
]

NOTEBOOKS = {
    "00_start_here": NB00,
    "01_audit_the_win": NB01,
    "02_fix_it_cheaply": NB02,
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
