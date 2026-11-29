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
from bankdesk import nb, scenarios"""),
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
r_base = nb.play("base", card)"""),
    md("## The same call with Claude"),
    code("""
r_claude = nb.play("claude", card)"""),
    md("""
Look at three things: how the call ended (the right change, a wrong change, a hang-up, or nothing done), what
the simulated noise changed, and the average wait (how long the caller waited for each reply). The last line under
each call says what answered it: on a laptop a script stands in for both models, and a Claude reply from the
room's cache carries the original call's wait.
"""),
    md("""
### Your turn
Try another card. Card 4 is an impostor. Card 6 is a noisy line where a misheard account number
belongs to someone else.
"""),
    code("""
card = calls[6]  # try 4, 6 or 7
nb.show_card(card)
nb.play("base", card)"""),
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

On 28 November a small model beat Claude Haiku 5.5 on the simulated bank line: the base model fine-tuned on the
calls of a scripted expert (a script that follows the bank's rules perfectly) served every eligible caller, and
Haiku did not. Before you sign a result like that, audit it. Four checks: how a call is scored, how speed is
judged, how mistakes are counted, and who the test callers are.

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
The *scripted expert* is the script whose calls trained the winner. Run it on the first 30 locked calls at the
fine-tuned model's reply time and at Haiku's, under each rule. It runs here in about a second, without a GPU.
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

Two fine-tuned models from here on:
- **the 28 November winner**: the base model trained on the scripted expert's own calls. The expert never makes a
  mistake, so this is an idealised recipe.
- **the baseline R**: the base model trained on the bank's logged calls, every reply relabelled by a rule book. A
  real team could follow this recipe; notebook 02 tries to fix it.

How does each compare with Haiku, with the default caller and with the unseen caller? First the winner, matched
with Haiku on the same 30 callers, paired (stored: neither runs live here):
"""),
    code("audit.winner_pair().table()"),
    code("audit.haiku_same_calls().table()"),
    md("""
Now run the baseline R live on the same 30 calls, with the default caller and with the unseen caller, paired:
the same calls in both arms, the difference call by call, with a 95% interval.
"""),
    code("""
UNSEEN = audit.run_pair("baseline", caller_wording=audit.UNSEEN)
UNSEEN.table()"""),
    md("""
The organisers' stored run of R's recipe on the same 30 calls (on a laptop, this is the real model's result; on
the GPUs it should look like yours):
"""),
    code("audit.stored_tuned_pair().table()"),
    md("""
Thirty calls give a wide interval. The organisers ran all the locked ordinary calls, every training seed and
trial:
"""),
    code("audit.unseen_full_set()"),
    md("Does each fine-tuned model drop on the unseen caller? Does Haiku? Is either still ahead of Haiku there?"),
    md("""
## 6. Find the break
Which calls did the baseline R lose to the unseen caller? The helper lists them, and flags every tool call that
got a value the caller never said: a date of birth whose year the caller never said, a name with words the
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

The break: when a caller gives details before being asked, the baseline R sometimes passes a tool a value nobody
said, often the example date printed in the tool's description. Three places could fix it, from cheapest to
dearest: a check in **code**, the **prompt** (here, the tool descriptions), and the **weights** (the training
data). Try each on the same 30 unseen-caller calls, paired, and read the organisers' result on all the locked
calls next to yours.
"""),
    code("""
from bankdesk import audit, nb

audit.setup()"""),
    md("""
## Start your table's patch now
One training run per table: about 150 relabelled turns from logged calls made with habit callers, continued from
R. It trains while you work through steps 1 to 4, and you test it in step 5. Each table draws its own turns; if two
people at a table start it, the service trains it once and both get it. Here is the queue:
"""),
    code("nb.show_queue()"),
    code("PATCH_RUN = audit.train_patch()"),
    md("""
## 1. Code: refuse a value nobody said
With the *code check* on, a tool given an account number, a name, a date of birth or an amount that the caller
never said answers "NOT HEARD" and tells the agent to ask the caller. The model does not change.
"""),
    code("""
CODE = audit.run_pair("baseline", base={"caller_wording": audit.UNSEEN}, arg_check=True)
CODE.table()"""),
    md("The organisers' run of the same fix on all the locked ordinary calls:"),
    code('audit.stored_fix(("R", "unseen"), ("R", "unseen + code check"))'),
    md("""
Did the check serve more callers? Read why: the same caller, with R, first without the check and then with it
(stored calls).
"""),
    code('audit.show_e9_call("unseen")'),
    code('audit.show_e9_call("code check")'),
    md("""
In both calls R invents the date. Without the check, verification fails and R asks again; with the check, the tool
refuses the date and R asks again. Either way the bank never acts on the invented value, so the check changes
when R is stopped, not what R does.
"""),
    md("""
## 2. Prompt: no example values in the tool descriptions
The tool descriptions print example values. Here is `verify_caller` with and without them:
"""),
    code("audit.show_tool_examples()"),
    code("""
PROMPT = audit.run_pair("baseline", base={"caller_wording": audit.UNSEEN}, tool_examples=False)
PROMPT.table()"""),
    code('audit.stored_fix(("R", "unseen"), ("R", "unseen + no examples"))'),
    md("Without the example, does R stop inventing? A stored call:"),
    code('audit.show_e9_call("no examples")'),
    md("""
## 3. Why the cheap fixes miss: a habit, not a rule
R invents a value when a caller gives details in an order it never met in training: every logged caller gave its
details when asked. That is a habit learned from the data, not a rule R broke. A check in code can refuse the value
and a prompt can hide the example, but neither teaches R to ask for what is missing. A habit is changed where it
was learned: in the training data.
"""),
    md("""
## 4. Weights: training data with callers who give details early
The organisers trained three sets of the same size, each from the base model:
- **relabelled logs**: R itself, the logged calls with every reply relabelled by the rule book.
- **plus callers who give details early**: RH. Half of R's turns, and half from logged calls made with habit
  callers (most of them give details before being asked, start again, or ask why), relabelled the same way.
- **plus reworded callers**: RHW. Half of RH's turns, and half a separate draw of logged turns whose caller lines
  were reworded by another author (the replies unchanged).

Which serves the unseen caller best, and which stops the invented values? Predict first.
"""),
    code("""
WEIGHTS = ""  # Your turn: "relabelled logs", "plus callers who give details early" or "plus reworded callers"
audit.vote("which-training-data", WEIGHTS, audit.WEIGHT_CHOICES)"""),
    code("""
audit.fix_table([("R", "default caller"), ("R", "unseen"), ("RH", "default caller"), ("RH", "unseen"),
                 ("RHW", "unseen")])"""),
    code("""
audit.fix_differences(("R", "unseen"), ("RH", "unseen"))
audit.fix_differences(("R", "default caller"), ("RH", "default caller"))"""),
    md("RH on the same caller as in step 1 (stored):"),
    code('audit.show_e9_call("habit callers")'),
    md("""
And live: R and RH on the same 30 unseen-caller calls, paired. (On a laptop a script stands in for both, so the two
rows match.)
"""),
    code('audit.compare("baseline", "fix", caller_wording=audit.UNSEEN).table()'),
    md("""
## 5. Your table's patch
Where is it? If it is still queued, read step 6 first: it does not need the patch.
"""),
    code("PATCH_RUN.status()"),
    md("""
While you wait, read one corrected turn from your table's patch. What did the caller say first? What did the
logged agent do, and what does the patch teach instead?
"""),
    code("audit.show_corrected_call(PATCH_RUN)"),
    code("PATCH = PATCH_RUN.wait()"),
    md("R, your patch and RH on the same 30 unseen-caller calls, each paired against R:"),
    code("audit.patch_board(PATCH)"),
    md("The organisers' patch of this kind on all the locked ordinary calls:"),
    code('audit.stored_fix(("R", "unseen"), ("R+patch", "unseen"))'),
    md("""
Post your table's call: ship the patch, keep the baseline, or retrain with habit callers.
"""),
    code("""
VERDICT = ""  # Your turn: "ship the patch", "keep the baseline" or "retrain with habit callers"
audit.vote("table-patch", VERDICT, audit.PATCH_VERDICTS)"""),
    md("""
## 6. The board we would sign
The organisers' locked results: the fixed board, the unseen caller, and a third caller worded by yet another
model family that nobody looked at until now (the *sealed* caller), with Claude Haiku 5.5 beside them. Parts still
to come say "pending".
"""),
    code("audit.final_board()"),
    md("""
**Three rules from this hour**
- Every constant in your training data becomes a law in the weights: the caller's wording, the order in which
  details come, the example in a tool description.
- Put each fix in the cheapest place that holds it, and check that it holds: here the code check and the prompt
  did not, and the training data did.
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
