# Fine-tuning workshop

Phonely's hands-on workshop "How we fine-tuned our LLMs to outperform larger general models, and how you can
too": the notebooks, and everything that runs them.

## Today (AWS SageMaker HyperPod)

You work alone in SageMaker Code Editor, with your own GPU.

1. Open a terminal in Code Editor and run, with your table number, a dash and your first name in lowercase:

   ```bash
   cd ~/fine-tuning-workshop && git pull
   bootstrap/hyperpod/start.sh 07-maria
   ```

   It connects to your cluster if it is not connected yet, starts the workshop on your GPU and ends with "Done". It takes about
   12 minutes.
2. Open `content/notebooks/00_start_here.ipynb` (File > Open File).
3. Pick the kernel: Select Kernel > Jupyter Kernel > `fine-tuning-workshop (.venv)`. If it is not listed,
   click the refresh arrow.
4. Run the cells from top to bottom (click a cell, press Shift+Enter), then go on to notebooks 01, 02 and 03.

If a notebook says it cannot reach the workshop service or a GPU, run this in the terminal and rerun the
cell:

```bash
bootstrap/hyperpod/connect.sh 07-maria
```

On your own GPU there is no shared room: the room view and the posted answers show your own results, beside
the organisers' stored runs.

## The notebooks

The task is a simulated bank phone line: a scripted caller, the bank's tools, and a score checked against
each caller's profile. Three numbers all hour: callers served correctly, wrong changes and hang-ups.

| Notebook | What you do |
|---|---|
| `00_start_here` | See the organisers' stored result, start training run 1 (copy the bank's logs, or relabel them), score one call by the bank's records (about 5 min) |
| `01_the_labels` | Label three logged turns yourself, predict, then test your run 1 on ordinary calls and misheard transfers (about 12 min) |
| `02_the_break_and_the_fix` | Start run 2 (a patch, set by your table number), find where the model breaks with a caller worded differently, rewrite the bank's refusal, decide whether to ship the patch (about 20 min) |
| `03_the_room_and_production` | Your answers to experiment 3, one failure nobody has fixed, where each fix belongs, a cost decision at your traffic, the next steps (about 8 min) |

Every number comes from a cell: run live, or read from a stored result in `content/data/cached/` whose source
the cell prints.

## For organisers

The same code runs in four modes:

| Mode | Where | For |
|---|---|---|
| HyperPod | One pod on each attendee's own GPU node runs single-machine mode (`bootstrap/hyperpod/`) | Today's event. Ready about 12 minutes after `start.sh` (AWS dry run, 2026-12-01). No shared room. |
| Pool | AWS: one JupyterHub machine and N GPU workers (`./workshop deploy`) | Large events with a shared room view |
| Single machine | One GPU machine runs everything (`bootstrap/single.sh`) | Pilots, dry runs, small groups |
| Laptop | Mock models, no GPU, no AWS (`make dev`, `make test`) | Development and tests |

- [RUNBOOK.md](RUNBOOK.md): running an event. HyperPod mode and its troubleshooting, what AWS must provide,
  deployment commands, timeline, sizing and measured speeds.
- [SPEC.md](SPEC.md): how the parts fit together (API, SDK, worker, content, hub).
- The notebooks are written by `content/build_notebooks.py`: edit that, never the `.ipynb` files.

| Path | What |
|---|---|
| `workshop` | Operator command for the pool mode (bash, AWS CLI v2). Not for attendees. |
| `infra/` | CloudFormation for the pool mode. |
| `bootstrap/` | Machine setup: `hub/`, `worker/`, `single.sh`, `hyperpod/`. |
| `src/workshop_api/` | The workshop API: queue, routing to GPUs and Bedrock, files, room view. |
| `src/workshop/` | The library notebooks use (`import workshop as ws`). |
| `src/workshop_worker/` | GPU worker: training runs and adapter loading. |
| `src/workshop_hub/` | JupyterHub settings, per-person setup, the organiser commands. |
| `src/bankdesk/` | The workshop task: simulator, scoring, the notebooks' helpers (`audit.py`), the organisers' tools. |
| `content/` | The notebooks, their builder and the synthetic data. |
| `dev/`, `tests/` | Laptop development (mock model and worker) and tests. |
| `AGENTS.md` | What an attendee's coding agent (Claude Code, Codex; installed by `bootstrap/hyperpod/agents.sh`) reads: how to check the setup, the common fixes, the rules. `CLAUDE.md` links to it. |

Laptop development:

```bash
make venv     # Python 3.12 environment
make test     # unit and integration tests, and every notebook run headless against mocks
make lint     # ruff, shellcheck, cfn-lint
make dev      # API + mock model + worker on localhost; then: source dev/.state/env.sh
```
