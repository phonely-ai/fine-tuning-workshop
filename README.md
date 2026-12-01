# Fine-tuning workshop environment

Everything needed to run Phonely's hands-on workshop "How we fine-tuned our LLMs to outperform
larger general models, and how you can too" on AWS: the cloud setup, the GPU software, the service
that ties them together, and the workshop notebooks.

## What attendees get

- **Their own workspace.** Each person opens the event link, picks a login (`07-maria`: table
  number and first name), and gets their own JupyterLab with the workshop notebooks. Nobody waits
  on a tablemate, and someone who only wants to watch can run every cell without coding.
- **A GPU whenever they need one, without managing one.** Notebooks never touch a GPU directly.
  Training runs go into a queue and run on whichever GPU is free, and every person's fine-tuned
  model is served right away from a shared pool of one to two hundred GPUs.
- **An audit, then a fix.** Each person audits a win of a small fine-tuned model over Claude Haiku 5.5:
  how calls are scored, how speed is judged, how mistakes are counted, and a caller nobody trained on.
  Then they fix the break the audit finds in three places (a check in code, the tool descriptions, the
  training data), and each table trains one short patch on the GPUs and tests it. Every comparison is
  paired on the same calls, with a 95% interval. The projector's room view shows what the room posts.
- **A frontier model for reference.** Claude Haiku 5.5 on Amazon Bedrock runs on the same calls
  through the same interface.

## How it works

```
attendee browser ──HTTPS──▶ CloudFront ──▶ hub machine (one CPU instance)
                                            ├─ JupyterHub      one JupyterLab and Unix user per person
                                            └─ workshop API    queue, model routing, files, room view
                                                  ├─▶ Amazon Bedrock: Claude Haiku 5.5
                                                  └─▶ GPU workers (Auto Scaling group, any number)
                                                        vLLM: the base model plus LoRA adapters, loaded on demand
                                                        trainer: one LoRA run at a time per GPU
```

The base model is Qwen3-4B-Instruct-2507 (Apache-2.0). Software: vLLM 0.34, PyTorch 2.14 with
CUDA 13.0, Hugging Face TRL 1.19 and PEFT 0.22, JupyterHub 6.2, JupyterLab 4.6.

## What we need from AWS

| Item | What |
|---|---|
| Account | One AWS account used only for this event. Attendees never sign in to it. |
| Region | One with G7 instances and Claude Haiku 5.5 on Bedrock (for example `us-west-2`). |
| GPU quota | *Running On-Demand G and VT instances* of at least the number of GPU workers × 16 vCPUs (g7.4xlarge). Another single-GPU x86 instance type with an NVIDIA GPU of at least 32 GB is one setting (`WORKER_INSTANCE_TYPE`). |
| Hub quota | *Running On-Demand Standard instances* of at least 32 vCPUs (one m7i.8xlarge). |
| Bedrock | Access to Claude Haiku 5.5 in that region, with room for the peak load of the room. |
| Other | One Elastic IP, one CloudFront distribution, permission to create IAM roles. |

`./workshop preflight` checks the account, the quotas and Bedrock access, and says what is missing.
The number of GPUs can change at any time, including during the event (`./workshop scale N`).

## Deploy

Needs AWS CLI v2 and credentials for the account.

```bash
./workshop init --region us-west-2   # writes workshop.env with fresh random tokens; set WORKER_COUNT there
./workshop preflight                 # read-only checks; fix anything marked FAIL
./workshop deploy --wait-workers     # about 25 minutes, then waits for the GPU workers; prints the URLs
./workshop upload-adapters DIR       # the organisers' adapter archives, checked against their sha256, to the bucket
./workshop prepare                   # before doors: publishes them, trains the live model, checks them, waits until every GPU has them
./workshop smoke                     # end-to-end check: a test user trains a tiny model and uses it
./workshop scale 12                  # change the number of GPU workers, at any time
./workshop export && ./workshop destroy --all   # after the event
```

[RUNBOOK.md](RUNBOOK.md) has the timeline, every command and troubleshooting.

## Four ways to run it

| Mode | Where | For |
|---|---|---|
| Pool | AWS: one hub machine and N GPU workers | The event |
| Single machine | One GPU machine runs everything (`bootstrap/single.sh`) | Pilots, dry runs, small groups |
| HyperPod | One pod on each attendee's own GPU node runs single-machine mode (`bootstrap/hyperpod/`) | Events that give each attendee a cluster (run on the AWS dry run, 2026-12-01: ready 12 minutes after `start.sh`). No shared room view. |
| Laptop | Mock models, no GPU, no AWS (`make dev`, `make test`) | Development and tests |

All four run the same code.

## How many GPUs

On the event GPU (one NVIDIA RTX PRO 4500 Blackwell, as in g7.4xlarge):

| What | Time |
|---|---|
| A 100-example run continued from a fine-tuned adapter | about 80 s, one run per GPU at a time |
| An attendee's run (run 1: two adapters; run 2: one) | set in `content/data/cached/training.json` from the sizing run |
| `./workshop prepare` (publish the organisers' adapters, train the live model, check the notebooks' models) | about 10 minutes |
| Evaluation | 40 people at once on one GPU: 7.7 simulated calls per second, no errors |
| A new model ready to use | under a second after training, on the GPU that trained it |

Callers' waits are timed on each model's own speed, not on how crowded its GPU is.

## Security

- Only CloudFront reaches the hub; only the hub reaches the GPU workers; only the workers reach
  the API port. No SSH: operators use AWS Systems Manager. IMDSv2 everywhere.
- Each person's JupyterLab runs as its own Unix user with memory and CPU limits, and cannot reach
  the instance metadata service (so not the hub's AWS credentials) or the private address ranges
  (so not the GPU machines). Notebooks reach the API on localhost with a per-person token.
- The hub's IAM role can call Claude Haiku 5.5 and no other model. Both roles are denied
  Parameter Store. The bank data in the workshop is all synthetic.

## Workshop content

The workshop task is a simulated bank phone line: a scripted caller with speech-recognition noise,
the bank's tools, and a score checked against each call's hidden truth. The notebooks use three numbers:
eligible callers served, wrong changes and hang-ups. The hour is three experiments on improving a small
conversational model; in each the attendee predicts, runs and reads the room. Everyone trains two runs (or each
table does, when GPUs are fewer); the room's runs, pooled, give each experiment an error bar.

| Notebook | What |
|---|---|
| `00_start_here` | The playbook for beating a frontier model with an open one; starts training run 1 (copy or relabel the logs, half the room each way); the ladder of where each behaviour should live; one call scored by the ledger, scoring the right thing (about 5 min) |
| `01_the_labels` | Experiment 1: label three logged turns yourself, predict, read your run 1 on fresh calls, the room's two clouds, the prompt rung and who writes the labels beside them; the copy arm then carries on with R (about 12 min) |
| `02_the_break_and_the_fix` | Starts run 2 (a patch for R: narrow for even tables, mixed for odd) and asks what it will break; experiment 2: the break with the unseen caller and the stored cheap fixes; experiment 3: the refusal contest, one failure on four rungs (a prediction about RL, the reveal, the information-or-habit test, a table vote), then ship the patch or not on the sealed caller (about 20 min) |
| `03_the_room_and_production` | The room's answers to experiment 3, your turn on one failure nobody fixed (rung, fix and test, posted), the ladder as measured, one traffic decision, how much room (the playbook's next steps) (about 8 min) |

Results the organisers stored before the event are in `content/data/cached/` (each file names its source and
date; `python -m bankdesk.make_cached` writes them). `content/data/cached/models.json` names the organisers'
adapters the notebooks run (the live model, R and RH), and `content/data/cached/training.json` the attendees' two
training runs (data, size, minutes, settings). `e16.json` to `e21.json` there are the ladder's later rungs (weights by
RL, a bigger model, a workflow, a prompt line, a frontier model as the labeller, RL from RH): the notebooks show each
when its file is there and "pending" until then, and notebook 00 opens with E21, where the playbook ends.
`python -m bankdesk.make_rungs e16 e17 e18 e19 e20 e21 --runs <runs folder>` writes them from the organisers' call
files (all six are in), and `audit.check_to_come("e16.json")` checks a file against the format. Training and serving only see JSONL files and model names, so the content can change
up to the morning of the event. `./workshop content` publishes new notebooks or data, and `./workshop update-hub` publishes code
changes (including `src/bankdesk/`). People already working pull new notebooks with
`workshop.update_notebooks()` without losing their edits.

## Repository

| Path | What |
|---|---|
| `workshop` | Operator command (bash, AWS CLI v2). |
| `infra/` | CloudFormation: `base.yaml` (bucket), `workshop.yaml` (everything else). |
| `bootstrap/` | Machine setup: `hub/`, `worker/`, `single.sh`, `hyperpod/` (single-machine mode in a Kubernetes pod). |
| `src/workshop_api/` | The workshop API: queue, routing to GPUs and Bedrock, files, room view. |
| `src/workshop/` | The library notebooks use (`import workshop as ws`). |
| `src/workshop_worker/` | GPU worker: training runs and adapter loading. |
| `src/workshop_hub/` | JupyterHub settings, the login rule, per-person setup, the organiser commands. |
| `src/bankdesk/` | The workshop task: simulator, scoring, the helpers of the notebooks (`audit.py`), curation designs and the organisers' tools. |
| `content/` | The notebooks, written by `content/build_notebooks.py` (never edit the `.ipynb` files), and the synthetic data. |
| `dev/`, `tests/` | Laptop dev mode (mock LLM and worker) and tests. |
| `RUNBOOK.md`, `SPEC.md` | Running the event; how the parts fit together. |
| `AGENTS.md` | What an attendee's coding agent (Claude Code, Codex; installed by `bootstrap/hyperpod/agents.sh`) reads: how to check the setup, the common fixes, the rules. `CLAUDE.md` links to it. |

## Development

```bash
make venv     # Python 3.12 environment
make test     # unit and integration tests, and every notebook run headless against mocks
make lint     # ruff, shellcheck, cfn-lint
make dev      # API + mock LLM + worker on localhost; then: source dev/.state/env.sh
```
