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
  model is served right away from a shared pool of one to sixty GPUs.
- **A real fine-tuning loop.** Each person reads calls the bank's live model got wrong and names what
  went wrong, picks one kind of failure, and sees what the obvious fix (correcting the logged calls)
  does to it. Then they build their own training set, train it (about 80 seconds plus the queue), check
  what it fixed and what it broke, and post the result. The projector's room view adds up every fix in
  the room, and the room's predictions next to what happened.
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
./workshop smoke                     # end-to-end check: a test user trains a tiny model and uses it
./workshop prepare                   # before doors: trains the live model and the design space
./workshop scale 12                  # change the number of GPU workers, at any time
./workshop export && ./workshop destroy --all   # after the event
```

[RUNBOOK.md](RUNBOOK.md) has the timeline, every command and troubleshooting.

## Four ways to run it

| Mode | Where | For |
|---|---|---|
| Pool | AWS: one hub machine and N GPU workers | The event |
| Single machine | One GPU machine runs everything (`bootstrap/single.sh`) | Pilots, dry runs, small groups |
| HyperPod | One pod on each attendee's own GPU node runs single-machine mode (`bootstrap/hyperpod/`) | Events that give each attendee a cluster. Not yet run on one; no shared room view. |
| Laptop | Mock models, no GPU, no AWS (`make dev`, `make test`) | Development and tests |

All four run the same code.

## How many GPUs

On the event GPU (one NVIDIA RTX PRO 4500 Blackwell, as in g7.4xlarge):

| What | Time |
|---|---|
| One fix in notebook 02 (about 100 examples, continued from the live model) | about 80 s, one run per GPU at a time |
| One round of fixes for 100 people | about 20 minutes on 7 GPUs, 11 minutes on 14 |
| `./workshop prepare` (the live model, 5 obvious fixes and 24 design runs, then scoring) | about 45 minutes on 7 GPUs |
| Evaluation | 40 people at once on one GPU: 7.7 simulated calls per second, no errors |
| A new model ready to use | under a second after training, on the GPU that trained it |

Training is the limit, not evaluation. Going again (a second training run per person) is optional in
the notebook, for when the queue is short. Callers' waits are timed on each model's own speed, not on how crowded its
GPU is.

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
the bank's tools, and a score in dollars per call. The score tables show requests carried out (calls
where the agent changed an account) next to dollars, so a model that does nothing cannot look good on
one number. Everyone works alone, at their own pace, and predicts before they see (`ws.predict`);
the room view adds it all up.

| Time | What | Notebook |
|---|---|---|
| 6:30 | Talk, 10 min | |
| 6:40 | Hands-on 1, 15 min: the task, one call, three ways to score | `00_start_here`, `01_what_you_care_about` |
| 6:55 | Talk, 5 min: "your logs lie" | |
| 7:00 | Hands-on 2, 35 min: find the live model's failures, see what the obvious fix does, then build, train and check your own fix | `02_fix_one_failure` |
| 7:35 | Talk, 10 min: what the room fixed and what it broke; then the bank changes a rule | `./workshop release-notebooks` |
| 7:45 | Hands-on 3, 20 min: the rule change, Claude in three setups, where each fix belongs, is RL worth it | `03_the_rule_changes` |
| 8:05 | Close | |

Off the main path, `extras/design_your_data` builds a whole training set from the logs. Training and
serving only see JSONL files and model names, so the content can change up to the morning of the
event. `./workshop content` publishes new notebooks or data, and `./workshop update-hub` publishes code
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
| `src/bankdesk/` | The workshop task: simulator, scoring, curation designs, the fix-one-failure toolkit. |
| `content/` | The notebooks, written by `content/build_notebooks.py` (never edit the `.ipynb` files), and the synthetic data. |
| `dev/`, `tests/` | Laptop dev mode (mock LLM and worker) and tests. |
| `RUNBOOK.md`, `SPEC.md` | Running the event; how the parts fit together. |

## Development

```bash
make venv     # Python 3.12 environment
make test     # unit and integration tests, and every notebook run headless against mocks
make lint     # ruff, shellcheck, cfn-lint
make dev      # API + mock LLM + worker on localhost; then: source dev/.state/env.sh
```
