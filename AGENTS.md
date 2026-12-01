# Fine-tuning workshop: notes for coding agents

`CLAUDE.md` is a symlink to this file; edit this file.

You are most likely helping an attendee of Phonely's fine-tuning workshop who is stuck. They have
about an hour, so fix the thing in front of them and get them back to the notebooks. The other
reader is someone developing this repo; that part is at the end.

## What the attendee is doing

They work through four notebooks in `content/notebooks/` (`00_start_here` to
`03_the_room_and_production`). The notebooks never touch a GPU. They call the workshop API through
the SDK (`import workshop as ws`), which queues LoRA training runs and routes chat requests to the
models. The task is a simulated bank phone line; all the data is synthetic.

## First, find out which setup you are in

| Check | Setup | What you can reach |
|---|---|---|
| `kubectl get pod workshop` shows a pod | **HyperPod** (the event: SageMaker Studio Code Editor next to the attendee's own cluster) | The checkout, `.venv`, the API on `127.0.0.1:8090` through a port-forward, the pod through `kubectl` |
| `dev/.state/env.sh` exists | **Dev mode** (a laptop; mock models, no GPU, no AWS) | Everything, locally. Run `source dev/.state/env.sh` first. |
| Neither, and you are in a JupyterLab terminal | **Pool** (a shared hub) | Only the attendee's own notebooks and the API. Anything about the GPUs or the hub is for an organiser. |

## Health check

Run these before guessing. In HyperPod and pool mode the SDK finds the API
(`http://127.0.0.1:8090`) and the token (`~/.workshop/token`) by itself.

```bash
.venv/bin/python -c "import workshop as ws; print(ws.me()); print(ws.status())"
curl -fsS http://127.0.0.1:8090/healthz
```

`ws.status()` lists the GPU workers (`healthy`, `state`, `loaded_adapters`), the queue length and
whether Claude is the real one or a mock. The SDK raises one exception, `ws.WorkshopError`, whose
message is a single line meant to be acted on: read it before reading a traceback.

HyperPod only:

```bash
kubectl get pod workshop                    # Running and READY 1/1 once the install has finished
kubectl logs workshop --tail=50             # the install and prepare log
kubectl exec workshop -- ls /opt/workshop/logs    # the API, vLLM and worker logs
cat ~/.workshop/port-forward.out            # the port-forward to the API
```

## Common problems (HyperPod)

| What you see | Likely cause | What to do |
|---|---|---|
| Notebooks cannot reach the API; `curl .../healthz` fails | The port-forward stopped | `bootstrap/hyperpod/connect.sh NN-name` (safe to run again) |
| "No workshop token found" | `connect.sh` did not finish, or the notebook runs on another kernel | Run `connect.sh` again; pick the kernel `fine-tuning-workshop (.venv)` |
| `ModuleNotFoundError: workshop` or `bankdesk` | The notebook is on the conda kernel | Select Kernel > Jupyter Kernel... > `fine-tuning-workshop (.venv)`, after the refresh arrow if it is not listed |
| The pod stays `Pending` | Kubernetes sees no free GPU | `kubectl describe pod workshop`; `start.sh` adds the G7 node types to the NVIDIA device plugin when no node shows a GPU |
| The pod is not ready yet | Its first start takes 12 to 30 minutes | `kubectl logs -f workshop` shows progress. Wait: this is normal. |
| The pod is in `Error` | The install failed | Read `kubectl logs workshop` and tell the attendee the cause before anything else (see the rules below) |
| The log stops with "vLLM did not answer" | Driver too old or GPU too small | `kubectl exec workshop -- tail -50 /opt/workshop/logs/vllm.log` |
| `job_already_active` from `ws.train` | One run per person at a time | `ws.jobs()` shows it; wait for it or `job.cancel()` |
| 503 "no GPU is available right now" | The worker is unhealthy or still loading | `ws.status()`; then the worker log in the pod |
| `git pull` says the branch has no upstream | The event cloned an older version | `git fetch origin main && git checkout -B main FETCH_HEAD` |

`RUNBOOK.md` has the full tables ("HyperPod mode" and "Troubleshooting") and `SPEC.md` says how the
parts fit together. Read the matching row there before inventing a fix.

## Rules

- **Do not delete the pod without asking.** In HyperPod mode the pod holds the trained adapters,
  the results and the whole install. `kubectl delete pod workshop` loses all of it and a new pod
  takes 12 to 30 minutes, which may be the rest of the session. Say what it costs and let the
  attendee decide.
- **Do not print tokens.** `~/.workshop/token`, `dev/.state/secrets.env` and the pod's
  `/etc/workshop/hub.env` hold them. Use them in a command without echoing them.
- **Do not answer the workshop for them.** The notebooks ask the attendee to predict, label and
  decide. Unblock errors and explain what a cell does; leave the predictions and the choices to
  them unless they ask.
- **One training run at a time.** The GPU trains one run at once, and each run takes minutes. Do
  not start runs to "test" something; use `ws.status()` and `ws.jobs()`.
- **Their notebook edits are theirs.** Fix a broken cell in place. To get the organisers' newer
  version of a notebook, use `ws.update_notebooks()`, which keeps their edits; do not overwrite
  the file or `git checkout` it.
- **Prefer the scripts.** `start.sh` and `connect.sh` are safe to run again and already handle the
  cluster connection, the kernel, the port-forward and the token. Do not rebuild those by hand.

## Where things are

| Path | What |
|---|---|
| `content/notebooks/` | The four notebooks the attendee runs |
| `src/workshop/` | The SDK the notebooks import (`ws.me`, `ws.status`, `ws.chat`, `ws.train`, `ws.jobs`, ...; the list is at the top of `__init__.py`) |
| `src/bankdesk/` | The task: simulator, scoring, and the notebooks' helpers (`audit.py`) |
| `src/workshop_api/`, `src/workshop_worker/` | The API and the GPU worker (they run in the pod, not here) |
| `bootstrap/hyperpod/` | `start.sh` (start the pod, then connect), `connect.sh` (reconnect), `agents.sh` (install Claude Code and Codex) |
| `RUNBOOK.md`, `SPEC.md` | Troubleshooting tables; how the parts fit together |

## If you are developing this repo instead

```bash
make venv     # Python 3.12 environment in .venv
make dev      # the API, a mock LLM and a mock worker on localhost; then: source dev/.state/env.sh
make test     # unit and integration tests, and every notebook run headless against the mocks
make lint     # ruff, shellcheck, cfn-lint
```

- Never edit the `.ipynb` files: `content/build_notebooks.py` writes them (`make notebooks`).
- `content/data/` is generated and deterministic (`make data`).
- Shell scripts must pass shellcheck, and `tests/infra/test_hyperpod.py` covers the HyperPod ones.
