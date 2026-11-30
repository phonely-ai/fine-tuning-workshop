# Specification

How the parts fit together: the API, the SDK, the GPU worker, the hub and the workshop task. The
code's docstrings point to the sections here.

## What the system does

About 100 to 150 attendees sit at tables of four. Each person works alone in their own JupyterLab,
and tables compare results. The GPUs are a shared pool of any size. Attendees never see a GPU: their
notebooks call one service that queues LoRA training runs on whichever GPU is free and serves
everyone's adapters.

```
attendee browser ──HTTPS──▶ CloudFront ──▶ HUB machine (CPU, e.g. m7i.8xlarge)
                                            ├─ JupyterHub :8000  one JupyterLab per person (own Unix user)
                                            └─ workshop API :8090 (FastAPI, SQLite, files on disk)
                                                   ├─▶ Amazon Bedrock (Claude Haiku 5.5), for model "claude"
                                                   └─▶ GPU WORKERS (pool of N, Auto Scaling group)
                                                         each: vLLM :8000 (base model + LoRA adapters)
                                                               worker agent (pulls training jobs, runs them)
```

Two other modes run the same code:
- **single**: one GPU machine runs the hub, the API and one worker (pilots, dry runs, small groups).
- **dev**: a laptop runs the API, a mock worker and a mock LLM, with no GPU and no AWS. `make test`
  runs every test, and every notebook headless with a fake SDK.

## Conventions

- Python 3.12, type hints, `ruff` clean.
- No secrets in the repo. Tokens come from the environment or from files written at deploy time.
- The workshop's own services log one JSON object per line to stdout.
- Times in the workshop's records are UTC ISO 8601. File and job IDs are short random strings
  (`secrets.token_urlsafe(8)`) with a prefix: `file-`, `job-`.
- Base model: `Qwen/Qwen3-4B-Instruct-2507` (env `BASE_MODEL`).
- Ports: JupyterHub 8000 on the hub, the API 8090 on the hub, vLLM 8000 on workers.

## Identity

- Usernames are `NN-name`: two-digit table number, dash, lowercase name, e.g. `07-maria`
  (regex `^(?P<table>\d{2})-(?P<name>[a-z][a-z0-9]{1,15})$`). Table = int(NN).
- Table 00 is for the organisers: the admin login (`00-host`, admin password only) and the service
  accounts the operator commands mint through the admin API (`00-organiser`, `00-d...`). The hub
  refuses any other table-00 login, and any table-00 server for someone who is not an admin.
- The hub creates a Unix user `ws-<username>` per person.
- The API mints one **user token** per username (admin endpoint below). The hub puts it in the
  user's server environment as `WORKSHOP_TOKEN`, with `WORKSHOP_API_URL`, `WORKSHOP_USER` and
  `WORKSHOP_TABLE`. The SDK reads the token (or `~/.workshop/token`) and the API URL.
- Three bearer secrets: user tokens (one per person), `WORKER_TOKEN` (workers) and `ADMIN_TOKEN`
  (hub hooks, operator, admin page). vLLM on workers runs with `--api-key $WORKER_TOKEN`.

## Model names (OpenAI-compatible `model` field)

- `base`: the base model.
- `claude`: Claude Haiku 5.5 on Bedrock (`BEDROCK_MODEL_ID`, default `global.anthropic.claude-haiku-5-5`).
- Adapters: `<username>/<name>` for a person's adapter (e.g. `07-maria/fix-impostor`), and
  `shared/<name>` for adapters the organisers publish (`shared/live`, `shared/all-hindsight-fixed-300-s1`).
  Adapter `name` regex `^[a-z0-9][a-z0-9-]{0,47}$`.
- A user may use `base`, `claude`, all `shared/*`, their own adapters and their tablemates' adapters
  (same table number). Another table's adapter returns 403.

## API (workshop_api)

All JSON unless noted. Errors: `{"error": {"code": "...", "message": "..."}}` with a meaningful HTTP
status. 429 and 503 carry `Retry-After`; the SDK retries them with backoff. The API serves every route
both at `/` and under `/services/workshop/` (JupyterHub proxies it there, so the room view is reachable
from the hub URL).

### Users (Bearer user token)

| Method, path | Body | Returns |
|---|---|---|
| `GET /v1/me` | | `{user, table, name}` |
| `GET /v1/status` | | `{workers: [{id, gpu, healthy, state, loaded_adapters, inflight, max_jobs, running_jobs}], preload_adapters, queue_length, running_jobs, queue_wait_s, base_model, event_calls, claude: {available, backend, cache_entries}}` (`preload_adapters`: the shared adapters every healthy worker is asked to keep loaded, the `PRELOAD_ADAPTERS` that are published; `event_calls`: calls per test set, as the organisers set it; the notebooks' live comparisons run a fixed 30; `queue_wait_s`: about how many seconds a run this person queued now would wait for a GPU, null when no GPU is ready) |
| `GET /v1/models` | | OpenAI list of the models this user may use |
| `POST /v1/chat/completions` | OpenAI chat completion request (non-streaming; `stream: true` returns 400) | OpenAI chat completion response, plus header `x-workshop-latency-ms` and, for Claude, `x-workshop-cache: hit\|miss` |
| `POST /v1/files` | multipart, field `file` (JSONL, at most 20 MB and 20,000 lines, each a JSON object; 200 MB per person in all) | `{id, filename, bytes, lines, created_at}` |
| `GET /v1/files` | | `{data: [file...]}` (own files) |
| `POST /v1/training/jobs` | `{name, file_id, recipe: {lora_rank, lora_alpha, learning_rate, epochs, max_steps, max_seq_len, batch_size, seed, init_adapter}}` (every recipe field optional) | job object |
| `GET /v1/training/jobs` | | `{data: [job...]}` (own jobs, newest first) |
| `GET /v1/training/jobs/{id}` | | job object (own or a tablemate's) |
| `POST /v1/training/jobs/{id}/cancel` | | job object |
| `GET /v1/adapters` | | `{data: [{id, owner, table, created_at, job_id, recipe, train_key, parent}]}` visible to this user (`parent`: the adapter its training continued from, or null) |
| `POST /v1/leaderboard` | `{model, recipe, metrics: {str: number}, notes?}` | entry. A metric the scoring cannot produce is 400 `invalid_metric` (dollars per call outside -25 to 12, a change in dollars outside -37 to 37, a share outside 0 to 1, a call count that is not a whole number or exceeds its total) |
| `GET /v1/leaderboard` | query `table?` | `{data: [entry...]}` |
| `POST /v1/predictions` | `{question, answer}`: question id `^[a-z0-9][a-z0-9-]{0,63}$`; answer a text of 1 to 64 characters or a finite number | `{user, question, answer, created_at, replaced}`. One answer per person per question; a later one replaces it |
| `GET /v1/predictions` | query `question?` | with `question`: `{question, count, counts, numeric_count, mean, median, mine}`; without: `{data: [...]}`, one per question |

Job object: `{id, name, owner, table, status, position, eta_s, file_id, recipe, progress: {step,
total_steps, loss, epoch}, worker, created_at, started_at, finished_at, adapter, error, log_tail,
cached, shared_run, train_key}`. `status` is one of `queued, running, succeeded, failed, cancelled`.
`position` is the place in the queue while queued, and `eta_s` about how many seconds until the run
starts (null when no GPU is ready). `adapter` is the model id once succeeded. `cached`
is true when an identical run had already succeeded, so this one succeeded at once; `shared_run` is
true when this run waits for an identical run already queued or running.

### Recipe defaults and caps

Enforced by the API: `lora_rank` 16 (4 to 64), `lora_alpha` 2 × rank, `learning_rate` 2e-4 (1e-6 to
1e-3), `epochs` 1 (1 to 3), `max_steps` 0 = no cap (cap 400), `max_seq_len` 2048 (cap 4096),
`batch_size` 8 (1 to 32), `seed` 0. At most 20,000 training examples. Wall-clock limit per attempt:
15 minutes from the claim (`JOB_TIMEOUT_S`).

### Continued training

`init_adapter` names an adapter to keep training, such as `shared/live` or `07-maria/fix-impostor`.

- The API checks it like a chat model: a malformed id is 400 `invalid_recipe`, another table's adapter
  403 `forbidden`, a missing adapter or archive 404 `adapter_not_found`.
- Training keeps the starting adapter's own LoRA rank and alpha: the API replaces the recipe's with
  the start's, so they never change the cache key. The job log starts with "continues training <id>".
- The claimed job carries `init_adapter_sha256`, the checksum of the start's archive when the run was
  queued. The worker downloads the start, checks the checksum (a start republished meanwhile fails the
  job: "the starting adapter ... changed after this run was queued"), unpacks it safely (no links, no
  paths outside the job's folder, at most 256 entries and 4 GB) and passes it to the trainer as
  `--init-adapter DIR`.
- The new adapter records `parent` = the start's id.

### Scheduling

At most **one queued-or-running job per user**: a second `POST` returns 409 with the existing job.
Fair order: everyone's first run before anyone's second, then FIFO. A job is ordered by how many of
its owner's runs had already trained on a GPU when it was queued (cached and shared runs do not count),
then by arrival; with few GPUs and a full room, someone going again waits behind people who have not
trained yet. A worker runs up to `max_jobs` jobs at once (its `MAX_CONCURRENT_JOBS`, default 1), one
per claim, and a claim looks only at jobs whose LoRA rank the worker supports. A claim lists the jobs
the worker is still running; any other job the API thinks runs there was lost and is requeued. A
running job whose worker stops heartbeating for 60 s goes back to the very front of the queue once.

Wait estimates (`eta_s`, `queue_wait_s`): every training slot of a healthy worker frees up when its run
ends (from the run's own speed so far), then takes the next queued run, which lasts a typical run (the
median of the last 20 real runs once three have finished, else `TRAIN_ESTIMATE_S`, 180 s).

### Training cache

`CACHE_TRAINING=1` (the default; `0` turns it off). People build training sets from a few choices with
fixed seeds, so many submit byte-identical data with identical settings. Each job's key is sha256 over
the base model, the normalized recipe and the sha256 of the training file. With `init_adapter`, the key
names the start by what it is (its own training key, or its archive's checksum), not by its id, so
the same start, data and settings hit the cache and different starts never collide.

- If an adapter with the same key exists and its archive is on disk, the new job succeeds at once
  (`cached: true`), and `<username>/<name>` points at the same archive (no copy). Naming, table
  visibility and the leaderboard treat it as the person's own adapter.
- Else, if a job with the same key is queued or running, the new job follows it: it is never claimed,
  it shows that job's status and progress, and it succeeds (with its own adapter name) or fails with it.
- Cancelling a follower never affects the job it follows. If the owner cancels a job that others
  follow, the oldest follower takes its place in the queue.
- A follower counts as its owner's one active job. `queue_length` counts only real runs.

### Chat routing

- `claude`: the API translates the OpenAI request to Bedrock Converse (system, messages, tool calls and
  results, tools, tool_choice, temperature, max_tokens), calls Bedrock with the hub's IAM role and
  translates back. `CLAUDE_BACKEND=bedrock|mock`; `CLAUDE_THINKING=off|on`. Identical requests with
  `temperature == 0` are cached in SQLite. Limits: `CLAUDE_MAX_CONCURRENCY` (default 48) across the
  room and 4 in flight per user; over the limit a request waits up to 30 s, then gets 429.
- `base` and adapters: forwarded to a healthy worker's vLLM, with `model` rewritten to the vLLM name.
  An adapter from the training cache is served under the name of the adapter whose archive it shares,
  so one loaded LoRA serves everyone who trained the same set. The API picks the worker that has the
  adapter loaded with the fewest requests in flight; if none has it, it tells the least-loaded healthy
  worker to load it and waits up to 90 s. Caps: 16 in flight per user, 32 per worker
  (`WORKER_INFLIGHT_CAP`: one event GPU serves the most turns per second at 16 to 32 at once). With no healthy
  worker: 503 "no GPU is available right now". A request that has to wait keeps its place: each
  finished request wakes the longest-waiting request its worker can serve (one, not all), and a
  change to the pool (a worker joins, leaves, loads an adapter or becomes healthy) wakes every waiter.
- Shared adapters (`shared/*`, which everyone evaluates) spread: when the least busy worker holding one
  has 8 or more requests in flight and another worker has at least 4 fewer, that worker is asked to load
  it too (at most 16 such loads of one adapter at a time; the request itself does not wait). The ones in
  `PRELOAD_ADAPTERS` are loaded on every healthy worker as soon as they are published. A person's own
  adapter stays on the worker that trained it until that worker is full.

### Workers (Bearer WORKER_TOKEN)

| Method, path | Body | Returns |
|---|---|---|
| `POST /worker/register` | `{worker_id, vllm_url, gpu_name?, gpu_mem_gb?, max_lora_rank?, max_jobs?}` | `{ok: true, heartbeat_s: 2, base_model}` |
| `POST /worker/heartbeat` | `{worker_id, state?: idle\|training\|loading, vllm_healthy?, loaded_adapters?, inflight?, gpu_mem_used_gb?, job_id?, job_ids?}` | `{commands: [{op: "load_adapter" \| "unload_adapter", adapter} \| {op: "cancel_job", job_id}]}` |
| `POST /worker/jobs/claim` | `{worker_id, running_jobs?: [id]}` | 200 `{job: {id, name, owner, adapter_id, file_id, recipe, base_model, timeout_s, attempt, init_adapter_sha256}}` or 204 |
| `POST /worker/jobs/{id}/progress` | `{worker_id, attempt, step, total_steps, loss, epoch, log_lines}` | `{ok, cancel: bool}` |
| `POST /worker/jobs/{id}/complete` | multipart: `worker_id`, `attempt`, `adapter` (tar.gz of the adapter directory), `metrics` (JSON string, optional) | `{ok}` |
| `POST /worker/jobs/{id}/fail` | `{worker_id, attempt, error, log_tail}` | `{ok}` |
| `GET /worker/files/{file_id}` | | the JSONL bytes |
| `GET /worker/adapters/{adapter_id}` | | tar.gz bytes (sent in 1 MB chunks, at most 96 archives at once; the others wait their turn) |

`attempt` is the one the claim returned; a report from an attempt that is no longer current gets 409
`stale_attempt`. A worker that misses heartbeats for 15 s is unhealthy (no routing); after 60 s it is
removed and its running job is requeued. Archive uploads are checked for the bearer token before any byte of the body
is read, capped at 2 GB while they stream, and refused past 256 entries or 4 GB unpacked.

### Admin (Bearer ADMIN_TOKEN)

Every `/admin/...` route needs the bearer header. Only the HTML dashboard (`GET /admin`) also takes
`?token=` (swapped at once for a login cookie scoped to the dashboard's own path) or that cookie; its
login form posts the token (form field `token`) to `POST /admin/login`.

| Method, path | Body | Returns |
|---|---|---|
| `POST /admin/users` | `{username}` | `{user, table, token}` (the same token on repeat) |
| `POST /admin/adapters` | multipart `adapter` tar.gz + `name` | `{id: "shared/<name>", unchanged}` (`unchanged`: true when the archive has the sha256 of the one already published under that name; then workers keep their copy and nothing is downloaded again. A changed archive makes workers drop the old copy) |
| `POST /admin/adapters/promote` | `{source, name}` | `{id: "shared/<name>", source, unchanged}` (publishes a trained adapter as shared; `unchanged` as above) |
| `GET /admin/state` | | everything in `/v1/status` plus users, jobs by status, Claude usage, recent errors, `loop` (how late the event loop wakes up: p50, p95, max) and `db` (SQLite statements: count, mean and max ms) |
| `POST /admin/room/design-space` | `{designs: [...], references: [...]}` (`make_baselines --post-room` sends it) | `{ok, designs, references}`; the room view shows it |
| `GET /admin` | `?token=`, the login cookie or the bearer header | HTML dashboard, refreshes every 5 s |

### Public

| Method, path | Returns |
|---|---|
| `GET /healthz` | `{ok: true}` |
| `GET /leaderboard` | The room view: HTML for the projector (no login, refreshes every 5 s, sized for 1920×1080). A render is reused for 2 s, so its cost does not grow with the number of viewers. |

The room view shows, from top to bottom:
- **Fixes** (notebook 02): per failure type, how many fixes clearly fixed their own calls, the median
  change on ordinary calls and the median requests carried out; then every fix as a point (across: the
  change on its own calls; up: the change on ordinary calls), coloured by where its data came from,
  with a red ring when it carries out fewer than half the live model's requests.
- **Design space (trained before the event)**: each design's dollars per call and requests carried out
  on both test sets (mean and seed range), next to the room's `best-design` votes.
- **Standard calls** and **before and after the rule change**, grouped by design (`?by=design`, the
  default) or by one choice (`?by=keep|labels|rules|size`).
- The room's predictions next to what happened, and each table's score (its best member's).

The fixes and design tables show requests carried out next to dollars.

### Configuration (environment)

`API_HOST` (0.0.0.0), `API_PORT` (8090), `DATA_DIR` (`/var/lib/workshop`), `BASE_MODEL`,
`WORKER_TOKEN`, `ADMIN_TOKEN`, `BEDROCK_MODEL_ID`, `AWS_REGION`, `CLAUDE_BACKEND`, `CLAUDE_THINKING`,
`CLAUDE_MAX_CONCURRENCY`, `JOB_TIMEOUT_S`, `TRAIN_ESTIMATE_S` (180: the run length wait estimates assume
until three runs have finished), `PRELOAD_ADAPTERS` (`shared/live,shared/e10-r-s2,shared/e10-rh-s2`, published ones only; comma-separated shared adapters kept
loaded on every healthy worker, asked at its heartbeats once published, never unloaded to make room; `none`
turns it off), `CACHE_TRAINING` (1), `VLLM_STOP_TOKEN_IDS` (default from
`BASE_MODEL`'s tokenizer), `VLLM_MODEL_MS_BASE` and `VLLM_MODEL_MS_ADAPTER` (`a,b,c`: model time in ms =
a + b × prompt tokens + c × completion tokens; defaults per model in `config.py`), `EVENT_CALLS`
(calls per test set reported in `/v1/status`: 12 by default, 50 as the hub install writes it),
`PREDICTION_QUESTIONS` (optional: when set, only these question ids are accepted). One process
(uvicorn with uvloop and httptools, asyncio; requests to the workers' vLLM through aiohttp); SQLite in
WAL mode under `DATA_DIR`, checkpointed every 10 s in a thread rather than by the API's own writes;
files under `DATA_DIR/files`, adapters under `DATA_DIR/adapters`. Routine requests (chat, heartbeats,
claims, progress, job polls, status) are logged at DEBUG unless they fail or take over 10 s, and
summarised once a minute in one INFO line (`"event": "requests"`: count, p50, p95, max, errors per kind).

## SDK (`import workshop as ws`)

```python
ws.me() -> dict                         # {"user", "table", "name"}
ws.status() -> dict                     # pool and queue
ws.client() -> openai.OpenAI            # base_url = API + "/v1", api_key = user token
ws.chat(model, messages, tools=None, **kwargs) -> dict   # OpenAI response as dict, retries 429/503
ws.models() -> list[str]
ws.upload(data, filename=None) -> str   # data: path or list[dict]; returns file id
ws.train(name, data, recipe=None) -> Job          # data: file id, path or list[dict]; recipe may name
                                        # "init_adapter" (e.g. "shared/live") to continue that adapter
Job.id, Job.status(), Job.wait(progress=True, poll_s=3) -> str (adapter id), Job.logs(), Job.cancel()
Job.cached -> bool                      # True: this exact training set was already trained
ws.predict(question, answer) -> dict    # one answer per person per question; a later one replaces it
ws.predictions(question=None) -> dict   # {count, counts, mean, median, mine}; without a question, a list
ws.jobs() -> list[dict]
ws.adapters() -> list[dict]
ws.submit(model, metrics, recipe, notes="") -> dict
ws.leaderboard(table=None) -> pandas.DataFrame if pandas is installed, else list[dict]
ws.update_notebooks() -> list[str]      # copies new or changed content into the home folder
                                        # without overwriting edited files (writes "<name> (updated).ipynb")
```

Errors raise `ws.WorkshopError` with a one-line, plain-English message (e.g. "Your previous training
run is still queued (position 3). Wait for it or cancel it with job.cancel()."). `Job.wait` prints one
updating line: queue position, then step/total and loss, then "done: <adapter>". A cached job prints
"Ready at once: this exact training set was already trained" and returns at once.

## Worker (workshop_worker)

- `workshop-worker` (the agent): env `API_URL`, `WORKER_TOKEN`, `VLLM_URL` (default
  `http://127.0.0.1:8000`), `WORKER_ID` (default hostname), `ADAPTER_DIR` (`/opt/workshop/adapters`),
  `BASE_MODEL`, `TRAINER` (`real` or `mock`), `CHAT_TEMPLATE_KWARGS` (JSON, default `{}`),
  `MAX_CONCURRENT_JOBS` (1), `MIN_FREE_GPU_GB` (12), `JOB_SETTLE_S` (120). Unset GPU settings take the
  base model's defaults from `bootstrap/worker/model-defaults`.
- `CHAT_TEMPLATE_KWARGS` goes to the chat template in training and to vLLM
  (`--default-chat-template-kwargs`), so adapters are trained on exactly the prompts vLLM serves.
- It registers, heartbeats every 2 s, runs the API's commands, and claims a job while it has a free
  slot. Each training run is a **subprocess** (so GPU memory is released after every job); it streams
  progress, loads the new adapter into its own vLLM and checks that it answers, then uploads it, so the
  owner's first request needs no download.
- Trainer (`python -m workshop_worker.train --job job.json --data data.jsonl --out DIR [--init-adapter
  DIR]`): TRL `SFTTrainer` with a PEFT LoRA on `BASE_MODEL`, bf16, gradient checkpointing, all linear
  layers, loss on the completion only. Progress goes to stdout as JSON lines. `--init-adapter DIR`
  continues training that adapter (its rank and alpha are kept). `TRAINER=mock` sleeps a few seconds
  and writes a tiny fake adapter (dev mode and tests); with `--init-adapter` it also records how the
  scripted model behaves after learning from the data (`bankdesk.mock_policy.learned_profile`).
- Several runs per GPU: another job is claimed only while a slot is free, every running trainer has
  taken its first step (or `JOB_SETTLE_S` passed) and at least `MIN_FREE_GPU_GB` of GPU memory is free.
- vLLM launcher (`bootstrap/worker/vllm-serve`): `--enable-lora --max-loras 8 --max-cpu-loras 64
  --max-lora-rank 64 --gpu-memory-utilization ${VLLM_GPU_FRACTION} --max-model-len 8192
  --enable-auto-tool-choice --tool-call-parser hermes --api-key $WORKER_TOKEN`, with
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, plus `--default-chat-template-kwargs` when
  `CHAT_TEMPLATE_KWARGS` is set, and `VLLM_EXTRA_ARGS`.

## Training data format (what the platform accepts)

JSONL, one example per line, conversational prompt-completion:
`{"prompt": [{"role": "system"|"user"|"assistant"|"tool", ...}], "completion": [{"role":
"assistant", "content": "...", "tool_calls"?: [...]}], "tools"?: [...]}`. The trainer knows nothing
about the workshop task: `bankdesk` turns logged calls into this format.

## Content (bankdesk and notebooks)

- `bankdesk` is the workshop task, and runs end to end in every mode.
  - `bankdesk.scenarios`: scenario cards with hidden truth; the standard set and the rule-change set.
  - `bankdesk.sim`: the scripted caller with speech-recognition noise, the tools and the account
    database; `run_call(model, scenario, policy) -> CallResult` and `run_eval(model, scenarios,
    policy, concurrency=8)`, through `ws.chat`.
  - `bankdesk.score`: dollars per call (+12 correct resolution, -25 wrong account change, -4 hang-up,
    0 unresolved), accuracy, a failure breakdown, and requests carried out (calls where the agent
    changed an account, right or wrong), shown next to dollars in the score tables.
  - `bankdesk.recipes`: curation as three choices, a size and a training seed. A design
    `<keep>-<labels>-<rules>`: keep `all|successful`, labels `logged|hindsight`, rules `fixed|varied`
    (eight designs). The size is the base model's standard size (`recipes.STANDARD_SIZES`: 300 for
    `Qwen/Qwen3-4B-Instruct-2507`, 1000 for `Qwen/Qwen3-1.7B`) and the seeds are `recipes.SEEDS`. The
    adapter is `<design>-<size>-s<seed>`; the leaderboard recipe and the prediction ids use
    `<design>-<size>`, so a design's seeds group together. `recipes.training_set(design, size, logs,
    seed=0)` is the one function the notebooks and `make_shared_adapters` both call, so the training
    cache answers every standard run at once.
  - `bankdesk.make_shared_adapters`: trains the design space (8 designs × sizes × seeds; `--seeds` and
    `--sizes` split the work) and publishes each run as `shared/<design>-<size>-s<seed>`; `--live`
    trains only the live model (`all-logged-fixed` at the standard size, seed 0) as `shared/live`;
    `--obvious` trains the obvious fix of every failure type from `shared/live` (round 1 of notebook 02)
    as `shared/obvious-<failure>`.
  - `bankdesk.make_baselines`: runs Claude, base, approve-everything, `shared/live` and every
    `shared/<design>-<size>-s<seed>` on both test sets, the live model also on every failure type's
    test calls, and each obvious fix on its failure's test calls and the standard set, into
    `baselines.json`, keeping every call's outcome so notebooks can pair calls. The file names where its
    numbers come from (`backend`: real models, or scripted models for laptop mode and the tests, as in
    the sample file in the repo), the event and the base model. `--merge`, `--verify`, `--post-room` and
    `--warm-claude` are the steps the earlier `./workshop prepare` ran (it no longer does: the notebooks read none
    of it).
  - `bankdesk.audit`: the helpers of notebooks 00 to 03. Live runs use the first 30 calls of the locked
    ordinary set on the fixed board (guards on, measured-scale patience), or a lever's development set. `run_pair` runs one agent twice on
    the same calls (settings before and after) and `compare` two agents; both report the three numbers
    (eligible callers served, wrong changes, hang-ups) and the calls in which a tool got a value the caller
    never said, on the calls that ran in both arms, with paired differences and 95% bootstrap intervals over
    calls (training seeds averaged within a call). A rerun retries only the calls that failed to run.
    `invented_values` flags values the caller never said (a date of birth whose year was never said, a name with
    words never said, the tool descriptions' example values); `invented_calls` lists a run's lost and flagged
    calls and falls back to the stored calls of the real model when a scripted stand-in cannot show the break;
    `show_call` prints a call with the flags, the ledger (the bank's changes next to what the caller wanted) and
    the three numbers. Stored results are read from `content/data/cached/`: `fix_table`, `stored_fix` and
    `show_e9_call` show the organisers' training-data runs (E9, and E10 when stored) and `final_board` the
    locked results. `models.json` names the organisers' adapters, `live`, `baseline` (R) and `fix` (RH)
    (`get_agent("baseline")`); when one is not available, and on a laptop (where a script answers for every
    model), a scripted stand-in plays it and every cell says so. `start_run("run 1")` trains a person's adapters
    of one run of `training.json` one after the other in a background thread and returns at once: deterministic
    adapter names (run, arm, size), each person's own seed for the draw and the training, the data drawn as the
    organisers' sizing run draws it (`training_rows`: copy, relabel, habits, relabel+habits); a rerun or the next
    notebook picks up adapters already trained and runs already queued or training, waits for the person's other
    active run, and looks again on a 409. `TrainingRun.agents()` waits and returns the adapters, replacing a
    missing one by the organisers' model of the same recipe (and never posting it). The levers without training:
    `score_the_right_thing`, `readback_prompt` and `prompt_with`, `lever_table` (stored levers), `cost_table`.
    `retry_calls` and `claimed_done` find a refused transfer reported to the caller as done; `seed_note` puts the
    organisers' seed spread beside a single run. `post_result` posts a lever's paired result (own adapters only)
    and `room_levers` pools everyone's latest post per lever with a 95% bootstrap interval across people. `vote`
    posts to the room view and carries on, saying so, when the room view is not reachable.
  - `bankdesk.make_cached`: writes `content/data/cached/` from the organisers' simulation runs (`--runs`),
    naming every file's source and date.
  - `bankdesk.fixes`: fix one failure (the earlier notebook 02; the scenario checks still use it). The live model `shared/live`; five failure types (`impostor`,
    `misheard`, `second-check`, `phone-limit`, `repeats-itself`), each with the score causes it covers,
    30 test calls of its own and the logged calls that belong to it. `mystery_calls` plays some of the
    live model's failed test calls again without saying what went wrong, and `reveal` puts each guess
    next to the cause. Round 1, `obvious_fix` and `obvious_fix_data`: the logged calls of a failure
    corrected with hindsight, the same examples for everyone, trained and scored by the earlier `prepare`. Building
    blocks that return plain example lists: `relabeled`, `generated`, `ordinary` and `from_logs`; `mix`
    puts blocks together (a fix has 50 to 150 examples) and `describe` shows what a set teaches.
    `train_fix` continues `shared/live` (or another start) with `init_adapter`; `check` runs a fix on its
    type's test calls and on ordinary calls (or takes its stored results, for the obvious fixes) and
    pairs every call with the live model's stored result; `side_by_side` puts the live model and several
    fixes in one table. The verdict judges "fixed" by the failure type's own
    causes before and after, with a paired 90% interval; the dollar changes are reported next to it.
    `post` sends it to the room view with the recipe `fix:<failure>|<sources>`.
  - `bankdesk.mock_policy`: the scripted agents behind dev mode, so that `base`, adapters and `claude`
    behave differently and the notebooks show meaningful numbers without a GPU.
- `content/notebooks/`: `00_start_here`, `01_the_labels`, `02_the_break_and_the_fix`,
  `03_the_room_and_production`. Notebooks held back
  until `./workshop release-notebooks` would go to `content/held/notebooks/`, optional ones to
  `content/extras/`; there are none now. `content/build_notebooks.py` writes all of them; never edit the
  `.ipynb` files.
- Prediction questions the notebooks use: `lookalike-served-copy`, `lookalike-served-relabel`,
  `patch-breaks-narrow`, `patch-breaks-mixed`, `code-check-fixes-it`, `refusal-completed-of-30`,
  `refusal-what-to-add`, `rl-retries`, `ship-fix` and `ship-fix-why` (notebook 02), and `capstone-rung`,
  `capstone-fix`, `capstone-test` (notebook 03; rungs are taken from loose words, text answers keep 64 characters). Leaderboard recipes the notebooks post:
  `run1-copy`, `run1-relabel`, `refusal` and `run2-narrow`, `run2-mixed` (each with both arms' numbers; every post
  after run 1 carries `arm_relabel`, so the room splits by arm).
- `content/data/`: the logged calls (`logs.jsonl`, `logs_habits.jsonl`), generated by
  `python -m bankdesk.make_data`, the caller wordings, the shipped baselines, and `cached/`: the stored
  results of the notebooks (small: the first 30 locked calls per condition, a few calls that show why a fix holds
  or not, summary tables of the full locked sets over every stored seed and trial, including the training-data
  runs E9 and E10, the levers without training, cost per call), `models.json` and `training.json`. All of it is
  synthetic.

## Hub

- JupyterHub 6.2 with configurable-http-proxy 5.4 (Node 22+) and `WorkshopAuthenticator`: the first
  login with a new `NN-name` sets that user's password; later logins need it.
- Spawner: SystemdSpawner, one Unix user per person, `mem_limit` 3G, `cpu_limit` 2, and systemd
  properties `IPAddressDeny=169.254.169.254/32 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16` and
  `IPAddressAllow=127.0.0.0/8`, so notebooks reach the API on localhost but not the instance metadata
  service or the GPU machines. `SPAWNER=simple` runs every notebook as the hub's own user, root (containers).
- `pre_spawn_hook`: creates the Unix user if missing, copies `/opt/workshop/content/current/` into the
  home folder on first start, gets the user token from `POST /admin/users` and sets the environment.
- The API is registered as an external JupyterHub service named `workshop` at
  `http://127.0.0.1:8090`, so `https://<hub>/services/workshop/leaderboard` works.
