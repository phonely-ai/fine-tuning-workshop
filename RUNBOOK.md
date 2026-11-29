# Runbook

For whoever sets up and runs the workshop environment. Run every command from the repo root.
You need AWS CLI v2 and credentials for the account (`aws sts get-caller-identity` works).
`./workshop shell` and `./workshop admin` also need the
[Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html).
Every command says what it is doing; `./workshop help` lists them.

## What is where

```
attendee browser ──HTTPS──▶ CloudFront ──HTTP 8000──▶ hub machine (one EC2, e.g. m7i.8xlarge)
                                                       ├─ JupyterHub :8000   one JupyterLab per person
                                                       └─ workshop API :8090 queue, adapters, room view
                                                            ├─▶ Bedrock (Claude Haiku 5.5)
                                                            └─▶ GPU workers :8000 (Auto Scaling group, N machines)
```

| Path | What |
|---|---|
| `workshop` | The operator CLI (this runbook). Config in `workshop.env` (git-ignored, holds the two tokens). |
| `infra/base.yaml` | Stack `<EVENT>-base`: one private S3 bucket. `releases/` holds code tarballs, `exports/` holds results and boot logs. |
| `infra/workshop.yaml` | Stack `<EVENT>`: security groups, IAM roles, the hub machine with an Elastic IP, CloudFront, the GPU worker launch template and Auto Scaling group. |
| `bootstrap/hub/install.sh` | Sets up the hub machine (runs at first boot; `update-hub` and `content` run it again). |
| `bootstrap/worker/install.sh` | Sets up a GPU worker (runs at first boot). |
| `bootstrap/single.sh` | One GPU machine runs everything (pilots, dry runs, small groups). |
| `src/workshop_hub/` | JupyterHub config, the login rule, what happens before each JupyterLab starts, and the on-hub operator commands (`python -m workshop_hub.ops`). |

**Network.** Only CloudFront reaches the hub (port 8000, from the CloudFront origin-facing
prefix list). Only GPU workers reach the API (port 8090). Only the hub reaches the workers
(port 8000). No SSH anywhere: operators use SSM. Every instance requires IMDSv2.

**Who can do what.** The hub's IAM role can call Claude Haiku 5.5 on Bedrock and no other
model, read `releases/` and write `exports/` in the bucket, use SSM, and signal its own stack.
The workers' role can read `releases/` and use SSM. Both roles are denied Parameter Store.
Attendees never sign in to AWS. Each attendee's JupyterLab runs as its own Unix user
(`ws-<username>`), limited to 3 GB of memory and 2 CPUs, and cannot reach the instance
metadata service (so not the hub's AWS credentials) or any private address (so not the GPU
machines). Notebooks reach the API on localhost with a per-person token.

**Logging in.** The hub URL shows a login page. The username is the table number and first
name (`07-maria`). The first login with a new name sets its password; later logins must use
it. Admin: user `00-host`, password = `ADMIN_TOKEN` from `workshop.env`. Table 00 is kept for the
organisers: any other `00-` name is refused at login. Seats are not handed out in advance: each
person types their own table number and first name, as printed on the table card.

**Limits.** At most `MAX_USERS` names can enrol (default 300; first logins beyond it see "The
workshop is full", people already enrolled still get in, admins do not count). At most
`HUB_ACTIVE_SERVER_LIMIT` JupyterLabs run at once (default 300; the next person sees "server
limit reached" and can retry). Both live in `/etc/workshop/hub.env` on the hub; change them there
and run `sudo systemctl restart jupyterhub workshop-api`. GPU workers: 0 to 200 (`./workshop scale`).

**Admin dashboard.** Open it with `./workshop admin`: it forwards `http://127.0.0.1:8090` on your
computer to the API on the hub through SSM. Open `http://127.0.0.1:8090/admin` and log in with
`ADMIN_TOKEN`. Never put `ADMIN_TOKEN` in a URL: URLs end up in browser history, proxy logs and
screenshots.

## What AWS must provide

| Item | Value | Checked by |
|---|---|---|
| Account and region | One region with G7 (or your GPU type) and Claude Haiku 5.5 on Bedrock, e.g. `us-west-2`. The region must be in the CloudFront prefix-list mapping in `infra/workshop.yaml`. | `preflight` |
| Network | The default VPC is enough (public subnets, DNS hostnames on). Or set `VPC_ID`, `HUB_SUBNET_ID` (public) and `WORKER_SUBNET_IDS`. | `preflight` |
| GPU quota | *Running On-Demand G and VT instances* (`L-DB2E81BA`) ≥ workers × vCPUs, e.g. 40 × g7.4xlarge × 16 = 640 vCPUs; one GPU per person (150 workers) needs 150 × the type's vCPUs (`aws ec2 describe-instance-types --instance-types <type>`). | `preflight` |
| Hub quota | *Running On-Demand Standard instances* (`L-1216C47A`) ≥ 32 vCPUs (m7i.8xlarge). | `preflight` |
| GPU capacity | Optional: an On-Demand Capacity Reservation for the workers' type and AZ (`CAPACITY_RESERVATION_ID`). Without one, workers launch only if the AZs have free capacity. | `preflight` |
| Bedrock | Model access to Claude Haiku 5.5 in the region, and enough tokens per minute for the room. | `preflight` makes one real call |
| Other | 1 Elastic IP, 1 CloudFront distribution (a new account may need verification first). | the deploy |

## Commands

| Command | What it does |
|---|---|
| `./workshop init [--region R] [--force]` | Writes `workshop.env` with new random `ADMIN_TOKEN` and `WORKER_TOKEN` (`--force` replaces an existing one). Edit sizes after. |
| `./workshop preflight` | Read-only checks; exits 1 on any FAIL. |
| `./workshop deploy [--wait-workers [N]]` | Creates or updates everything: bucket, a new release, the main stack. Prints the URLs. `--wait-workers` then waits until N workers (default `WORKER_COUNT`) are healthy. |
| `./workshop status` | Stacks, URLs, worker instances, and the API's view (workers registered and healthy, queue, Claude). Exits 1 when fewer healthy workers are registered than `WORKER_COUNT`, and names the instances that have not registered. |
| `./workshop scale N` | Sets the number of GPU workers (0-200) and writes `WORKER_COUNT=N` to `workshop.env`. It changes the Auto Scaling group directly, within the ceiling the stack was deployed with: a stack deployed before the ceiling went from 60 to 200 needs one `./workshop deploy` before it can scale past 60. |
| `./workshop smoke [--quick]` | On the hub: mints test user `99-smoke`, trains a tiny adapter, chats with base, the adapter and Claude. PASS/FAIL per step. `--quick` skips training. |
| `./workshop prepare [--sizes 300] [--seeds 0,1,2]` | Before doors: trains the live model, the obvious fixes and the design space, scores them, publishes the results and warms Claude's cache (see "The day before"). Exits 1 without publishing results if any evaluation is missing. A rerun reuses what is already trained. |
| `./workshop release-notebooks` | Publishes the held-back notebook (`03_the_rule_changes`) into the live content. Attendees then run `ws.update_notebooks()`. Safe to run twice. |
| `./workshop content` | Uploads the current `content/` folder as a new release and switches the hub's content to it. Notebook 03 stays held back unless it was already released. The event's results from `prepare` carry over. |
| `./workshop update-hub` | Installs a new release of the code on the running hub. The API and JupyterHub restart (about a minute); running JupyterLabs keep running. |
| `./workshop reset-password 07-maria` | Clears one person's password; their next login sets a new one. |
| `./workshop logs [hub\|api\|boot\|worker <id>] [LINES]` | Recent logs through SSM. |
| `./workshop shell [worker <id>]` | A root-capable shell on the hub (or a worker) through SSM. |
| `./workshop admin [LOCAL_PORT]` | Opens the API's admin dashboard privately (SSM port forward to `http://127.0.0.1:8090/admin`). |
| `./workshop export [DIR]` | Writes result files to `s3://<bucket>/exports/<time>/` and to `DIR` (default `./exports`): leaderboard entries, jobs, the adapter list and every adapter archive, Claude usage totals, the room view page. Never the raw database, tokens, password hashes, uploaded training files or the Claude cache. |
| `./workshop release` | Uploads a release tarball (`deploy`, `content` and `update-hub` make their own). It never includes the settings file (`workshop.env`), other `*.env` files, `exports/`, `dev/.state/` or `.venv/`. |
| `./workshop destroy [--all] [--yes]` | Deletes the main stack (hub, CloudFront, workers). `--all` also empties and deletes the bucket. Asks you to type the event name (`--yes` skips that). |

## Timeline

### A week before

```bash
./workshop init --region us-west-2        # then edit workshop.env: WORKER_COUNT=2 to start
./workshop preflight                       # fix every FAIL; ask AWS for quota or Bedrock access if needed
./workshop deploy --wait-workers           # about 25 min for the stack, then 10-20 min for the workers
./workshop status                          # every wanted worker shows healthy
./workshop smoke                           # every step PASS
```

Then log in through the hub URL as a test attendee (`99-test`), open a notebook and run it.
Open a terminal in JupyterLab and check that `curl -m 3 http://169.254.169.254/` fails (the
metadata service is blocked). Note how long the workers take to become healthy.

Leave it up or `./workshop destroy` (keep the bucket) until the day before.

### The day before

```bash
# first set WORKER_COUNT in workshop.env to the number you plan for; the quota must cover it
./workshop preflight
./workshop deploy --wait-workers           # same command creates or updates; waits for every worker
./workshop smoke
./workshop prepare                         # the live model first, then the design space, baselines, Claude cache
```

`prepare` must finish before attendees log in. In order, it:
1. trains the **live model** (the copy-everything design: 300 logged agent turns, mistakes included,
   seed 0) and publishes it as `shared/live`. Every fix in notebook 02 continues from it.
2. scores the live model on every failure type's 30 test calls and on both test sets. Notebook 02
   needs these from its first cell.
3. trains round 1 of notebook 02: for each of the five failure types, the obvious fix (the logged calls
   of that failure, corrected with hindsight), continued from `shared/live` and published as
   `shared/obvious-<failure>`, then scores each on its failure's test calls and the standard calls.
   Attendees see these results at once instead of training them.
4. trains the eight curation designs with three training seeds each (24 runs; the live model is one
   of them and comes from the cache) and publishes each as `shared/<design>-300-s<seed>`. The three
   seeds let the room see how far two training runs of one design land apart.
5. scores Claude, the base model, approve-everything and every design on both test sets, checks that
   every evaluation completed, publishes the results, and sends the design-space table to the room view.
6. runs Claude's notebook-03 setups so their answers are cached for the room.

One design run takes about 4 minutes on one RTX PRO 4500, one run per GPU at a time. On 7 GPUs,
training takes about 20 minutes and scoring about 25 more: start `prepare` at least an hour before you
need it.
To split the work, run `./workshop prepare --seeds 0` (the live model, the obvious fixes and seed 0) first,
then `--seeds 1` and `--seeds 2`, one after another. Run it again after any change to the task, the logs or the designs.

If an evaluation is missing, or too many of a set's calls failed to run (more than 2 of 50 calls, or
more than 1 of 30), `prepare` names them, leaves the published results as they were and exits 1: fix
the cause and run it again.

Do not republish `shared/live` once attendees train from it: a run whose starting model changed
while it waited fails with "the starting adapter ... changed after this run was queued".

`prepare`'s last line says where its results come from: at the event it must say `real models`
(Claude on Bedrock and the GPU workers). The room view then shows the design table.

**Per-table runs.** When the notebooks train one run per table (fewer GPUs than tables), train every
table's run before doors, after `prepare`: then each table gets its run at once from the training cache
instead of queueing (38 tables of 7-minute runs on 12 GPUs take about 22 minutes, better spent before the
session than in it):

```bash
./workshop shell
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; BANKDESK_DATA=/opt/workshop/content/current/data \
  /opt/workshop/hub-venv/bin/python -m bankdesk.pretrain_tables --tables 1-40'
```

It builds each table's run exactly as a member's notebook does, trains the tables in parallel and ends
with one `PASS table NN` line per table (that table's run comes back from the cache). Run it again after
an interruption: it picks up what is trained or training. Do not republish `shared/live` afterwards (runs
that continue it would train again).

Print the hub URL and the login rule (table number and first name, e.g. `07-maria`) on a card
for each table. Put the room view URL on the projector machine.

### The morning of the event

```bash
./workshop status
./workshop smoke --quick
```

If the notebooks changed: `./workshop content`. If the hub's code changed (the API, the hub or
`bankdesk`): `./workshop update-hub`, before people log in (the services restart for about a minute).
Workers keep the code they booted with: after a worker change, run `./workshop deploy` and replace the
workers (see "Changing sizes").

### During the workshop

| Time | What | Organiser and room view |
|---|---|---|
| 6:30 | Talk, 10 min | |
| 6:40 | Hands-on 1, 15 min: notebooks 00 and 01 | Room view: the `most-dollars`, `most-accurate` and `best-design` predictions fill in. |
| 6:55 | Talk, 5 min: "your logs lie" | Room view: the **Design space** table, every design's dollars and requests carried out next to the room's `best-design` votes. |
| 7:00 | Hands-on 2, 35 min: notebook 02, fix one failure: find the failures, round 1 (the obvious fix, already trained), round 2 (their own fix, trained live) | Watch the queue (`./workshop admin`). Room view: the **Fixes** section and the fix predictions fill in. |
| 7:35 | Talk, 10 min: "what the room fixed and what it broke" | Room view: the fixes per failure type and the scatter (across: change on its own calls; up: change on ordinary calls). The red rings are fixes that carry out fewer than half the live model's requests, which dollars alone hide. Then "the bank changes a rule": run `./workshop release-notebooks`, and the room runs the last cell of notebook 02. |
| 7:45 | Hands-on 3, 20 min: notebook 03, the rule change | Room view: standard calls against calls after the rule change, and the votes on where each fix belongs. |
| 8:05 | Close | `./workshop export` after the room empties. |

**The room view** is `<hub URL>/services/workshop/leaderboard`. Add `?by=keep`, `?by=labels`,
`?by=rules` or `?by=size` to group attendees' design results by one choice (default: by design). A table's
score is its best member's result.

**GPUs for the fixes.** Round 1 of notebook 02 comes from `prepare`'s runs, so it needs no training.
In round 2 everyone trains for real: about 100 examples, continued from the live model, about 80
seconds per run, one run per GPU at a time. Each person's training set is drawn
with a seed of their own, so with 100 people a round is about 100 real runs: about 20 minutes on 7
GPUs, 11 on 14, 7 on 20. A second training run per person would not fit the session on 7 GPUs, so
going again is optional in the notebook ("go again if the queue is short"), and the notebook shows the
queue before each training cell. For everyone to go again in time, plan about 14 GPUs or more.
The queue is fair: everyone's first run goes before anyone's second, so going again never takes a GPU
from someone who has not trained yet, and nobody holds more than one run at a time. A waiting run
shows its place and about how long until it starts ("position 7 in the queue, starts in about 4 min"),
and the notebook's queue line says how long a run started now would wait. With a full room on few
GPUs the wait is simply the arithmetic: runs ahead ÷ GPUs × run length (150 first runs of 4 minutes
on 12 GPUs: the last one starts after about 50 minutes; on 40 GPUs after about 15).

**Calls per check.** Every notebook runs `EVENT_CALLS` calls per test set, the same for everyone (50
on the hub, shown in `ws.status()`). Checking a fix runs 30 calls of its failure type plus 50 ordinary
calls: about 2 minutes with 10 to 15 people per GPU. For faster checks, set `EVENT_CALLS=30` in
`/etc/workshop/hub.env` and run `sudo systemctl restart workshop-api`; the intervals get wider.

**If `release-notebooks` fails,** run it on the hub: `./workshop shell`, then
`sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops release'`.
To publish notebook 03 up front instead, before doors run `.venv/bin/python content/build_notebooks.py
--no-hold` and `./workshop content`, and ask the room to open notebook 03 only when the speaker says
so (`make notebooks` goes back to holding it).

- **More or fewer GPUs, at any time:** `./workshop scale N`. New workers take 10-20 min to
  boot and register; the queue keeps running meanwhile. Removing workers is immediate; a
  training run on a removed worker goes back to the front of the queue.
- **Someone forgot their password:** `./workshop reset-password 07-maria`, then they log in
  again with a new one.
- **Watch the room:** the admin dashboard (`./workshop admin`) and `./workshop status`.
- **Content fix mid-event:** `./workshop content`. People already working get it by running
  `import workshop; workshop.update_notebooks()`; their edited notebooks are kept.

### After

```bash
./workshop export                          # to S3 and ./exports/<time>/export.tar.gz; check it first
./workshop destroy --all                   # everything, including the bucket
```

If you reserved GPU capacity for the event, cancel the reservation: it bills until it ends or is
cancelled, used or not.

## Changing sizes

Edit `workshop.env` and run `./workshop deploy`:

| Setting | Effect |
|---|---|
| `WORKER_COUNT` | Same as `./workshop scale N`. |
| `WORKER_INSTANCE_TYPE`, `WORKER_AMI_ID`, `WORKER_VOLUME_GB`, `VLLM_GPU_FRACTION` | New launch template. Workers already running keep the old one; to replace them, `scale 0`, wait until `status` lists no workers, then `scale N`. |
| `WORKER_SUBNET_IDS`, `AZS`, `CAPACITY_RESERVATION_ID` | Where new workers launch. |
| `HUB_INSTANCE_TYPE`, `HUB_VOLUME_GB` | CloudFormation stops and starts the hub (type), or replaces it (volume), which loses everything on it, including `prepare`'s results. Do it only before `prepare`. See "Hub size" below. |
| `EVENT_CALLS` | Calls per test set in every notebook (50 on the hub). Edit `/etc/workshop/hub.env` and run `sudo systemctl restart workshop-api`; notebooks read it when their first cell runs. |
| `PRELOAD_ADAPTERS` | The shared adapters every attendee evaluates, kept loaded on every GPU (default `shared/live,shared/e10-r-s2,shared/e10-rh-s2`; names not published are ignored). Each worker loads them as soon as they are published by `prepare`. Each is about 120 MB: 150 workers fetch about 18 GB per adapter from the hub, in a few minutes. Other shared adapters spread to more GPUs by themselves when they get busy. To change the list, edit `/etc/workshop/hub.env` and restart the API, before `prepare`. |
| `BEDROCK_MODEL_ID`, `BASE_MODEL`, `CLAUDE_THINKING` | Used by new workers and at the hub's first boot only. On a running hub, edit `/etc/workshop/hub.env` (`./workshop shell`) and run `sudo systemctl restart workshop-api jupyterhub`. |
| `AWS_REGION`, `EVENT` | A separate deployment; the old one keeps running until you destroy it. |

The hub keeps the release it booted with; `deploy` never reinstalls it. `update-hub` does.

### Hub size

Keep **m7i.8xlarge** (32 vCPU, 128 GB) for up to about 200 people; for 250 to 300, m7i.12xlarge (192 GB)
for the memory. Measured on 29 November:

- **Memory.** A person's JupyterLab takes about 90 MB and each open notebook's kernel about 170 MB with
  the workshop loaded (the 3 GB limit is a ceiling, not a reservation): 0.3 to 0.6 GB a person, 45 to
  90 GB for 150. The API stayed under 0.8 GB with 150 people and 150 workers.
- **CPU.** A kernel running an evaluation uses about 1 ms of CPU per model turn, so 150 people evaluating
  at once use 2 to 4 cores; JupyterLab and the proxy about 1 more. The API is one process: its event loop
  uses one core whatever the instance size, plus up to about one more core of file threads while adapter
  archives move. A bigger instance gives more memory, not a faster API.
- **Disk.** Every finished run uploads its adapter archive (about 120 MB): about 37 GB over a session of
  300 runs, up to 18 GB within a few minutes when 150 GPUs finish together. gp3's default is 125 MB/s.
  Raise the hub volume to 500 MB/s and 6,000 IOPS before the event, live and without a restart (the
  template's volume settings replace the hub):
  `aws ec2 modify-volume --volume-id <hub root volume> --throughput 500 --iops 6000`.

## Base model

The event's base model is `Qwen/Qwen3-4B-Instruct-2507`, trained on 300 examples per run.
`Qwen/Qwen3-1.7B` also works, trained on 1,000 examples per run: set `BASE_MODEL` before the deploy.
Everything else follows it: the training-set size (`STANDARD_SIZES` in `src/bankdesk/recipes.py`) and
the GPU settings (`bootstrap/worker/model-defaults`: vLLM's share of GPU memory, the chat-template
setting and runs per GPU). A setting in `/etc/workshop/worker.env` overrides its default.

## Single-machine mode

One GPU machine runs JupyterHub, the API and one worker over localhost. For pilots, dry runs
and groups of up to a few tables. On an Ubuntu 24.04 GPU machine (for example an EC2 GPU instance
from the Deep Learning AMI) with this repo copied to it:

```bash
sudo bootstrap/single.sh                   # with systemd (EC2, VMs): one Unix user per person
sudo bootstrap/single.sh --no-systemd      # containers: processes under nohup; every notebook runs as root
```

By default JupyterHub (port 8888), the API (8090) and vLLM (8000) all listen on 127.0.0.1 only.
Reach the hub from your laptop through an SSH tunnel:

```bash
ssh -L 8888:127.0.0.1:8888 <user>@<gpu machine>
# then open http://127.0.0.1:8888/
```

`--public` makes JupyterHub listen on every interface, over plain HTTP. Use it only on a network
you trust; the API and vLLM stay on 127.0.0.1. Claude uses Bedrock if AWS credentials work on
the machine, otherwise a mock (set `CLAUDE_BACKEND=bedrock` and credentials for the real one).
In `--no-systemd` mode every notebook runs as root and attendees are not isolated from each other:
use it only with people you know. Check it end to end, then run `prepare` before anyone opens
notebook 02:

```bash
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops smoke'
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops prepare'
```

## Troubleshooting

| What you see | Likely cause | What to do |
|---|---|---|
| `deploy` fails at `HubInstance` with "Received FAILURE signal" | The hub install failed | Read the boot log: `aws s3 cp s3://<bucket>/exports/boot/hub-<instance>.log -`. Fix, `./workshop destroy`, `./workshop deploy`. |
| `deploy` fails at `HubInstance` after 45 min with no signal | The first boot hung (often no internet from the subnet) | Check the hub subnet routes to an internet gateway (`preflight`). |
| `deploy` fails at `Distribution`: "your account must be verified" | CloudFront is not enabled for a new account | Ask AWS support to verify the account, then deploy again. |
| `deploy` fails at `HubEip`: address limit | The account reached its Elastic IP quota (5 by default) | Release unused ones or ask for more. |
| A stack in `ROLLBACK_COMPLETE` | A failed first create | `./workshop destroy`, then `./workshop deploy`. |
| `status` shows fewer workers registered than launched | Workers still booting (10-20 min), or a worker's install failed | `./workshop logs worker <id>`. |
| `status`: worker instances fewer than wanted | No capacity or no quota | `aws autoscaling describe-scaling-activities --auto-scaling-group-name <group>` says which (`InsufficientInstanceCapacity` or `VcpuLimitExceeded`). Add subnets in other AZs, use a capacity reservation, or ask for quota. |
| Login page says "Wrong password" | Someone else took that name, a typo, or a forgotten password | Someone else's name: pick another (`07-mariab`). Their own name: `./workshop reset-password 07-maria`. |
| "Your server is starting" never finishes, or a spawn error | The API is down, or the hub is overloaded | `./workshop logs hub`. The spawn error names the cause ("The workshop service ... is not answering"). |
| The hub URL returns 502 or 504 | JupyterHub is down | `./workshop logs hub`; `./workshop shell`, then `sudo systemctl restart jupyterhub`. |
| Notebooks get 503 "no GPU is available right now" | No healthy worker | `./workshop status`; `./workshop scale N`. |
| Everything slows down; the admin page's "Event-loop lag p95" tile is red (above 100 ms) | The API (one process, so one CPU core) is at its limit: requests wait their turn but nothing fails | Fewer evaluations at once helps (fewer people, or `concurrency=8`, the default, rather than 16). The API's log has one `"event": "requests"` line a minute with counts and latencies per kind of request. |
| `./workshop scale 150` fails: "above max value 60" | The stack was deployed before the 200-worker ceiling | `./workshop deploy` once (keeps the hub), then scale. |
| Claude calls fail with 429 | Bedrock throughput, or the API's concurrency limit | Lower load, or raise the Bedrock quota (AWS) or `CLAUDE_MAX_CONCURRENCY` in `/etc/workshop/hub.env`. |
| The page loads but cells never run | The browser cannot open a WebSocket | Try another network or browser; some corporate proxies block WebSockets. |
| `smoke` FAIL at `train` | A worker cannot train | `./workshop logs worker <id>`; the job's error is in the smoke output. |
