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
| `bootstrap/image/` | Optional prepared images with the install already done: the pod image (`build.sh`), the worker AMI (`bake-ami.sh`), and the S3 copy for machines without ECR access (`fast-pull.sh`, `public-access.sh`). See "Prepared images". |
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
| Prepared images | Optional. A worker AMI needs a subnet with outbound internet for the bake. A pod image needs an ECR repository (`build.sh` creates it) that every cluster using it may pull from: attendees' clusters in other AWS accounts need a repository policy that allows their accounts. | nothing: `start.sh` falls back to the standard image |

## Commands

| Command | What it does |
|---|---|
| `./workshop init [--region R] [--force]` | Writes `workshop.env` with new random `ADMIN_TOKEN` and `WORKER_TOKEN` (`--force` replaces an existing one). Edit sizes after. |
| `./workshop preflight` | Read-only checks; exits 1 on any FAIL. |
| `./workshop deploy [--wait-workers [N]]` | Creates or updates everything: bucket, a new release, the main stack. Prints the URLs. `--wait-workers` then waits until N workers (default `WORKER_COUNT`) are healthy. |
| `./workshop status` | Stacks, URLs, worker instances, and the API's view (workers registered and healthy, queue, Claude). Exits 1 when fewer healthy workers are registered than `WORKER_COUNT`, and names the instances that have not registered. |
| `./workshop scale N` | Sets the number of GPU workers (0-200) and writes `WORKER_COUNT=N` to `workshop.env`. It changes the Auto Scaling group directly, within the ceiling the stack was deployed with: a stack deployed before the ceiling went from 60 to 200 needs one `./workshop deploy` before it can scale past 60. |
| `./workshop smoke [--quick]` | On the hub: mints test user `99-smoke`, trains a tiny adapter, chats with base, the adapter and Claude, and checks that every model the notebooks run is published (`shared/live`, `shared/e10-r-s2`, `shared/e10-rh-s2`: FAIL until `prepare` has run). PASS/FAIL per step. `--quick` skips training. |
| `./workshop upload-adapters DIR` | Checks the organisers' adapter archives in DIR against `src/workshop_hub/event_adapters.sha256` and uploads them to `s3://<bucket>/releases/adapters/`; a wrong sum is refused and nothing is uploaded. The archives never go into git. |
| `./workshop prepare [--adapters SRC] [--preload-timeout S]` | Before doors: publishes the organisers' adapters from their archives (each sha256 checked), trains the live model, checks every model the notebooks run, and waits until every healthy GPU holds the preloaded shared adapters (FAIL after S seconds, default 600, naming each GPU still missing one; see "The day before"). A rerun republishes the same archives, which changes nothing on the GPUs, and reuses the trained live model. |
| `./workshop release-notebooks` | Publishes held-back notebooks into the live content; attendees then run `ws.update_notebooks()`. None are held back at present (it says so and exits 1). Safe to run twice. |
| `./workshop content` | Uploads the current `content/` folder as a new release and switches the hub's content to it. Held-back notebooks (none at present) stay held back unless already released. The event's results from `prepare` carry over. |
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
./workshop smoke                           # every step PASS except notebook-models, which waits for prepare
```

Then log in through the hub URL as a test attendee (`99-test`), open a notebook and run it.
Open a terminal in JupyterLab and check that `curl -m 3 http://169.254.169.254/` fails (the
metadata service is blocked). Note how long the workers take to become healthy.

Optional, for faster workers: bake a worker AMI (`bootstrap/image/bake-ami.sh`, see "Prepared images"),
put its `WORKER_AMI_ID=ami-...` into `workshop.env` and deploy again. A stack that is already running
uses it only for new workers: `./workshop scale 0`, then `./workshop scale N`. How fast workers from the
AMI become healthy has not been measured yet: note it here.

Leave it up or `./workshop destroy` (keep the bucket) until the day before.

### The day before

```bash
# first set WORKER_COUNT in workshop.env to the number you plan for; the quota must cover it
./workshop preflight
./workshop deploy --wait-workers           # same command creates or updates; waits for every worker
./workshop upload-adapters ~/event_adapters   # the organisers' adapter archives, checked, to s3://<bucket>/releases/adapters/
./workshop prepare                         # publishes them, trains the live model, checks every model the notebooks run
./workshop smoke                           # end to end; its last check names any notebook model that is missing
```

The notebooks run three organiser adapters. Two come from files, because the breaks notebook 02 shows belong to
those exact weights (training again with the same seed on another GPU does not reproduce them): `shared/e10-r-s2`
(R) and `shared/e10-rh-s2` (RH), with `shared/e10-r-s1` and `shared/e10-rh-s1` published too when their archives
are there. `src/workshop_hub/event_adapters.json` names them and `src/workshop_hub/event_adapters.sha256` holds the
sha256 of each archive (a tar.gz of `adapter_config.json` and `adapter_model.safetensors`, about 122 MB). The
archives are never in git: `./workshop upload-adapters DIR` checks every archive in DIR against those sums, refuses
any that does not match, and uploads the rest to `s3://<bucket>/releases/adapters/` (under `releases/`, the one prefix the hub may read).

`prepare` must finish before attendees log in. In order, it:
1. copies each archive from `s3://<bucket>/releases/adapters/` (or `--adapters SRC`: another prefix, or a folder on the
   hub), checks its sha256, and publishes it as `shared/<name>`, replacing an adapter of that name. A missing
   required archive or a wrong sum publishes nothing and exits 1.
2. trains the **live model** (copy the logged calls: 300 turns, mistakes included, seed 0) and publishes it as
   `shared/live`.
3. checks that `shared/live`, `shared/e10-r-s2` and `shared/e10-rh-s2` are listed and answer.
4. waits until every healthy GPU holds the preloaded shared adapters (`PRELOAD_ADAPTERS`, below), printing the
   GPUs still missing one every 30 seconds. Until then the first evaluations would crowd onto the few GPUs that
   have them. After 10 minutes (`--preload-timeout S` to change it) it prints FAIL with each GPU and what it
   lacks, and exits 1: look at that GPU with `./workshop logs worker <id>`, then run `prepare` again.

It should take about 10 minutes, an estimate: the live model is one 300-example run, which took 236 s on an
RTX PRO 4500 (28 November). Step 4 has 150 GPUs fetch three adapters (about 55 GB from the hub): 40 s with 150
simulated workers (28 November), plus the time each real GPU takes to load them. The
notebooks make no live call to Claude, so there is no Claude cache to warm. Run it again after any change to the
archives or the logs.

Publishing the same archive again (running `prepare` twice) changes nothing: the GPUs keep the copy they hold and
download nothing. **Do not publish a changed archive under a name in use during the event** (`shared/live`, the
`shared/e10-*` adapters, or any other `shared/` name attendees run): every GPU drops the old copy and loads the new
one, and a GPU that is downloading the old copy at that moment keeps serving it, so two GPUs can answer for the
same name with different weights. A run whose starting model changed while it waited also fails with "the starting
adapter ... changed after this run was queued". If one must change, publish it under a new name and point
`content/data/cached/models.json` at it (`./workshop content`).

**A timed rehearsal.** Tables 80 to 99 are kept for rehearsals: the room view, the room's prediction counts and
notebook 03 leave them out, so a rehearsal against the event's API never reaches the live room (attendees use tables
01 to 79). `.venv/bin/python dev/rehearse_room.py --users 40 --api <API URL> --admin-token-env
ADMIN_TOKEN` mints 40 attendees (tables of four, from table 81), runs the four notebooks for each in parallel with a
pause at every text cell (`--read-s`, default 20 s) and the "Your turn" cells filled in, and writes every cell's
time, every training job's queue wait, the room's posts and whether the hour fits in 60 minutes at the median and
the 90th percentile attendee (`rehearsal/<time>/summary.json`). It works against a single-machine stack with a
small `--users`; `--laptop` checks the runner itself with no service at all.

**The models, runs and stored results of the notebooks.** They need:
1. three adapters, published by `prepare` under the ids in `content/data/cached/models.json`: `shared/live`,
   `shared/e10-r-s2` (R: the final run's seed 2 on relabelled logs) and `shared/e10-rh-s2` (RH: seed 2 with habit
   callers). A missing one is played by a scripted stand-in and every cell says so;
2. `content/data/cached/training.json`: the attendees' runs and who trains them. `capacity` is `everyone` (each
   person trains; use it when there are at least about 0.8 GPUs per person) or `one per table` (everyone at a table
   submits the same examples and settings, so the service trains each run once per table and every tablemate gets
   the adapter). Run 1 trains copy or relabel at 500 examples, half the room each way; run 2 is a list of arms
   (data kind, examples, minutes, start). The notebooks print the sizes and minutes. A changed size trains a new
   adapter (the size is in its name). `WORKSHOP_CAPACITY=...` overrides the capacity for one session, for checking
   both paths;
3. the stored results in `content/data/cached/`, written from the organisers' simulation runs by
   `.venv/bin/python -m bankdesk.make_cached --runs <runs folder>` (every file names its source and date);
4. the ladder's later rungs, `content/data/cached/e16.json` to `e21.json` (weights by RL, a bigger model, a
   workflow, a prompt line, a frontier model as the labeller, RL from RH), one small file each. The notebooks show
   each when its file is there and say "pending" until then; notebook 00 opens with E21. Write them from their call
   files with `.venv/bin/python -m bankdesk.make_rungs e16 e17 e18 e19 e20 e21 --runs <runs folder>` (all six are
   in). Check a file:
   `.venv/bin/python -c 'from bankdesk import audit; print(audit.check_to_come("e16.json"))'` prints `[]` when it
   follows the format (in the docstring of `check_to_come`).

Then `./workshop content`. The notebooks read `models.json` from the published content first, so a later fix of
it reaches everyone at once.

**Per-table runs.** When the notebooks train one run per table (fewer GPUs than tables), train every
table's run before doors, after `prepare`: then each table gets its run at once from the training cache
instead of queueing (38 tables of 7-minute runs on 12 GPUs take about 22 minutes, better spent before the
session than in it):

```bash
./workshop shell
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; BANKDESK_DATA=/opt/workshop/content/current/data \
  /opt/workshop/hub-venv/bin/python -m bankdesk.pretrain_tables --tables 1-40'
```

It trains every run in `training.json` (run 1, and each table's run 2 patch, by table number) for every
table, exactly as a member's notebook would, trains the tables in parallel and ends with one `PASS table NN`
line per table and run (it comes back from the cache). It refuses unless the published `training.json` says
`capacity: one per table` (otherwise nobody's notebook asks for these runs): set it and publish the content
first, or pass `--force`; `--run "run 1"` trains one run only. Run it again after
an interruption: it picks up what is trained or training. Do not republish `shared/live` afterwards (runs
that continue it would train again).

Print the hub URL and the login rule (table number, 01 to 79, and first name, e.g. `07-maria`) on a card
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
| | Notebook 00, start here (about 5 min): the playbook, starts run 1, the ladder, the ledger call, scoring the right thing | Watch the jobs (`./workshop admin`): one run 1 per person (or per table). |
| | Notebook 01, the labels (about 12 min): the labeller, a prediction, run 1 read and posted, the room, the prompt rung | Leaderboard posts `run1-copy`, `run1-relabel`; predictions `lookalike-served-copy`, `lookalike-served-relabel`. At minute 19, tell late tables to move on: run 1's result cell stops waiting after 9 minutes and shows the organisers' stored result of the same recipe, labelled. |
| | Notebook 02, the break and the fix (about 20 min): run 2 started (narrow for even tables, mixed for odd), the break, the refusal contest, one failure on four rungs, ship or not | Posts `refusal` (the text in the notes) and `run2-narrow`, `run2-mixed`; predictions `patch-breaks-narrow`, `patch-breaks-mixed`, `code-check-fixes-it`, `refusal-completed-of-30`, `refusal-what-to-add`, `rl-retries`, `ship-fix`, `ship-fix-why`. At minute 39, tell late tables to move on: run 2's result cell stops waiting after 7 minutes and shows the stored result of the same patch. |
| | Notebook 03, the room, your turn and how much room (about 8 min): the room's refusal texts and run 2 decisions, one failure nobody fixed (rung, fix, test), the ladder as measured, the traffic decision, how much room | Predictions `capstone-rung`, `capstone-fix`, `capstone-test` (the capstone cell lists every table's answers). The speaker projects notebook 03's room cells. |
| | Close | `./workshop export` after the room empties. |

The speaker sets the times; the notebooks are paced for about 5, 12, 20 and 8 minutes. The two waits keep the room
together: a late table never blocks on its run (`WORKSHOP_LATE=1` in a kernel takes the late path at once, for
rehearsing it; `dev/rehearse_room.py --late odd` rehearses half the room late).

**The room view** is `<hub URL>/services/workshop/leaderboard`. Add `?by=keep`, `?by=labels`,
`?by=rules` or `?by=size` to group attendees' design results by one choice (default: by design). A table's
score is its best member's result.

**GPUs for the attendees' runs.** Run 1 starts in notebook 00 (one adapter of 500 examples: 7 minutes on the event
GPU, measured) and run 2 at the top of notebook 02 (the table's patch for R: mixed 6 minutes, measured; narrow about
3, an estimate), as set in `training.json`. One training run fits on a GPU at a time. With `capacity: everyone` each person draws their own
examples and seed, so no two runs are the same; with `one per table` a table's runs are identical and the training
cache trains each once. The service
takes one run per person at a time; the notebooks wait for a person's other run, pick up a run already queued or
training (a rerun, or the next notebook), and never submit it twice. With fewer GPUs than people the runs queue
and the notebooks still work; a run that is not ready when it is needed is played by the organisers' model of the
same recipe, the cell says so, and nothing is posted to the room for it.
The queue is fair: everyone's first run goes before anyone's second, and nobody holds more than one run at
a time. A waiting run shows its place and about how long until it starts ("position 7 in the queue, starts in
about 4 min"), and the notebook's queue line says how long a run started now would wait. With a full room on
few GPUs the wait is the arithmetic: runs ahead ÷ GPUs × run length (150 first runs of 7 minutes on 12 GPUs:
the last starts after about 80 minutes; on 40 GPUs after about 25). So with fewer GPUs than people, set
`capacity: one per table`, publish the content, and train each table's runs before doors with
`python -m bankdesk.pretrain_tables --tables 1-40` (every run, each table's own patch); the training cache then
returns a table's run in seconds.

**Calls per run.** The live comparisons run the first 30 calls of the locked ordinary set (or a lever's
development set: the 50 development calls, the 30 misheard-number card calls), whatever `EVENT_CALLS` says:
the stored results they are compared with hold those same calls.

**Held-back notebooks.** None now: `./workshop release-notebooks` changes nothing; it says "Nothing is held back"
and exits with status 1.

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

If you used prepared images: `bootstrap/image/public-access.sh off` if the bucket was made public,
then delete what `destroy --all` does not know about: the images in the ECR repository, the baked AMI
(`aws ec2 deregister-image`) and its EBS snapshot, and the image tar and model copy in the S3 bucket.

## Changing sizes

Edit `workshop.env` and run `./workshop deploy`:

| Setting | Effect |
|---|---|
| `WORKER_COUNT` | Same as `./workshop scale N`. |
| `WORKER_INSTANCE_TYPE`, `WORKER_AMI_ID`, `WORKER_VOLUME_GB`, `VLLM_GPU_FRACTION` | New launch template. Workers already running keep the old one; to replace them, `scale 0`, wait until `status` lists no workers, then `scale N`. |
| `WORKER_SUBNET_IDS`, `AZS`, `CAPACITY_RESERVATION_ID` | Where new workers launch. |
| `HUB_INSTANCE_TYPE`, `HUB_VOLUME_GB` | CloudFormation stops and starts the hub (type), or replaces it (volume), which loses everything on it, including `prepare`'s results. Do it only before `prepare`. See "Hub size" below. |
| `EVENT_CALLS` | Calls per test set the API reports in `ws.status()` (50 on the hub). Notebooks 01 and 02 do not use it: they run a fixed 30 calls. |
| `PRELOAD_ADAPTERS` | The shared adapters every attendee evaluates, kept loaded on every GPU (default `shared/live,shared/e10-r-s2,shared/e10-rh-s2`; names not published are ignored). Each worker loads them as soon as they are published by `prepare`, which waits until every healthy GPU has them. Each is about 120 MB: 150 workers fetch about 18 GB per adapter from the hub (all three took 40 s with 150 simulated workers). Other shared adapters spread to more GPUs by themselves when they get busy. To change the list, edit `/etc/workshop/hub.env` and restart the API, before `prepare`. |
| `BEDROCK_MODEL_ID`, `BASE_MODEL`, `CLAUDE_THINKING` | Used by new workers and at the hub's first boot only. On a running hub, edit `/etc/workshop/hub.env` (`./workshop shell`) and run `sudo systemctl restart workshop-api jupyterhub`. |
| `AWS_REGION`, `EVENT` | A separate deployment; the old one keeps running until you destroy it. |

The hub keeps the release it booted with; `deploy` never reinstalls it. `update-hub` does.

### Measured speeds

On the event GPU (one NVIDIA RTX PRO 4500 Blackwell, as in g7.4xlarge):

| What | Time |
|---|---|
| A 100-example run continued from a fine-tuned adapter | about 80 s, one run per GPU at a time |
| An attendee's runs (run 1: one adapter; run 2: one patch) | sizes and minutes in `content/data/cached/training.json`, from the sizing run |
| `./workshop prepare` (publish the organisers' adapters, train the live model, check the notebooks' models) | about 10 minutes |
| Evaluation | 40 people at once on one GPU: 7.7 simulated calls per second, no errors |
| A new model ready to use | under a second after training, on the GPU that trained it |

Callers' waits are timed on each model's own speed, not on how crowded its GPU is.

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

The base model is Apache-2.0. Software: vLLM 0.34, PyTorch 2.14 with CUDA 13.0, Hugging Face TRL 1.19 and
PEFT 0.22, JupyterHub 6.2, JupyterLab 4.6.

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
use it only with people you know. Copy the adapter archives to `/opt/workshop/adapters/` on the machine (prepare
checks each sha256), run `prepare` before anyone opens notebook 01, then `smoke`:

```bash
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops prepare --adapters /opt/workshop/adapters'
sudo bash -c 'set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops smoke'
```

## HyperPod mode

For events where each attendee has their own Kubernetes cluster with one GPU node, for example a
SageMaker HyperPod cluster on EKS with a SageMaker Studio space next to it. One pod on the GPU
node runs single-machine mode (the API, vLLM and one worker). The notebooks run where `kubectl`
reaches the cluster, and reach the API through a port-forward.

**Status: run on the AWS dry-run event on 2026-12-01** (SageMaker HyperPod EKS, one ml.g7.2xlarge:
RTX PRO 4500 Blackwell 32 GB, driver 595.112; Code Editor on ml.t3.medium, 2 vCPUs and 3 GB).

The cluster must let pods reach the internet (GitHub, PyPI, Hugging Face, nodejs.org, an Ubuntu
mirror). In Code Editor's terminal, from the checkout (the event's Code Editor clones this repo when
it is created, so pull first):

```bash
cd ~/fine-tuning-workshop && git pull
bootstrap/hyperpod/start.sh 07-maria      # table number and first name
```

`start.sh` connects kubectl to the cluster if it is not connected yet, with the steps of AWS's "Verify Cluster Connection" page (EKS access
entry, kubeconfig, the patch that shows G7 GPUs to Kubernetes), starts the pod with this checkout's
commit, and runs `connect.sh`: the notebook environment (.venv, built while the pod installs), then it
waits for the pod, forwards http://127.0.0.1:8090 to the API in the pod and saves the token. Then open
`content/notebooks/00_start_here.ipynb` and choose the kernel `.venv` in the checkout. Run
`bootstrap/hyperpod/connect.sh 07-maria` again whenever notebooks cannot reach the API (the
port-forward stops with the pod).

**Coding agents.** `connect.sh` also installs Claude Code and OpenAI's Codex CLI for the attendee
(`bootstrap/hyperpod/agents.sh`: each vendor's installer, into `~/.local/bin`, about 15 seconds and
900 MB of the space's disk). Nobody is signed in: the attendee opens a new terminal, runs `claude` or
`codex` in the checkout and signs in with their own account. Both read `AGENTS.md` there, which tells
the agent how to check the setup, the common fixes, and not to delete the pod without asking. A failed
install is a warning (the space must reach claude.ai, downloads.claude.ai and chatgpt.com).
`INSTALL_AGENTS=none bootstrap/hyperpod/start.sh 07-maria` skips it; `claude` or `codex` in place of
`none` installs one.

The pod (`bootstrap/hyperpod/pod.sh`) runs single-machine mode, downloads the organisers' adapters
from the release `event-adapters-v1` and runs `prepare` (each archive checked against its sha256,
the live model trained, every model checked). Measured on the dry run: hub and API up 74 s after the
pod started, vLLM answering at 6.5 minutes, the six adapters downloaded in 18 s, ready at about 12
minutes. `kubectl logs -f workshop` shows the install.

**Prebuilt install (the default).** Before the installers run, the pod downloads the already-installed packages
and the base model from our public S3 bucket (`bootstrap/hyperpod/prefetch.sh`, step 0 of `pod.sh`). No
credentials and no AWS CLI are involved: the pod fetches `payload/<tag>/manifest.txt` and the gzip parts it lists
with `s5cmd` (pinned and checked by sha256 as in `fast-pull.sh`; without it the parts come by `curl` and the
model is left to the installer), at the same time as the model from `hf/`. It uses only what
`bootstrap/image/payload.lock` pins: nothing is unpacked unless `manifest.txt` hashes to the lock's
`PAYLOAD_MANIFEST_SHA256` and every part to its line in `manifest.txt`. The parts are unpacked over `/` and
deleted, the model is moved into place only when complete, and the installers that follow find their work done
and skip it. The pod log prints the measured seconds (`payload: downloaded in N s`, `verified`, `unpacked`,
`model: N GB in N s`); no GPU run has measured the whole start yet. Nothing is downloaded for what is
installed already (a pod from `WORKSHOP_IMAGE`; a model the installer would accept).

It is never worse than the standard install. If the bucket answers 403 or 404 (public access is off), cannot be
reached (it is tried for at most 10 seconds), a download fails, a hash differs, the disk is too small, or the
lock does not match this checkout's installers, the log gets one line saying why and "the standard install
follows", nothing is unpacked, and the pod installs everything as before. That is slower, not an error. A model
that cannot be fetched is left to the installer (Hugging Face). The one hard failure is `tar` failing after the
hashes matched: the pod stops in `Error` with a one-line cause, because the installers must not run on a
half-unpacked tree (`kubectl delete pod workshop`, then `start.sh` again). `PAYLOAD_PREFETCH=off` (an `env` entry
in `bootstrap/hyperpod/workshop-pod.yaml`, like `ADAPTERS_URL`) turns the whole step off.

Organiser's checklist:

1. Before the event: `bootstrap/image/public-access.sh on` (public read on the bucket; `status` shows it), and
   `curl -I https://fine-tuning-workshop-921432330840-usw2.s3.us-west-2.amazonaws.com/payload/<PAYLOAD_TAG>/manifest.txt`
   must say 200. Until then pods fall back to the standard install, with the cause in the log.
2. After the event: `bootstrap/image/public-access.sh off`.
3. After any change to the installers, `requirements.txt`, `pyproject.toml`, the Dockerfile or the adapter list
   (`bootstrap/image/payload-inputs.sh` prints the sha256 of exactly those files): publish again with
   `bootstrap/image/publish-payload.sh`, copy the `PAYLOAD_*` lines it prints into
   `bootstrap/image/payload.lock`, commit and push. Until then `prefetch.sh` sees a stale lock and the pod
   installs the standard way; `tests/infra/test_hyperpod.py` fails while the lock and the installers disagree.

**Starting from the prepared image.** `WORKSHOP_IMAGE=<ref> bootstrap/hyperpod/start.sh 07-maria`
starts the pod from an image that already holds the packages, the base model and the organisers'
adapter archives (`bootstrap/image/build.sh` prints the `WORKSHOP_IMAGE=` line; see "Prepared images").
The pod runs the same scripts, which find that work done and skip it. `prepare` still trains the live
model, so the pod is never ready at once. If the cluster cannot pull the image (`ErrImagePull`,
`ImagePullBackOff` or `InvalidImageName` within the first minute), `start.sh` says so, deletes the pod and
starts it from the standard image: the full install, about 12 minutes. A slow pull is left alone.
Without `WORKSHOP_IMAGE` nothing changes. The start-up time from the image has not been measured yet.

What this mode does not have:

- **A room.** Each pod has its own API, so the room view (`http://127.0.0.1:8090/leaderboard` after
  `connect.sh`), the predictions and the table comparisons show one person only.
- **Anything kept.** The adapters, the results and the installed software live in the pod. Deleting
  the pod loses them, and a new pod installs from scratch (from the prepared image, only what the
  image does not hold; the attendee's trained adapters and results are gone either way).
- **Claude, unless the pod can call Bedrock.** It is mocked by default; the manifest says how to
  turn the real one on.
- **A shared GPU.** The pod holds the node's only GPU, so nothing else on the cluster can use it
  while the pod runs.

| What you see | Likely cause | What to do |
|---|---|---|
| The pod stays `Pending` | Kubernetes sees no free GPU | `kubectl describe pod workshop`. "Insufficient nvidia.com/gpu": the NVIDIA device plugin does not cover this node type (`start.sh` adds the G7 types when no node shows a GPU), or another pod holds the GPU. |
| The log stops with `nvidia-smi not found` | The pod got no GPU | The same causes as above. |
| The log stops with "vLLM did not answer" | The driver is too old for the pinned CUDA, or the GPU is too small | `kubectl exec workshop -- tail -50 /opt/workshop/logs/vllm.log`. |
| `start.sh` says it "cannot pull" the image and starts from the standard image | The cluster cannot reach the ECR repository, or is not allowed to pull from it | Nothing, for this attendee: the pod installs as usual (about 12 minutes). For the next ones: the repository policy ("What AWS must provide"), or leave `WORKSHOP_IMAGE` unset. |
| The log says "the standard install follows" | The prebuilt install could not be used; the cause is in that line (HTTP 403 or 404: public access is off, see the checklist above; or a hash, disk or lock cause) | Nothing for this attendee: the pod installs as usual, slower. Fix the cause for the next ones. |
| The pod is in `Error` | The install failed | `kubectl logs workshop`, fix the cause, `kubectl delete pod workshop`, then `bootstrap/hyperpod/start.sh NN-name` again. |
| The kernel picker does not list `fine-tuning-workshop (.venv)` | The list is stale, or `connect.sh` did not finish | Select Kernel > Jupyter Kernel... > the refresh arrow; else run `connect.sh` again. Not conda: it lacks the workshop packages. |
| `git pull` says the branch has no upstream, or the checkout has no `bootstrap/hyperpod` | The event cloned an older version | `git fetch origin main && git checkout -B main FETCH_HEAD` |

## Prepared images

Optional. Each one does part of the install ahead of time, so a machine reaches the working state
sooner. The start-up scripts are the same with or without them: they skip what is already there.
Training is not affected: `prepare` still trains the live model on every machine.

**Pod image (HyperPod mode).** `bootstrap/image/build.sh` builds `bootstrap/image/Dockerfile` from
the same base image as `bootstrap/hyperpod/workshop-pod.yaml`, adding the worker environment (about
10 GB of wheels), the base model, the six organiser adapter archives (each checked against its sha256)
and the hub's system packages, Node.js, proxy and both Python environments. It holds no content and no
tokens. It pushes to a private ECR repository, which it creates if missing (`IMAGE_REGION`, default
`us-west-2`; `IMAGE_REPO`, default `fine-tuning-workshop`; tag: the first 12 characters of HEAD), and
prints `WORKSHOP_IMAGE=<registry>/<repo>@<digest>` as its last line: give that to `start.sh`.

```bash
bootstrap/image/build.sh                       # needs docker buildx and AWS credentials for the repository
BAKE_MODEL=0 bootstrap/image/build.sh          # leave a part out: BAKE_WORKER, BAKE_MODEL, BAKE_ADAPTERS, BAKE_HUB
PUSH=0 bootstrap/image/build.sh                # a local image only, no AWS call
```

The image is linux/amd64 only; on an ARM laptop the build runs under emulation and is slow. Build it
from a commit that is on GitHub: the pod still downloads this checkout's commit at start-up.

**Worker AMI (pool mode).** `bootstrap/image/bake-ami.sh` starts one GPU instance (`INSTANCE_TYPE`,
default g7.4xlarge) from the AWS Deep Learning Base AMI, runs `bootstrap/worker/install.sh --no-start`
at `WORKSHOP_REF` (default HEAD; it must be on GitHub), stops the instance, images it and terminates it:
about 10 to 20 minutes. The services are disabled and `worker.env` removed before the image is taken;
the stack's user data starts them with the event's settings.

```bash
AWS_REGION=us-west-2 SUBNET_ID=subnet-... bootstrap/image/bake-ami.sh    # last line: WORKER_AMI_ID=ami-...
DRY_RUN=1 AWS_REGION=us-west-2 SUBNET_ID=subnet-... bootstrap/image/bake-ami.sh   # print, call nothing
```

Put `WORKER_AMI_ID` into `workshop.env` ("A week before"). If the bake fails, the instance is left
stopped with its console log printed, and the script prints the command that terminates it.

**Image and model from S3 (`fast-pull.sh`).** For a fresh EC2 instance that runs the image itself
(`docker` or containerd): it pulls the model-free image (built with `BAKE_MODEL=0`) and copies the base
model from an S3 bucket into `/opt/workshop/hf` at the same time, which is faster than one large image
pull. Mount that directory into the container. `--public` fetches both anonymously (the image as a tar
in the bucket, checked against its `.sha256`) for people without an AWS account or ECR access; this
needs the bucket opened with `public-access.sh`. The script's header lists the instance settings that
make it fast (gp3 throughput, an S3 gateway endpoint, the instance role) and the bucket layout it
expects. Uploading the model and the image tar to the bucket is done by hand: no script in the repo
does it yet.

```bash
bootstrap/image/fast-pull.sh --dry-run              # print the commands, call nothing
sudo bootstrap/image/fast-pull.sh                   # ECR and private S3 (instance role)
sudo bootstrap/image/fast-pull.sh --public          # anonymous S3, while the bucket is public
```

**Opening the bucket (`public-access.sh`).** `bootstrap/image/public-access.sh on|off|status`
(`BUCKET`, `AWS_REGION`). `on` lets anyone read and list every object in the bucket, so keep nothing
else in it. Turn it `off` as soon as everyone has what they need, and at the latest after the event
("After"). If the account's own Block Public Access blocks public policies, `on` fails and the account
setting is left alone.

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
| `smoke` FAIL at `notebook-models` | `prepare` has not run, or an archive was missing | `./workshop upload-adapters DIR`, then `./workshop prepare`. |
| `prepare` FAIL at `preloads` | Some GPUs have not loaded a preloaded adapter after 10 minutes (it names each one and what it lacks) | `./workshop logs worker <id>` for each. Once fixed or replaced, `./workshop prepare` again: the same archives change nothing on the GPUs that hold them. Many GPUs still downloading: wait, or `--preload-timeout 1200`. |
