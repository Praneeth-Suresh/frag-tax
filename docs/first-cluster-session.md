# The first cluster session

A fixed order of steps for the first time frag-tax runs on a GPU cluster. Each step is a **test with
a pass or fail result**; if one fails, stop and read its table below. The commands are the same on
every cluster because everything site-specific is in the [cluster profile](running-on-slurm.md#the-cluster-profile).

!!! warning "Every output on this page is an example"
    This page was written without access to a GPU or to Slurm. The outputs shown use placeholder
    values (`example-account`, `NN`, `<...>`) and show the *shape* of a good run. What a real run
    prints, and every cluster-specific detail, can only be confirmed on the cluster.

| step | where | command | takes |
|---|---|---|---|
| 0 | laptop or login node | write `cluster/profile.local.yaml` | 10 min |
| 1 | login node, no GPU | `frag-tax preflight` | seconds |
| 2 | login node, internet | `frag-tax prefetch` | minutes |
| 3 | compute node, 1 GPU | `frag-tax submit env-check` | about 1 min |
| 4 | compute node, 1 GPU | `frag-tax submit microbench` | about 10 min |
| 5 | compute node, 1 GPU | `frag-tax submit hf_train ... --set run.steps=20` | about 30 min |
| 6 | laptop | `rsync`, then `frag-tax verify-traces` | minutes |

Steps 4 and 5 are **documented here and in [validation on the cluster](validation-on-cluster.md);
they are not run by the environment test**. Do not start step 4 before step 3 passed, and step 5
before step 4 passed (see [when to stop](#stop-do-not-continue-when)). `ftax` is the same program as
`frag-tax`.

## Step 0: the profile

```bash
git clone https://github.com/Praneeth-Suresh/frag-tax && cd frag-tax
cp cluster/profile.example.yaml cluster/profile.local.yaml     # git-ignored: never committed
$EDITOR cluster/profile.local.yaml
```

Fill in what you know and leave the rest `null`: a blank is reported as unknown, a wrong value is
used. The commands to find the values are written next to each field in
[`profile.example.yaml`](https://github.com/Praneeth-Suresh/frag-tax/blob/main/cluster/profile.example.yaml)
(`sinfo -o '%P %G %l'`, `sacctmgr show assoc user=$USER format=account`, and so on).
Put no password, token or user name in it.

## Step 1: preflight on the login node

No GPU needed. Before the Python environment exists, use the plain-bash version; afterwards the
same checks run from Python:

```bash
bash scripts/preflight.sh --profile cluster/profile.local.yaml --model Qwen/Qwen2.5-0.5B
frag-tax preflight                  # the same checks, once frag-tax is installed
frag-tax preflight --create         # also create missing project, scratch, trace and cache directories
```

**Example** of a good result (the account, partition, paths and numbers are placeholders):

```text
PASS  profile: every fact the checks need is stated
PASS  slurm: sinfo and squeue respond (3 partitions)
PASS  account: 'example-account' is one of your accounts
PASS  partition:gpu: up; a100x4
PASS  gres: --gres=gpu:a100:1 is valid on 'gpu'
PASS  module:cuda/12.4: loads
PASS  venv: activates and runs python
PASS  dir:trace: /scratch/example/frag-tax-runs exists; 812.4 GiB free
PASS  python: Python 3.11.9
PASS  frag-tax: imports (0.1.0)
PASS  torch: imports (2.15.0)
PASS  cache:Qwen/Qwen2.5-0.5B: cached

SUMMARY: 24 PASS, 0 WARN, 0 FAIL
READY: no FAIL lines.
```

A `WARN` never stops the run but is worth reading; a `FAIL` means **not ready**. The exit status is
1 when there is any `FAIL`.

| line | meaning | what to do |
|---|---|---|
| `FAIL slurm` | `sinfo` or `squeue` did not answer | run on a login node; load the Slurm module if your site has one; if the controller is down, wait |
| `FAIL account` | the profile's account is not one you may use (the line lists yours) | set `slurm.account` to one of them |
| `WARN account` | `sacctmgr` is blocked or missing, so the account is unchecked | ask your administrators; the first job shows whether it works |
| `FAIL partition:NAME` | the partition is not in `sinfo` (the line lists the real ones) | fix `slurm.partitions[].name` |
| `FAIL gpu-type:NAME` | the GPU type is not one the partition offers (the line lists them) | fix `gpu_type`; for untyped GPUs use `gres_style: gpu_count` |
| `FAIL gpu-count:NAME` | the profile claims more GPUs per node than `sinfo` shows | fix `gpus_per_node` |
| `WARN time-limit:NAME` | the profile's `max_time` differs from `sinfo` | fix `max_time`, or a request may be rejected |
| `FAIL gres` | the GPU request string of the test job is not valid for the default partition | fix `gpu_type`, `gres_style` or `default_partition` |
| `FAIL module:NAME` | `module load NAME` failed (modules after it are not tried) | `module avail`; fix the name or the order |
| `FAIL venv` | no `bin/activate` at `venv_path`, or it does not run | create it (`uv sync`) or fix `venv_path` |
| `FAIL container`, `FAIL container-image` | the runtime is not on the PATH, or the image file does not exist | load the runtime's module; build or copy the image |
| `FAIL dir:NAME` | the path is a file, or cannot be created (no write access) | fix the path or the permissions |
| `WARN dir:NAME ... only N GiB free` | less than `paths.min_free_gb` free | free space or use another file system; traces are large |
| `FAIL python` | older than Python 3.11 | load a newer Python module |
| `FAIL frag-tax`, `FAIL torch` | the package does not import in this environment | `uv sync --extra gpu --extra solver`; activate the right environment first |
| `FAIL cache:MODEL` | compute nodes have no internet (or it is unknown) and the model is not cached | step 2 |
| `WARN profile` | facts the profile leaves unknown (they are listed) | fill them in; the checks that need them are skipped |

## Step 2: prefetch models (login node)

Needed when compute nodes have no internet, and harmless otherwise. `paths.cache_dir` becomes
`HF_HOME` in every job.

```bash
frag-tax prefetch --dry-run     # what would be downloaded, and how large
frag-tax prefetch               # download (skips what is cached)
frag-tax preflight              # the cache:... lines are now PASS
```

```text
model Qwen/Qwen2.5-0.5B: 6 files, 951.77 MiB  (used by hf_train.yaml, inference.yaml, lora_swap.yaml)
to download: 951.77 MiB into /scratch/example/hf
dry run: nothing downloaded
```

(Example values.) The workloads build their batches synthetically, so only models are needed today.

## Step 3: the one-minute environment test

```bash
frag-tax submit env-check --dry-run     # read the script first
frag-tax submit env-check
squeue --me                             # wait for it to finish
cat slurm-logs/ftax-envcheck-<jobid>.out
```

It asks for **one GPU for `time_limits.env_check`** (5 minutes by default; the test itself takes
about one). It does exactly this:

1. prints the Slurm environment (job id, node name, GPUs allocated) and `nvidia-smi`;
2. runs `check-env`, which writes `check-env.json` into the results directory;
3. allocates and frees tensors under three allocator settings (default, `expandable_segments:True`,
   `max_split_size_mb:128`), each in its own process, reading `memory_stats()`, recording the
   allocator history, writing a `.ftrace` trace, loading it back through the schema validation and
   replaying it through the simulator;
4. exits non-zero with a message that names the cause if anything is wrong.

Results are in `<paths.trace_dir>/results/env-check/<jobid>/`: `check-env.json`, `env-test.json`
(the whole report), one `setting-<name>.json` and one `envtest_<name>.ftrace` per setting. Without a
`trace_dir` in the profile they are under `results/env-check/<jobid>/` of the submit directory.

**Example** of the end of a good log (placeholders; `NN` is the number of recorded events):

```text
== nvidia-smi ==
<the nvidia-smi table: driver version, GPU model, memory>
== check-env ==
torch                    2.15.0
torch git commit         31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457
CUDA runtime (torch)     12.4
CUDA usable              yes
NVIDIA driver            <driver version>
GPU                      <GPU model> x1
GPU memory               <NN.N GiB>
Python                   3.11.9
...
pinned for the simulator: torch 2.15.0 (commit 31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457)
  - commit 31a77fc9c0a7 is the pinned commit
RESULT: MATCH
== environment test ==
== environment test ==
PyTorch vs pin: MATCH
default     ok     events=NN replay=ok simulator agrees
expandable  ok     events=NN replay=ok simulator agrees
max_split   ok     events=NN replay=ok simulator agrees

ENVIRONMENT TEST PASSED
```

What each good line means:

* `RESULT: MATCH` (or `MINOR MISMATCH`, see below): the node's PyTorch is the pinned one.
* `events=NN`: the allocator history was recorded and the written trace loaded back and validated.
* `replay=ok`: replaying that trace through the simulator reproduced every allocator event and
  every `memory_stats` reading of the real device. This is a first, small real-device comparison.
* `simulator agrees`: the reserved, allocated and active bytes after each of the script's 11
  operations equal the simulator's prediction. If this says `simulator DIFFERS in N value(s)` (and
  `replay=DIFFERS ...`), the test still passes, because the micro-benchmarks, not this test, are the
  check of the simulator; but **do not start step 5 before step 4 explains the difference**.
* `replay=error: ...` (with the note `the simulator could not replay a recorded trace`) means the
  simulator itself failed on the real trace. The test still passes because the device side worked,
  but this is a simulator bug: send `env-test.json` and the `.ftrace` directories, and treat it like
  `DIFFERS` (step 4 before step 5).
* the last line `ENVIRONMENT TEST PASSED`, and exit status 0.

### The `check-env` verdict

| `RESULT` | meaning | what to do |
|---|---|---|
| `MATCH` | the pinned commit, or the pinned release | continue |
| `MINOR MISMATCH` | the pinned minor version with another patch release, another commit, or a nightly build | continue only after reading the allocator diff: `python scripts/check_pin.py PYTORCH_CHECKOUT --diff` (see [bumping the pin](bumping-pytorch.md)); if no rule changed, say so in the report |
| `MISMATCH` | another minor or major version, no torch, or an unreadable version | **stop**: simulator results from this node must not be trusted until the simulator has been re-checked against that version |

### Every failure of the environment test

Each failure is one line `FAIL  <code> [setting]: <meaning>: <detail>` followed by `-> <what to
do>`, and the log ends with `ENVIRONMENT TEST FAILED (N problem(s))`. After any of them, **run
nothing else** and send the files listed [below](#what-to-send-back-when-a-step-fails) if you cannot
fix it.

| code | what it means | what to do |
|---|---|---|
| `no_torch` | PyTorch cannot be imported in the job | the job's environment lacks torch: check `software` in the profile (modules, venv or container) and that `preflight` shows `PASS torch` in the same environment |
| `cpu_only_torch` | this PyTorch has no CUDA support (`torch.version.cuda` is `None`) | install a CUDA build (`uv sync --extra gpu`), or load the cuda module before activating the environment |
| `no_gpu` | `torch.cuda.is_available()` is `False`; the line shows `CUDA_VISIBLE_DEVICES` | the job got no GPU: check `#SBATCH --gres` / `--gpus-per-node` in the script and `GPUs on node` in the log; an empty `CUDA_VISIBLE_DEVICES` means the request did not allocate one; a driver that is too old for torch's CUDA also lands here |
| `cuda_unusable` | torch lists a GPU but CUDA fails when it is used | the driver is older than torch's CUDA runtime, or the GPU is busy or faulty: compare `NVIDIA driver` and `CUDA runtime` in `check-env.json`, read `nvidia-smi`, try another node |
| `version_mismatch` | `check-env` returned `MISMATCH` | **stop**; follow [bumping the pin](bumping-pytorch.md) |
| `check_env_failed` | `check-env.json` is missing, unreadable or has no verdict | read the log above the failure for the Python error; fix the import problem it shows |
| `history_api_missing` | `torch.cuda.memory` lacks `_record_memory_history`, `_snapshot`, `_set_memory_metadata`, `_get_memory_metadata` or `memory_stats` | this PyTorch is too old or too new for the recorder; see [bumping the pin](bumping-pytorch.md) |
| `history_api_changed` | `_record_memory_history` lost an argument, rejected the recorder's call, or the snapshot no longer has the expected layout | send the log and `env-test.json`; the recorder needs an update for this PyTorch |
| `setting_not_applied` | `PYTORCH_CUDA_ALLOC_CONF` is not in effect in the process (the line shows what the allocator reports) | something overrides it (a wrapper script, a module that sets `PYTORCH_ALLOC_CONF`): remove it, or the settings cannot be compared |
| `exercise_failed` | allocating tensors failed, or the allocator's own byte counts contradict the script (a leak, bytes still reserved after `empty_cache`) | the GPU may be shared or out of memory (`nvidia-smi` in the log); on a repeat, send the files below |
| `trace_invalid` | the trace did not write, load or validate; the line says why (truncated file, schema version, ring buffer overflow, no events) | send the `.ftrace` directory and the log |
| `setting_crashed` | the child process of one setting died (its last stderr lines are in the message) | a CUDA crash or an out-of-memory kill: read the tail; try another node |

## Step 4: the micro-benchmarks (documented, not part of the environment test)

Only after step 3 passed with `MATCH` (or an explained `MINOR MISMATCH`).

```bash
frag-tax submit microbench --dry-run
frag-tax submit microbench
cat slurm-logs/ftax-microbench-<jobid>.out
```

Each case of [`predictions/`](validation-on-cluster.md#step-1-micro-benchmarks-10-minutes-1-gpu) is a
short allocation script whose result was **written down before any GPU run**. The log has one line
per case and ends `N/N cases pass`; the details are in `<trace_dir>/results/microbench/<jobid>/microbench-result.json`.

```text
PASS  small_rounding
PASS  best_fit_holes
...
NN/NN cases pass
```

(Example.) **Pass:** every case passes (exit status 0). **Any `FAIL`: stop**; the case name says
which rule differs from the simulator ([what to do](validation-on-cluster.md#step-1-micro-benchmarks-10-minutes-1-gpu)).

## Step 5: the first short workload (about 30 minutes, 1 GPU)

Only after step 4 passed.

```bash
frag-tax submit hf_train --config configs/hf_train.yaml --set run.steps=20 --set run.out_dir=results/validate/hf
# after the job finishes (relative paths go under paths.trace_dir):
frag-tax verify-traces <trace_dir>/results/validate/hf
frag-tax validate <trace_dir>/results/validate/hf/trace_rank0.ftrace
```

`validate` replays the trace and compares it with what the device did; the pass criterion and the
list of causes of a mismatch are in [validation on the cluster](validation-on-cluster.md#step-2-one-short-real-workload-30-minutes-1-gpu).
**Pass:** `OK: ... outputs and N checkpoints match`.

## Step 6: copy the results back and check they arrived intact

```bash
rsync -av --progress <user>@<login-host>:<trace_dir>/results/ ./cluster-results/
frag-tax verify-traces ./cluster-results            # add --manifest PATH for a sweep
```

`verify-traces` finds every `.ftrace` directory and checks that all four files exist, that the
`SHA256SUMS` written next to them still match (a truncated or half-copied file is named), and that
the trace loads and validates. `OK  <path>  (N events, checksums ok)` per trace and `N/N traces
intact` at the end are good; **any `FAIL` means copy that directory again** (`rsync` resumes). Exit
status 1 on any problem, and when it finds no trace at all. A trace from before checksums existed
shows `! no SHA256SUMS`: it can only be checked for schema.

On the cluster, `sha256sum -c SHA256SUMS` inside a trace directory does the same check.

## What to send back when a step fails

Send these (they contain no credentials, but look through them before sending):

1. the **log** of the failed job: `slurm-logs/<jobname>-<jobid>.out` **and** `.err`;
2. for the environment test: the **whole results directory** `<trace_dir>/results/env-check/<jobid>/`
   (`env-test.json`, `check-env.json`, `setting-*.json`, the `envtest_*.ftrace` directories);
   for the micro-benchmarks `microbench-result.json`; for a workload the `.ftrace` directory;
3. the output of `frag-tax preflight` (or `scripts/preflight.sh`) from the login node;
4. your `cluster/profile.local.yaml` with account, paths and host names replaced by placeholders;
5. `git rev-parse HEAD` of the checkout, and `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,NodeList,ReqTRES`.

## Stop: do not continue when

| if | then do not run | because |
|---|---|---|
| `frag-tax preflight` has any `FAIL` | anything that submits a job | the job would fail for a reason the login node can already show |
| `check-env` says `MISMATCH` | steps 4 and 5 and every sweep | the simulator models another PyTorch; its numbers mean nothing here until [it is re-checked](bumping-pytorch.md) |
| `check-env` says `MINOR MISMATCH` and the allocator diff shows a changed rule | steps 4 and 5 | the same, for that rule |
| the environment test ended with `ENVIRONMENT TEST FAILED` (any code) | steps 4 and 5 | the capture pipeline is not known to work on this node |
| the environment test says `simulator DIFFERS`, `replay=DIFFERS` or `replay=error` | step 5 | a rule differs from the device, or the simulator cannot replay it: find it with step 4 first |
| any micro-benchmark case disagrees with `predictions/` | step 5 and every sweep | the simulator is wrong about that rule; fix it (do **not** edit `predictions/` to match the hardware) |
| `frag-tax validate` reports a mismatch on a real trace | the sweep, and any report built from unvalidated traces | the replay does not reproduce the device |
| `frag-tax verify-traces` reports a `FAIL` or finds no traces | `validate`, `report`, or any analysis of those traces | the data is incomplete or corrupt |
