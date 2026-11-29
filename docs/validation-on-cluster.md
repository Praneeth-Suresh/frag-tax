# Validation on the cluster

The simulator was built and tested without a GPU. Before anyone trusts a number, the cluster has to
confirm it. The plan makes the first jobs a **test** (pass or fail), not an exploration. Run them in
this order and stop at the first failure. [The first cluster session](first-cluster-session.md) is the
exact runbook (commands, example outputs, what every failure means, what to send back); this page
says what each step proves.

## What is already shown on CPU (and what is not)

| evidence | what it shows |
|---|---|
| devlog golden tests | the simulator reproduces every published number (256, 128, 140, 22, 20 MiB) |
| 20 hand-derived known-answer traces | every allocator rule, numbers worked out from the source |
| 100% branch coverage of `sim/`, property tests with 1000 examples | internal consistency |
| `# src:` citations checked against the vendored source | rules cite real code |
| recorded-style synthetic traces replay with no mismatch | the capture, convert and validate pipeline works |

None of these prove that the simulator matches CUDA. Only the steps below can.

## Step 0: environment (login node, then one GPU for about a minute)

```bash
frag-tax preflight                      # login node: Slurm, account, partitions, software, paths, cached models
frag-tax prefetch                       # login node: models into the Hugging Face cache (compute nodes may be offline)
frag-tax submit env-check               # one GPU: check-env, then tensors under three allocator settings
```

**Pass criteria:** `preflight` has no `FAIL`; the environment test ends with `ENVIRONMENT TEST PASSED`;
`check-env` says `MATCH` for the pinned `v2.15.0` (commit `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`).
`MINOR MISMATCH` (another patch release, another commit, a nightly) needs the allocator diff first
(`python scripts/check_pin.py <pytorch checkout> --diff`), and `MISMATCH` stops everything: follow
[bumping the pin](bumping-pytorch.md) before trusting any number. The environment test also records a
small real trace under each of three allocator settings and replays it through the simulator; a
`DIFFERS` there is a reason to look at Step 1 first, not a verdict by itself.

## Step 1: micro-benchmarks (10 minutes, 1 GPU)

The predictions in `predictions/*.json` were committed **before** any GPU run. Each case is a
deterministic `torch.empty` / `del` script targeting one behaviour.

```bash
frag-tax submit microbench
cat slurm-logs/ftax-microbench-<jobid>.out    # one PASS/FAIL line per case, then 'N/N cases pass'
```

**Pass criterion:** every case, every op, `memory_reserved`, `memory_allocated` and `active_bytes`
equal the prediction byte for byte (exit code 0).

**If a case fails:** `microbench-result.json` lists `case op #i: reserved predicted X observed Y`.
Work out which rule that case isolates (`ftax` case names: `small_rounding`, `best_fit_holes`,
`devlog_*`, `expandable_empty_cache`, `max_split_oversize`, `delayed_free_record_stream`, ...),
read the cited source lines in the rule table, fix the simulator, regenerate predictions
(`python -c "from frag_tax.microbench.predict import write_predictions; from pathlib import Path;
write_predictions(Path('predictions'))"`), and record the change in the changelog **with the
original wrong prediction kept in git history**. Do not edit predictions to match hardware without
understanding the rule.

Cases that depend on device capacity (OOM, garbage collection with a memory fraction) are not in
the suite yet; add them per GPU model as a follow-up.

## Step 2: one short real workload (30 minutes, 1 GPU)

```bash
frag-tax submit hf_train --config configs/hf_train.yaml --set run.steps=20 --set run.out_dir=results/validate/hf
# after the job finishes (a relative out_dir goes under paths.trace_dir of the cluster profile):
frag-tax verify-traces <trace_dir>/results/validate/hf
frag-tax validate <trace_dir>/results/validate/hf/trace_rank0.ftrace
```

`validate` replays the trace through the native simulator and compares (a) every `SEGMENT_*` event
and OOM, (b) the offset of every block inside its segment, (c) the `memory_stats()` checkpoints
(reserved, allocated, active, inactive-split bytes). **Pass criterion:** `OK: ... outputs and N
checkpoints match`.

**On a mismatch** the command prints the first event index, expected versus simulated values, and
both allocator states. Typical causes, in order of likelihood:

1. The trace uses a feature that is out of scope (CUDA graph or `MemPool` events: pool id not
   `0:0`). Re-run without it, or accept `private_pools="skip"` and report the share of skipped events.
2. A different PyTorch version than the pin (see Step 0: `check-env`).
3. A deferred free completed by an allocator-internal synchronize directly after its request (an
   ambiguity described in [the simulator page](simulator.md)); confirm by looking at the events
   around the mismatch.
4. A genuine simulator bug: reduce the trace (`ftax` events before the mismatch), turn it into a
   known-answer test, fix, and re-run Step 1.

## Step 3: the full sweep

```bash
ftax submit hf_train --config configs/hf_train.yaml --sweep sweeps/alloc.yaml --out results/sweep
# repeat for fsdp (per rank), inference (uniform / longtail / replay), lora_swap
ftax report --sweep results/sweep/manifest-alloc.json --out reports/sweep
```

Run `frag-tax verify-traces` and then `frag-tax validate` on **every** trace first and keep only validated ones for the report; list
unvalidated traces explicitly in the write-up.

## Pass/fail summary

| step | command | pass |
|---|---|---|
| 0 | `frag-tax preflight`, `frag-tax submit env-check` | no `FAIL`; `ENVIRONMENT TEST PASSED`; `check-env` is `MATCH` |
| 1 | `frag-tax submit microbench` | exit 0, `N/N cases pass` |
| 2 | `frag-tax verify-traces`, `frag-tax validate` | all traces intact; `OK` and all checkpoints match |
| 3 | `frag-tax report` | only on validated traces |

Do not start a step before the one above it passed. The conditions under which the next command must
not be run are collected in [the runbook](first-cluster-session.md#stop-do-not-continue-when).
