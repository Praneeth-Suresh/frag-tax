# frag-tax

> **How much GPU memory does PyTorch's CUDA caching allocator lose to fragmentation, and how much would a better allocator save?**

Training and serving jobs crash with out-of-memory errors while the GPU is only partly full. The
usual advice is "set `expandable_segments:True` and hope". This repository measures the loss
instead: it replays recorded allocation traces through a byte-exact, CPU-only model of PyTorch's
caching allocator, compares the result with **provable lower bounds** on what *any* allocator needs
for the same allocation/free sequence, and tests alternative allocator designs on the same replay.

For each workload it reports a range: `LB <= OPT <= best feasible packing <= PyTorch reserved`.

## Headline results

Real numbers need GPU traces, which have not been recorded yet (the plan, with pass/fail criteria, is
in [`docs/validation-on-cluster.md`](docs/validation-on-cluster.md); the exact first session, with a
login-node preflight and a one-minute environment test, is
[`docs/first-cluster-session.md`](docs/first-cluster-session.md)).

| workload | PyTorch default | `expandable_segments` | best online policy | lower bound |
|---|---|---|---|---|
| HF training (0.5B) | _pending cluster run_ | _pending_ | _pending_ | _pending_ |
| FSDP2 (per rank) | _pending_ | _pending_ | _pending_ | _pending_ |
| Inference, variable lengths | _pending_ | _pending_ | _pending_ | _pending_ |
| LoRA swapping | _pending_ | _pending_ | _pending_ | _pending_ |

Overhead = `(peak reserved - LB) / LB`. For orientation, here is what the *pipeline* produces on the
four bundled **synthetic** traces (shaped like the workloads, not measured on any GPU; do not cite
as findings):

| synthetic trace | PyTorch default | `expandable_segments` | `learned` (online) | offline packer |
|---|---|---|---|---|
| training-like | +9.3% | +1.6% | +12.0% | +0.0% |
| FSDP-like (delayed frees on a 2nd stream) | +30.1% | +21.1% | +30.1% | +13.9% |
| inference-like (growing KV caches) | +318.2% | +17.5% | +317.9% | +0.0% |
| LoRA-like (adapter swapping) | +14.5% | +1.1% | +12.6% | +0.0% |

Regenerate the full sample report with plots (about 1 MB, not committed) with `uv run bash scripts/make_sample_report.sh`.

## Quickstart (5 minutes, laptop, no GPU)

```bash
git clone https://github.com/Praneeth-Suresh/frag-tax && cd frag-tax
uv sync --extra solver                         # Python >= 3.11; no torch needed
uv run ftax validate examples/synthetic_training.ftrace      # simulator vs the recorded trace
uv run ftax report examples/synthetic_training.ftrace --out report
open report/report.md                          # tables, plots/*.png, results.csv
```

`validate` replays the bundled trace and prints `OK: ... outputs and N checkpoints match`. `report`
replays nine policies, computes the bounds, and writes `report.md`, `results.csv`,
`results.parquet` and three kinds of plots (reserved vs bound over time, overhead by workload and
policy, fragmentation heatmap). Other commands: `ftax replay`, `bounds`, `compare`, `convert`,
`synth`, `submit`, `capture`, and for a cluster `check-env`, `preflight`, `prefetch`, `verify-traces` (`ftax --help`).

## What is here

* **Simulator** (`src/frag_tax/sim`): byte-exact model of the native allocator at PyTorch v2.15.0
  (commit `31a77fc9...`). Every rule cites the source line; a test checks the citations.
* **Bounds** (`bounds/`): LB0, granule bound, MIP window bound, offline packers, exact OPT for tests.
* **Policies**: PyTorch variants, best fit without pool/stream split, size classes, buddy, learned
  plan from repeated steps, offline packer. Online and offline are kept apart.
* **Capture + workloads**: HF `Trainer`, FSDP2, variable-length inference, LoRA swapping; all with a
  tiny CPU smoke mode. **Slurm** templates and sweeps with golden-file and `shellcheck` tests.
* **Validation without a GPU**: devlog golden tests, 20 hand-derived known-answer traces, 100% branch
  coverage of the simulator, Hypothesis property tests, pre-registered GPU predictions
  (`predictions/`), `ftax validate` on recorded traces.

## Documentation

[Background](docs/background/caching-allocator.md) · [Architecture](docs/architecture.md) ·
[Simulator and rule table](docs/simulator.md) · [Lower bounds](docs/lower-bounds.md) ·
[Policies](docs/policies.md) · [Workloads](docs/workloads.md) · [Trace format](docs/trace-format.md) ·
[Running on Slurm](docs/running-on-slurm.md) · [First cluster session](docs/first-cluster-session.md) ·
[Validation on the cluster](docs/validation-on-cluster.md) · [Bumping the PyTorch pin](docs/bumping-pytorch.md) ·
[Extending](docs/extending.md) · [Decisions](docs/decisions/index.md) ·
[Related work](docs/related-work.md). Build locally with `uv run mkdocs serve`.

## Development

```bash
uv sync --extra solver --group dev
uv run pytest                       # CPU suite, about 30 s
HYPOTHESIS_PROFILE=slow uv run pytest tests/test_properties.py   # 1000 examples per property
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

## License

BSD-3-Clause (the simulator re-implements BSD-licensed PyTorch logic); see `LICENSE` and `NOTICE`.
