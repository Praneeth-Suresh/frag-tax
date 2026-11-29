# Bumping the pinned PyTorch version

The simulator is a re-implementation of one PyTorch release: **v2.15.0, commit
`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`**, with the source files it was checked against vendored
under `refs/pytorch-v2.15.0/`. Move the pin when `ftax check-env` reports `MISMATCH` on the cluster
you want to measure (or `MINOR MISMATCH` and the diff below shows a changed rule). Until the steps
below are done, simulator results from that PyTorch must not be trusted.

| `check-env` says | meaning | what to do |
|---|---|---|
| `MATCH` | pinned commit, or the pinned release | nothing |
| `MINOR MISMATCH` | pinned minor, another patch, commit or a nightly | run steps 1 to 3; if no rule changed, the results hold and you may continue; record that in the changelog |
| `MISMATCH` | another minor or major, no torch, unreadable version | run the whole checklist before trusting any number |

Throughout, `NEW` is the version you are moving to (for example `v2.16.0`).

## 1. Get the exact source and record its commit

```bash
git clone --depth 1 --branch NEW https://github.com/pytorch/pytorch /tmp/pytorch-new
git -C /tmp/pytorch-new rev-parse HEAD        # the commit SHA: write it down
```

Check that the tag is the release the cluster has: on the cluster,
`python -c "import torch; print(torch.__version__, torch.version.git_version)"` must print that SHA
(or `check-env` reports a commit that agrees with it in its first 7 characters).

## 2. Fetch the files the simulator cites

Copy every file that exists under the pinned `refs/` directory from the new checkout into a new
directory. At the time of writing these are `c10/core/AllocatorConfig.{h,cpp}`,
`c10/cuda/CUDAAllocatorConfig.{h,cpp}`, `c10/cuda/CUDACachingAllocator.{h,cpp}`,
`torch/cuda/memory.py` and `torch/cuda_Module.cpp`.

```bash
OLD=refs/pytorch-v2.15.0 ; NEWREFS=refs/pytorch-NEW
( cd $OLD && find . -type f ! -name PIN.md ! -name LICENSE-PYTORCH ) | while read -r f; do
  mkdir -p "$NEWREFS/$(dirname "$f")"
  cp "/tmp/pytorch-new/$f" "$NEWREFS/$f" || echo "MOVED OR DELETED upstream: $f"
done
cp $OLD/LICENSE-PYTORCH $NEWREFS/        # re-check the license text in the new checkout first
```

A file that moved or was split upstream (the allocator config has been reorganised before) shows up
here. Find where its code went (`git -C /tmp/pytorch-new log --follow`, or grep for a function name),
vendor the new file, and the comparison below will list its rules as `file-missing` until the
citation names the new path.

## 3. Diff, rule by rule

```bash
python scripts/check_pin.py /tmp/pytorch-new --diff | tee /tmp/bump-report.txt
```

It compares every `# src:` citation in `src/frag_tax/sim/` with the same code in the new tree, as code
(comments and blank lines are ignored), and prints one line per rule:

| state | meaning | action |
|---|---|---|
| `UNCHANGED` | same code on the same lines | none |
| `MOVED` | same code, other lines | update the `first-last` range in the `# src:` comment |
| `CHANGED` | the code differs | **re-read it**: step 4 |
| `MISSING` / `FILE-MISSING` | the function or file is gone or renamed | find where it went; step 4 |

The report ends with the vendored files that differ (`+added -removed` lines) and
`N rule(s): X need re-reading, Y only moved`. The exit code is 1 while any rule is `CHANGED` or
missing. For the whole picture also read the raw diff of the allocator and its config:

```bash
git diff --no-index --stat $OLD $NEWREFS
git diff --no-index $OLD/c10/cuda/CUDACachingAllocator.cpp $NEWREFS/c10/cuda/CUDACachingAllocator.cpp | less
```

**Write the list of changed rules down** (a short table in the pull request: rule, what changed,
decision). This list is the review.

Read these even when the tool says `UNCHANGED`, because a change outside a cited range is invisible to
it: new keys in `AllocatorConfig::getMutableKeys` / `CUDAAllocatorConfig::getKeys` (the config parser
rejects unknown keys), changed defaults (`kSmallBuffer`, `kMinLargeAlloc`, `kRoundLarge`,
`large_segment_size_`, `m_per_process_memory_fraction`), new code paths in `malloc`
(`try_mempool_fallback`, OOM rejection), `free_locked` and `process_events`, and a different
`torch/cuda/memory.py` snapshot or `_record_memory_history` signature (the recorder passes those
arguments; `tests/test_gpu_and_perf.py::test_recorder_arguments_match_the_installed_torch_signature`
checks them on a node with the new torch).

## 4. Update the simulator

For every `CHANGED` or missing rule:

1. Read the old and the new function side by side and decide what the change means for bytes
   reserved, allocated and active, for block placement, and for the order of events.
2. Change the code in `src/frag_tax/sim/` (`rules.py` pure rules, `native.py` stateful rules,
   `config.py` parser, `constants.py` constants). Change **one rule per commit**.
3. Write the failing test first: a hand-derived known-answer trace under `tests/data/known_answer/`
   or a case in `tests/test_native_rules.py`, with the expected numbers worked out from the new
   source, not copied from simulator output.
4. Update the `# src: file:first-last anchor` comment to the new lines (`MOVED` rules need only this).
   `tests/test_citations.py` checks that each range starts at its anchor and, for a whole function,
   ends at its closing brace.

Rules that were removed upstream are removed here, with their tests and a line in the changelog.
New upstream behaviour that is out of scope (a new pool type, a new allocator backend) goes into the
"What is not (v1)" table of [the simulator page](simulator.md) with the consequence for traces.

## 5. Move the pin

1. Keep exactly one vendored directory. In the same commit, add `refs/pytorch-NEW/` and delete
   `refs/pytorch-v2.15.0/` (the old files stay in git history). Write `refs/pytorch-NEW/PIN.md`: the
   repository, the tag and the commit SHA from step 1.
2. Edit `src/frag_tax/pin.py`: `PINNED_VERSION`, `PINNED_TAG`, `PINNED_COMMIT`. Everything else reads
   these (the citation test, `check-env`, `gen_rule_table.py`, the prediction files).
3. Update the version and SHA in prose: `docs/decisions/0005-pinned-pytorch-version.md`,
   `README.md`, `docs/simulator.md` header, `docs/background/caching-allocator.md`, the `# src:`
   module docstrings, `.github/workflows/ci.yml` (the `check_pin.py refs/...` line) and
   `cluster/profile.example.yaml` (`expected.torch`). `grep -rn "2.15.0\|31a77fc9" --include='*' .
   | grep -v '^./refs'` lists them. Add an ADR if the documentation and the new source disagree.
4. Regenerate the derived files and read the diff of each:

   ```bash
   python scripts/gen_rule_table.py
   python -c "from frag_tax.microbench.predict import write_predictions; from pathlib import Path; write_predictions(Path('predictions'))"
   git diff predictions/        # every changed number needs a source citation in the commit message
   FTAX_UPDATE_GOLDEN=1 uv run pytest tests/test_golden_results.py   # then read the diff of tests/data/golden_results.json
   ```

   `predictions/` are *pre-registered* values: change them only because the rules they test
   changed, say which rule and cite the new source line for each changed value, and never edit them to
   agree with hardware.

## 6. Run everything

```bash
python scripts/check_pin.py refs/pytorch-NEW --diff     # must say 0 problem(s) and 0 need re-reading
uv run pytest --cov=frag_tax --cov-branch --cov-report=json -q && uv run python scripts/check_coverage.py
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run mkdocs build --strict
```

The simulator package must stay at 100% branch coverage; a new rule needs a test that reaches every
branch of it.

## 7. Confirm on the cluster

A green CPU suite shows the simulator matches the *source*. Only the cluster shows it matches
*CUDA*. On a node with the new PyTorch, run in this order
(the first cluster session, `docs/first-cluster-session.md`): `ftax check-env` must now say `MATCH`; then the
environment test job; then the micro-benchmarks, whose every case must equal the regenerated
`predictions/`. If one disagrees, the rule it isolates is the first suspect.

## 8. Record it

Add a `CHANGELOG.md` entry naming the old and the new version, the list of changed rules from step 3,
every changed prediction, and anything you were unsure about as an open question rather than a guess.
