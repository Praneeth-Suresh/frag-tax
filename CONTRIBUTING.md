# Contributing

Thanks for helping. The short version: keep the simulator faithful, keep claims tested.

## Set up

```bash
uv sync --extra solver --group dev          # add --extra gpu for torch/transformers/peft smoke tests
pre-commit install
```

## Checks (all run in CI)

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                                  # strict
uv run pytest --cov=frag_tax --cov-branch --cov-report=json && python scripts/check_coverage.py
uv run mkdocs build --strict
shellcheck scripts/*.sh                      # rendered sbatch scripts are shellchecked by the tests
```

`tests/test_golden_results.py` pins the output of every policy on a fixed corpus: a refactor must not
change it; a bug fix that does must regenerate it (`FTAX_UPDATE_GOLDEN=1`) and explain each changed
value with a source citation. The test suite sets `FTAX_SIM_DEBUG=1` so every `NativeAllocator`
checks its invariants after each operation.

Simulator changes must keep **100% line and branch coverage of `src/frag_tax/sim`** and whole-repo line
coverage at or above 90%. Slow property runs: `HYPOTHESIS_PROFILE=slow pytest tests/test_properties.py`.

## Rules of the road

* A change to simulator behaviour needs a `# src: file:first-last anchor` citation, a hand-derived
  test (known-answer JSON in `tests/data/known_answer/` or a unit test), and an update of the
  generated rule table (`python scripts/gen_rule_table.py`).
* If the PyTorch source and a document disagree, the source wins; record it in `docs/decisions/`.
* New policies, workloads and bounds follow `docs/extending.md`.
* No `print` in library code; log with `logging`. Add docstrings to public functions and classes
  that say what and why.
* Small commits with clear messages. Do not commit generated results or traces larger than a few
  hundred kilobytes.
* Never `pickle.load` untrusted data; use `frag_tax.trace.safe_pickle`.
