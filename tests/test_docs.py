"""The runbook and the validation page agree with each other and with the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.microbench.envtest import FAILURES, SCRIPT
from frag_tax.pin import PINNED_COMMIT, PINNED_VERSION

ROOT = Path(__file__).resolve().parent.parent
RUNBOOK = (ROOT / "docs" / "first-cluster-session.md").read_text()
VALIDATION = (ROOT / "docs" / "validation-on-cluster.md").read_text()
runner = CliRunner()


def code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code."""
    fenced = re.findall(r"```.*?```", text, flags=re.S)
    rest = re.sub(r"```.*?```", "", text, flags=re.S)  # inline code is looked for outside the fences only
    return fenced + re.findall(r"`([^`\n]+)`", rest)


def commands(text: str) -> set[str]:
    """``frag-tax X`` / ``ftax X`` subcommands named in code (prose such as 'frag-tax is ...' is not code)."""
    found: set[str] = set()
    for raw in code_spans(text):
        span = re.sub(r"\s#.*$", "", raw, flags=re.M)  # shell comments are prose too
        found |= set(re.findall(r"(?:^|\s)(?:frag-tax|ftax) ([a-z][a-z-]+)", span, flags=re.M))
    return found


def test_every_failure_code_is_in_the_runbook_table() -> None:
    missing = [c for c in FAILURES if f"| `{c}` |" not in RUNBOOK]
    assert missing == []
    rows = re.findall(r"^\| `([a-z_]+)` \| ", RUNBOOK, flags=re.M)
    assert set(FAILURES) <= set(rows)
    for code in FAILURES:  # the table row and the code say the same kind of thing
        assert RUNBOOK.count(f"| `{code}` |") == 1


@pytest.mark.parametrize("name", ["RUNBOOK", "VALIDATION"])
def test_every_command_named_in_the_docs_exists(name: str) -> None:
    text = {"RUNBOOK": RUNBOOK, "VALIDATION": VALIDATION}[name]
    named = commands(text)
    assert named, name
    for cmd in sorted(named):
        res = runner.invoke(app, [cmd, "--help"])
        assert res.exit_code == 0, f"{name} names 'frag-tax {cmd}', which does not exist"


def test_the_two_pages_use_the_same_commands_for_the_same_steps() -> None:
    for needle in (
        "frag-tax preflight",
        "frag-tax prefetch",
        "frag-tax submit env-check",
        "frag-tax submit microbench",
        "frag-tax submit hf_train --config configs/hf_train.yaml --set run.steps=20 --set run.out_dir=results/validate/hf",
        "frag-tax verify-traces",
        "frag-tax validate",
    ):
        assert needle in RUNBOOK, f"runbook lacks {needle!r}"
        assert needle in VALIDATION, f"validation page lacks {needle!r}"
    assert "sbatch --gres" not in VALIDATION and "--wrap" not in VALIDATION  # no hand-written sbatch left


def test_pass_criteria_quote_what_the_code_prints() -> None:
    from frag_tax.microbench import envtest

    summary = envtest.render_summary({"settings": {}, "check_env": {"verdict": "MATCH"}}, [])
    assert (
        "ENVIRONMENT TEST PASSED" in summary
        and "ENVIRONMENT TEST PASSED" in RUNBOOK
        and "ENVIRONMENT TEST PASSED" in VALIDATION
    )
    assert (
        "N/N cases pass" in VALIDATION
        and "cases pass" in (ROOT / "src/frag_tax/microbench/gpu_runner.py").read_text()
    )
    assert "N/N traces intact" in RUNBOOK or "N/N traces\nintact" in RUNBOOK
    failed = envtest.render_summary({"settings": {}, "check_env": {}}, [envtest.fail("no_gpu", "x")])
    assert "ENVIRONMENT TEST FAILED" in failed and "ENVIRONMENT TEST FAILED" in RUNBOOK


def test_the_pin_in_the_docs_is_the_pin_in_the_code() -> None:
    assert PINNED_COMMIT in VALIDATION and f"v{PINNED_VERSION}" in VALIDATION
    assert PINNED_COMMIT in RUNBOOK


def test_the_runbook_states_every_stop_condition_of_the_task() -> None:
    stop = RUNBOOK[RUNBOOK.index("## Stop: do not continue when") :]
    for needle in (
        "MISMATCH",
        "ENVIRONMENT TEST FAILED",
        "micro-benchmark case disagrees with `predictions/`",
        "verify-traces",
    ):
        assert needle in stop
    for needle in ("rsync", "SHA256SUMS", "What to send back"):
        assert needle in RUNBOOK
    assert "example" in RUNBOOK.lower() and "placeholder" in RUNBOOK.lower()  # outputs are marked as examples


def test_the_script_the_runbook_describes_has_eleven_operations() -> None:
    assert len(SCRIPT) == 11 and "11 operations" in " ".join(RUNBOOK.split())


def test_the_example_profile_names_the_same_files_as_the_runbook() -> None:
    assert "cluster/profile.local.yaml" in RUNBOOK and (ROOT / "cluster" / "profile.example.yaml").is_file()
    assert "scripts/preflight.sh" in RUNBOOK and (ROOT / "scripts" / "preflight.sh").is_file()
