"""``frag-tax check-env``: the comparison with the pin (pure logic) and the collection layer (fake torch)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.cluster import envcheck
from frag_tax.cluster.envcheck import (
    EnvFacts,
    Verdict,
    check_expected,
    collect_facts,
    commits_agree,
    compare_torch,
    parse_version,
    render_report,
    to_dict,
)
from frag_tax.cluster.profile import ExpectedVersions
from frag_tax.pin import PINNED_COMMIT, PINNED_VERSION
from tests.fake_torch import FakeTorch

OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"


# -- version strings ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("2.15.0", (2, 15, 0, None, None)),
        ("2.15.0+cu124", (2, 15, 0, None, "cu124")),
        ("v2.15.1", (2, 15, 1, None, None)),
        ("2.16.0.dev20260101+cu126", (2, 16, 0, "dev20260101", "cu126")),
        ("2.15.0a0+git31a77fc", (2, 15, 0, "a0", "git31a77fc")),
        ("2.15.0rc1", (2, 15, 0, "rc1", None)),
        ("2.15", (2, 15, 0, None, None)),
        ("2.15.0.post1", (2, 15, 0, None, None)),
    ],
)
def test_parse_version(text: str, want: tuple[int, int, int, str | None, str | None]) -> None:
    got = parse_version(text)
    assert got is not None and (got.major, got.minor, got.patch, got.pre, got.local) == want


@pytest.mark.parametrize("text", [None, "", "banana", "2", "2.x.0", "1.2.3.4.5"])
def test_unparsable_versions(text: str | None) -> None:
    assert parse_version(text) is None


@pytest.mark.parametrize(
    ("a", "b", "want"),
    [
        (PINNED_COMMIT, PINNED_COMMIT, True),
        (PINNED_COMMIT[:12], PINNED_COMMIT, True),
        (PINNED_COMMIT.upper(), PINNED_COMMIT, True),
        (OTHER_COMMIT, PINNED_COMMIT, False),
        (PINNED_COMMIT[:6], PINNED_COMMIT, None),  # too short to mean anything
        ("Unknown", PINNED_COMMIT, None),
        (None, PINNED_COMMIT, None),
        ("", PINNED_COMMIT, None),
    ],
)
def test_commits_agree(a: str | None, b: str, want: bool | None) -> None:
    assert commits_agree(a, b) is want


# -- the verdict: the cases the task names, and the edges around them -------------------------------
def verdict(version: str | None, commit: str | None = None) -> Verdict:
    return compare_torch(version, commit).verdict


def test_exact_match() -> None:
    cmp = compare_torch(PINNED_VERSION, PINNED_COMMIT)
    assert cmp.verdict is Verdict.MATCH and cmp.ok and "commit" in cmp.reasons[0]
    assert verdict(f"{PINNED_VERSION}+cu124", PINNED_COMMIT) is Verdict.MATCH  # the CUDA label is irrelevant


def test_the_pinned_version_without_a_reported_commit_matches_but_says_it_is_unverified() -> None:
    cmp = compare_torch(PINNED_VERSION, None)
    assert cmp.verdict is Verdict.MATCH and "unverified" in cmp.reasons[0]
    assert compare_torch(PINNED_VERSION, "Unknown").verdict is Verdict.MATCH


def test_patch_difference_is_a_minor_mismatch_with_the_advice_to_diff() -> None:
    cmp = compare_torch("2.15.1", OTHER_COMMIT)
    assert cmp.verdict is Verdict.MINOR_MISMATCH and cmp.ok
    assert any("patch release 1" in r for r in cmp.reasons)
    assert "diff the allocator source" in cmp.action and "check_pin.py" in cmp.action
    assert verdict("2.15.7") is Verdict.MINOR_MISMATCH
    assert verdict("2.15.0+cu124", OTHER_COMMIT) is Verdict.MINOR_MISMATCH  # same version, different commit
    assert "commit" in compare_torch(PINNED_VERSION, OTHER_COMMIT).reasons[0]


@pytest.mark.parametrize("version", ["2.16.0", "2.14.9", "2.9.1", "3.0.0", "1.13.1", "2.16.0+cu126"])
def test_minor_or_major_difference_is_a_mismatch(version: str) -> None:
    cmp = compare_torch(version, OTHER_COMMIT)
    assert cmp.verdict is Verdict.MISMATCH and not cmp.ok
    assert "must not be trusted" in cmp.action or "Do not trust" in cmp.action
    assert ("major" if version.startswith(("3.", "1.")) else "minor") in cmp.reasons[0]


@pytest.mark.parametrize(
    ("version", "commit", "want"),
    [
        ("2.16.0.dev20260101+cu126", OTHER_COMMIT, Verdict.MISMATCH),  # nightly of the next minor
        ("2.15.0.dev20251201+cu124", OTHER_COMMIT, Verdict.MINOR_MISMATCH),  # nightly of the pinned minor
        (
            "2.15.0.dev20251201+cu124",
            None,
            Verdict.MINOR_MISMATCH,
        ),  # nightly without a commit: not the release
        (
            "2.15.0.dev20251201",
            PINNED_COMMIT,
            Verdict.MATCH,
        ),  # exactly the pinned commit is the pinned source
        ("2.15.0a0+git31a77fc", None, Verdict.MATCH),  # a source build names the commit in its label
        ("2.15.0a0+gitabcdef0", None, Verdict.MINOR_MISMATCH),  # ... a different one does not match
        ("2.15.0rc1", None, Verdict.MINOR_MISMATCH),
        ("2.14.0.dev20250101", None, Verdict.MISMATCH),
    ],
)
def test_development_and_nightly_builds(version: str, commit: str | None, want: Verdict) -> None:
    assert verdict(version, commit) is want


def test_a_missing_torch_is_a_mismatch() -> None:
    cmp = compare_torch(None, None)
    assert cmp.verdict is Verdict.MISMATCH and "not installed" in cmp.reasons[0] and not cmp.ok


def test_an_unreadable_version_is_a_mismatch_not_a_crash() -> None:
    cmp = compare_torch("banana", PINNED_COMMIT[:3])
    assert cmp.verdict is Verdict.MISMATCH and "banana" in cmp.reasons[0]


def test_the_pin_can_be_overridden_for_the_next_version() -> None:
    cmp = compare_torch("2.16.0", None, pinned_version="2.16.0", pinned_commit=OTHER_COMMIT)
    assert cmp.verdict is Verdict.MATCH and cmp.pinned_version == "2.16.0"


# -- the profile's expectations ---------------------------------------------------------------------
def test_expected_versions_are_compared_by_prefix() -> None:
    facts = EnvFacts(
        torch_version="2.15.0+cu124", cuda_runtime="12.4", driver_version="550.54.15", python_version="3.11.9"
    )
    rows = {
        c.name: c.status
        for c in check_expected(
            facts, ExpectedVersions(torch="2.15.0", cuda="12", driver="550.54", python="3.11")
        )
    }
    assert rows == {"torch": "ok", "cuda": "ok", "driver": "ok", "python": "ok"}
    rows = {
        c.name: c.status
        for c in check_expected(
            facts, ExpectedVersions(torch="2.15.1", cuda="12.6", driver="535", python="3.12")
        )
    }
    assert rows == {"torch": "differs", "cuda": "differs", "driver": "differs", "python": "differs"}
    unknown = check_expected(EnvFacts(), ExpectedVersions(torch="2.15.0"))
    assert {c.status for c in unknown} == {"unknown"}  # the node reports nothing / the profile states nothing


# -- collection with a fake torch ----------------------------------------------------------------------
def fake(version: str = "2.15.0", commit: str | None = PINNED_COMMIT, cuda: str = "12.4") -> FakeTorch:
    ft = FakeTorch()
    ft.__dict__["__version__"] = version
    ft.version = SimpleNamespace(git_version=commit, cuda=cuda)
    ft.cuda.device_count = lambda: 2
    return ft


def smi(cmd: list[str]) -> str | None:
    return "550.54.15\n550.54.15" if cmd[0] == "nvidia-smi" else "cafe" * 10


def test_collect_facts_with_a_fake_torch() -> None:
    facts = collect_facts(fake(), run=smi, environ={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    assert (
        facts.torch_version == "2.15.0"
        and facts.torch_commit == PINNED_COMMIT
        and facts.cuda_runtime == "12.4"
    )
    assert facts.cuda_available is True and facts.gpu_name == "FakeGPU" and facts.gpu_count == 2
    assert facts.gpu_memory_bytes == 80 * 2**30 and facts.driver_version == "550.54.15"
    assert facts.alloc_conf == "expandable_segments:True" and facts.frag_tax_sha == "cafe" * 10
    assert (
        set(facts.packages) == {"transformers", "peft", "accelerate"} and facts.python_version.count(".") == 2
    )
    assert collect_facts(fake(), run=smi, environ={"PYTORCH_ALLOC_CONF": "x"}).alloc_conf == "x"
    assert collect_facts(fake(), run=smi, environ={}).alloc_conf is None


def test_collect_facts_survives_broken_cuda_and_missing_tools() -> None:
    ft = fake()

    def boom(_: int) -> Any:
        raise RuntimeError("CUDA driver initialization failed")

    ft.cuda.get_device_properties = boom
    facts = collect_facts(ft, run=lambda cmd: None, environ={})
    assert facts.cuda_available is False and "CUDA driver initialization failed" in str(facts.gpu_name)
    assert facts.driver_version is None and facts.frag_tax_sha is None
    ft2 = fake()
    ft2.cuda.is_available = lambda: False
    assert collect_facts(ft2, run=lambda cmd: None, environ={}).cuda_available is False
    assert (
        collect_facts(SimpleNamespace(__version__="2.15.0"), run=lambda cmd: None, environ={}).cuda_available
        is None
    )
    assert collect_facts(use_torch=False, run=lambda cmd: None, environ={}).torch_version is None


def test_frag_tax_sha_override_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FTAX_GIT_SHA", "abc123")
    assert envcheck.frag_tax_sha(lambda cmd: "ignored") == "abc123"
    monkeypatch.delenv("FTAX_GIT_SHA")
    assert envcheck.frag_tax_sha(lambda cmd: "deadbeef") == "deadbeef"


def test_the_real_command_runner_returns_none_for_missing_tools() -> None:
    assert envcheck._run(["definitely-not-a-command-xyz"]) is None
    assert envcheck._run(["python3", "-c", "import sys; sys.exit(3)"]) is None
    assert envcheck._run(["python3", "-c", "print('hi')"]) == "hi"


def test_module_import_does_not_import_torch() -> None:
    import subprocess
    import sys

    code = "import sys; sys.modules['torch'] = None; import frag_tax.cluster.envcheck as e; print(e.compare_torch(None, None).verdict.value)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0 and out.stdout.strip() == "MISMATCH", out.stderr


def test_report_text_and_json() -> None:
    facts = collect_facts(fake("2.15.1", OTHER_COMMIT), run=smi, environ={})
    cmp = compare_torch(facts.torch_version, facts.torch_commit)
    expected = check_expected(facts, ExpectedVersions(torch="2.15.0", cuda="12.4"))
    text = render_report(facts, cmp, expected)
    for needle in (
        "2.15.1",
        OTHER_COMMIT,
        "12.4",
        "550.54.15",
        "FakeGPU x2",
        "80.0 GiB",
        "(unset)",
        "pinned for the simulator: torch 2.15.0",
        "cluster profile says torch 2.15.0, the node has 2.15.1",
        "RESULT: MINOR MISMATCH",
    ):
        assert needle in text, needle
    data = to_dict(facts, cmp, expected)
    assert data["verdict"] == "MINOR MISMATCH" and data["ok"] is True and data["facts"]["gpu_count"] == 2
    json.dumps(data)  # serialisable
    missing = render_report(EnvFacts(), compare_torch(None, None))
    assert "torch                    NOT INSTALLED" in missing and "RESULT: MISMATCH" in missing


# -- the command ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("version", "commit", "args", "code", "verdict_text"),
    [
        (PINNED_VERSION, PINNED_COMMIT, [], 0, "RESULT: MATCH"),
        ("2.15.2", OTHER_COMMIT, [], 0, "RESULT: MINOR MISMATCH"),
        ("2.16.0", OTHER_COMMIT, [], 1, "RESULT: MISMATCH"),
        ("2.16.0", OTHER_COMMIT, ["--continue-on-mismatch"], 0, "RESULT: MISMATCH"),
        (None, None, [], 1, "NOT INSTALLED"),
        (None, None, ["--continue-on-mismatch"], 0, "RESULT: MISMATCH"),
    ],
)
def test_cli_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str | None,
    commit: str | None,
    args: list[str],
    code: int,
    verdict_text: str,
) -> None:
    monkeypatch.setattr(envcheck, "_import_torch", lambda: fake(version, commit) if version else None)
    monkeypatch.setattr(envcheck, "_run", smi)
    out = tmp_path / "sub" / "env.json"
    res = CliRunner().invoke(app, ["check-env", "--json", str(out), *args])
    assert res.exit_code == code and verdict_text in res.output, res.output
    data = json.loads(out.read_text())  # the JSON is written whatever the verdict is
    assert data["verdict"] == (
        verdict_text.removeprefix("RESULT: ") if "RESULT" in verdict_text else "MISMATCH"
    )
    assert data["pinned"] == {"version": PINNED_VERSION, "commit": PINNED_COMMIT}


def test_cli_compares_with_the_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(envcheck, "_import_torch", lambda: fake())
    monkeypatch.setattr(envcheck, "_run", smi)
    prof = tmp_path / "p.yaml"
    prof.write_text("expected: {torch: '2.15.0', cuda: '12.9', driver: '535.1'}\n")
    res = CliRunner().invoke(app, ["check-env", "--profile", str(prof)])
    assert res.exit_code == 0
    assert "cluster profile says cuda 12.9, the node has 12.4" in res.output
    assert "cluster profile says driver 535.1, the node has 550.54.15" in res.output
    bad = tmp_path / "bad.yaml"
    bad.write_text("expected: {torch: 2.15}\n")
    res = CliRunner().invoke(app, ["check-env", "--profile", str(bad)])
    assert res.exit_code == 2 and "expected.torch" in res.output


def test_the_frag_tax_alias_of_the_command_line_is_installed() -> None:
    import shutil

    assert (
        shutil.which("frag-tax") or (Path(__file__).resolve().parent.parent / ".venv/bin/frag-tax").exists()
    )
