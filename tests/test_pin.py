"""The pin (version and commit), and ``scripts/check_pin.py --diff`` on edited copies of the pinned source."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from frag_tax import pin

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / pin.PINNED_REFS_DIR
CPP = "c10/cuda/CUDACachingAllocator.cpp"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_pin", ROOT / "scripts" / "check_pin.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_pin = load_script()


def test_the_pin_agrees_with_the_vendored_refs_and_the_docs() -> None:
    text = (REFS / "PIN.md").read_text()
    assert pin.PINNED_TAG in text and pin.PINNED_COMMIT in text
    assert f"refs/pytorch-{pin.PINNED_TAG}" == pin.PINNED_REFS_DIR and REFS.is_dir()
    assert f"v{pin.PINNED_VERSION}" == pin.PINNED_TAG
    assert re.fullmatch(r"[0-9a-f]{40}", pin.PINNED_COMMIT)
    assert pin.PINNED_COMMIT in (ROOT / "docs" / "decisions" / "0005-pinned-pytorch-version.md").read_text()


@pytest.fixture
def new_tree(tmp_path: Path) -> Path:
    dst = tmp_path / "pytorch"
    shutil.copytree(REFS, dst)
    return dst


def statuses(new_root: Path) -> dict[str, pin.RuleStatus]:
    return {s.where + " " + s.anchor.split()[0]: s for s in check_pin.rule_statuses(new_root, REFS)}


def by_anchor(new_root: Path, anchor: str) -> list[pin.RuleStatus]:
    return [s for s in check_pin.rule_statuses(new_root, REFS) if s.anchor.split()[0] == anchor]


def test_the_pinned_tree_compared_with_itself_is_all_unchanged() -> None:
    sts = check_pin.rule_statuses(REFS, REFS)
    assert len(sts) >= 60 and {s.state for s in sts} == {"unchanged"}
    assert check_pin.file_diffs(REFS, REFS) == []
    assert check_pin.check(REFS) == []


def test_code_inserted_above_moves_every_rule_in_that_file_but_changes_none(new_tree: Path) -> None:
    f = new_tree / CPP
    f.write_text("// a new header comment\n" * 50 + f.read_text())
    sts = check_pin.rule_statuses(new_tree, REFS)
    in_cpp = [s for s in sts if s.file == CPP]
    assert in_cpp and {s.state for s in in_cpp} == {"moved"}
    assert all(s.new_range == (s.old_range[0] + 50, s.old_range[1] + 50) for s in in_cpp)
    assert {s.state for s in sts if s.file != CPP} == {"unchanged"}


def test_a_changed_rule_is_reported_as_changed_and_only_that_rule(new_tree: Path) -> None:
    f = new_tree / CPP
    text = f.read_text()
    old = "return kMinBlockSize * ((size + kMinBlockSize - 1) / kMinBlockSize);"
    assert old in text
    f.write_text(
        text.replace(
            old, "return 2 * kMinBlockSize * ((size + 2 * kMinBlockSize - 1) / (2 * kMinBlockSize));"
        )
    )
    changed = [s for s in check_pin.rule_statuses(new_tree, REFS) if s.state != "unchanged"]
    assert [s.anchor.split()[0] for s in changed] == ["round_size"] and changed[0].state == "changed"
    assert "changed line" in changed[0].detail
    text_out, attention = check_pin.report(new_tree, REFS)
    assert attention == 1 and "CHANGED" in text_out and "round_size" in text_out and CPP in text_out


def test_comment_only_edits_are_not_changes(new_tree: Path) -> None:
    f = new_tree / CPP
    text = f.read_text().replace(
        "// round up large allocations to 2 MiB", "// (reworded) large sizes: 2 MiB steps"
    )
    f.write_text(
        text.replace(
            "  size_t remaining = block->size - size;",
            "  // the leftover\n  size_t remaining = block->size - size;",
        )
    )
    sts = check_pin.rule_statuses(new_tree, REFS)
    assert all(s.state in ("unchanged", "moved") for s in sts)  # comments shift lines, never the code
    assert check_pin.file_diffs(new_tree, REFS)  # but the file does differ, and is listed


def test_a_removed_function_and_a_removed_file_are_reported(new_tree: Path) -> None:
    f = new_tree / CPP
    f.write_text(
        f.read_text().replace(
            "static size_t get_allocation_size(size_t size)", "static size_t renamed_helper(size_t size)"
        )
    )
    (new_tree / "c10/core/AllocatorConfig.cpp").unlink()
    got = {s.anchor.split()[0]: s.state for s in check_pin.rule_statuses(new_tree, REFS)}
    assert got["get_allocation_size"] == "missing" and got["parseMaxSplitSize"] == "file-missing"
    out, attention = check_pin.report(new_tree, REFS)
    assert attention >= 2 and "does not exist" in out


def test_the_script_exit_codes(new_tree: Path) -> None:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_pin.py"), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    ok = run(str(REFS), "--diff")
    assert (
        ok.returncode == 0 and "0 need re-reading, 0 only moved" in ok.stdout and "0 problem(s)" in ok.stdout
    )
    f = new_tree / CPP
    f.write_text(f.read_text().replace("kMinBlockSize * divisions)", "kMinBlockSize * divisions * 2)"))
    bad = run(str(new_tree), "--diff")
    assert bad.returncode == 1 and "CHANGED" in bad.stdout and "round_size" in bad.stdout
    assert run(str(new_tree)).returncode == 0  # without --diff only anchors are checked: all still present


def test_comparison_helpers() -> None:
    old = ["int f(int a) {", "  // note", "  return a + 1;", "}"]
    same = pin.compare_rule("w", "x.cpp", "f", old, [*old], 1, 4)
    assert same.state == "unchanged"
    moved = pin.compare_rule("w", "x.cpp", "f", old, ["// new", *old], 1, 4)
    assert moved.state == "moved" and moved.new_range == (2, 5)
    edited = pin.compare_rule("w", "x.cpp", "f", old, ["int f(int a) {", "  return a + 2;", "}"], 1, 4)
    assert edited.state == "changed" and edited.new_range == (1, 3)
    partial = pin.compare_rule("w", "x.cpp", "return a", old, ["void g() {}", "  return a + 3;"], 3, 3)
    assert partial.state == "changed" and partial.new_range == (2, 2)
    gone = pin.compare_rule("w", "x.cpp", "f", old, ["void g() {}"], 1, 4)
    assert gone.state == "missing"


def test_the_bumping_checklist_names_the_real_files_and_commands() -> None:
    doc = (ROOT / "docs" / "bumping-pytorch.md").read_text()
    vendored = [
        p.relative_to(REFS).as_posix()
        for p in REFS.rglob("*")
        if p.is_file() and p.name not in ("PIN.md", "LICENSE-PYTORCH")
    ]
    assert vendored
    for rel in vendored:  # {h,cpp} brace groups in the prose: compare the stem and each extension
        stem, _, ext = rel.rpartition(".")
        assert stem.rsplit("/", 1)[-1] in doc and ext in doc, rel
    for needle in (
        "scripts/check_pin.py",
        "--diff",
        "src/frag_tax/pin.py",
        "check-env",
        "scripts/gen_rule_table.py",
        "write_predictions",
        "FTAX_UPDATE_GOLDEN",
        "PINNED_VERSION",
    ):
        assert needle in doc, needle
    for path in ("scripts/check_pin.py", "scripts/gen_rule_table.py", "src/frag_tax/pin.py"):
        assert (ROOT / path).is_file()
    assert (
        hasattr(pin, "PINNED_VERSION")
        and "def write_predictions" in (ROOT / "src" / "frag_tax" / "microbench" / "predict.py").read_text()
    )
