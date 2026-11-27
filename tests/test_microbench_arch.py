"""Pre-registered predictions are reproducible; module dependency direction is enforced."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from frag_tax.microbench.cases import CASES, by_name
from frag_tax.microbench.gpu_runner import compare
from frag_tax.microbench.predict import predict_case, write_predictions
from frag_tax.units import MiB

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "frag_tax"
PRED = ROOT / "predictions"


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_committed_predictions_match_the_simulator(case: object) -> None:
    committed = json.loads((PRED / f"{case.name}.json").read_text())  # type: ignore[attr-defined]
    fresh = predict_case(case)  # type: ignore[arg-type]
    assert committed["rows"] == json.loads(json.dumps(fresh["rows"]))
    assert committed["simulator"].endswith("31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457")


def test_prediction_set_is_complete(tmp_path: Path) -> None:
    paths = write_predictions(tmp_path)
    assert len(paths) == len(CASES) >= 15 and (tmp_path / "index.json").exists()
    assert {p.name for p in PRED.glob("*.json")} == {p.name for p in tmp_path.glob("*.json")}


def test_headline_numbers_are_pre_registered() -> None:
    peaks = {
        n: predict_case(by_name(n))["peak_reserved"]
        for n in (
            "devlog_small_then_large",
            "devlog_large_then_small",
            "devlog_expandable_16mib",
            "one_mib_loophole",
        )
    }
    assert peaks["devlog_small_then_large"] == 256 * MiB and peaks["devlog_large_then_small"] == 128 * MiB
    assert peaks["devlog_expandable_16mib"] == 140 * MiB and peaks["one_mib_loophole"] == 22 * MiB


def test_compare_reports_exact_differences() -> None:
    pred = predict_case(by_name("small_rounding"))
    obs = [{k: r[k] for k in ("reserved", "allocated", "active")} for r in pred["rows"]]
    assert compare(pred, obs) == []
    obs[2]["reserved"] += 512
    diffs = compare(pred, obs)
    assert len(diffs) == 1 and "op #2" in diffs[0] and "reserved" in diffs[0]


def test_bad_case_and_op() -> None:
    from frag_tax.microbench.cases import Case

    with pytest.raises(KeyError):
        by_name("nope")
    with pytest.raises(ValueError):
        predict_case(Case("x", "y", ops=({"op": "teleport"},)))


def imports_of(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


# allowed internal dependencies (package -> packages it may import); anything else is a violation
ALLOWED = {
    "trace": {"trace", "units"},
    "bounds": {"bounds", "trace", "units"},
    "sim": {"sim", "trace", "bounds", "units"},
    "analysis": {"analysis", "sim", "trace", "bounds", "units"},
    "capture": {"capture", "trace", "units"},
    "config": {"config", "capture", "units"},
    "workloads": {"workloads", "config", "capture", "trace", "units"},
    "slurm": {"slurm", "config", "units"},
    "microbench": {"microbench", "sim", "units"},
    "cli": {
        "cli",
        "analysis",
        "sim",
        "trace",
        "bounds",
        "capture",
        "config",
        "slurm",
        "workloads",
        "units",
    },
}


def test_dependencies_point_one_way() -> None:
    for pkg, allowed in ALLOWED.items():
        for py in (SRC / pkg).rglob("*.py"):
            for mod in imports_of(py):
                if mod.startswith("frag_tax."):
                    top = mod.split(".")[1]
                    assert top in allowed, f"{py.relative_to(SRC)} imports frag_tax.{top}"
    for py in SRC.rglob("*.py"):
        if "workloads" in py.parts or "cli" in py.parts:
            continue
        assert not any(m.startswith("frag_tax.workloads") for m in imports_of(py)), py


def test_core_does_not_depend_on_torch() -> None:
    for pkg in ("sim", "bounds", "trace", "analysis", "slurm", "config", "microbench"):
        for py in (SRC / pkg).rglob("*.py"):
            tops = {m.split(".")[0] for m in imports_of(py)}
            top_level_torch = [
                n
                for n in ast.parse(py.read_text()).body
                if isinstance(n, (ast.Import, ast.ImportFrom))
                and (getattr(n, "module", None) or "").split(".")[0] in {"torch", "transformers", "peft"}
            ]
            assert not top_level_torch, f"{py} imports torch at module level"
            _ = tops


def test_no_print_in_library_code() -> None:
    allowed = {SRC / "cli" / "main.py", SRC / "microbench" / "gpu_runner.py"}
    for py in SRC.rglob("*.py"):
        if py in allowed:
            continue
        for node in ast.walk(ast.parse(py.read_text())):
            assert not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print"), py
