"""The worked examples in docs/extending.md are real, tested code."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from hypothesis import given

from frag_tax.bounds.instance import Instance
from frag_tax.bounds.lower import lb0
from frag_tax.bounds.packing import best_packing
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.policy import available_policies, create_policy
from frag_tax.trace import synthetic
from frag_tax.trace.schema import Trace
from tests.strategies import traces

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "extending"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_new_policy_registers_and_replays() -> None:
    if "first_fit_arena" not in available_policies():
        load("first_fit_policy")
    pol = create_policy("first_fit_arena")
    res = replay(synthetic.training_like(layers=3, iters=4), pol, ReplayOptions(frag_samples=5))
    assert res.peak_reserved >= res.peak_allocated > 0 and pol.online
    pol.empty_cache()


@given(tr=traces(max_events=30))
def test_new_policy_respects_the_lower_bound(tr: Trace) -> None:
    from frag_tax.analysis.bounds_summary import round512 as _round512

    if "first_fit_arena" not in available_policies():
        load("first_fit_policy")
    res = replay(tr, create_policy("first_fit_arena"), ReplayOptions(frag_samples=0))
    assert res.peak_reserved >= lb0(Instance.from_trace(tr, _round512))


def test_new_lower_bound_is_valid_and_dominated() -> None:
    mod = load("lower_bound_example")

    @given(tr=traces(max_events=25))
    def prop(tr: Trace) -> None:
        inst = Instance.from_trace(tr)
        assert mod.lb_two_largest(inst) <= lb0(inst) <= best_packing(inst).peak

    prop()


def test_new_workload_runs_in_smoke_mode(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    mod = load("matmul_workload")
    cfg = mod.MatmulChurnConfig(run={"smoke": True, "steps": 6, "out_dir": str(tmp_path)})
    s = mod.run(cfg)
    assert s.workload == "matmul_churn" and s.extra["kept"] <= cfg.keep


def test_pinned_version_checker_catches_moved_code(tmp_path: Path) -> None:
    ok = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_pin.py"), str(ROOT / "refs" / "pytorch-v2.15.0")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0 and "0 problem(s)" in ok.stdout
    shifted = tmp_path / "c10" / "cuda"
    shifted.mkdir(parents=True)
    src = (ROOT / "refs" / "pytorch-v2.15.0" / "c10" / "cuda" / "CUDACachingAllocator.cpp").read_text()
    (shifted / "CUDACachingAllocator.cpp").write_text("// inserted\n" * 200 + src)  # code moved 200 lines
    bad = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_pin.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1 and "found at lines" in bad.stdout and "not found" in bad.stdout


def test_rule_table_is_up_to_date() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_rule_table.py"), "--check"], check=False
    )
    assert res.returncode == 0, "run: python scripts/gen_rule_table.py"
