"""Architecture rules: one-way dependencies, a torch-free core, no print in library code."""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "frag_tax"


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
    "cluster": {"cluster", "config", "pin", "units"},
    "slurm": {"slurm", "cluster", "config", "units"},
    "microbench": {"microbench", "sim", "capture", "cluster", "trace", "pin", "units"},
    "cli": {
        "cli",
        "analysis",
        "sim",
        "trace",
        "bounds",
        "capture",
        "config",
        "slurm",
        "cluster",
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
    for pkg in ("sim", "bounds", "trace", "analysis", "slurm", "cluster", "config", "microbench"):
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


TORCH_FREE_CORE = (
    "trace",
    "bounds",
    "sim",
    "sim.policies",
    "analysis",
    "slurm",
    "cluster",
    "config",
    "microbench",
    "capture",
)


def test_core_packages_import_and_run_without_torch_installed() -> None:
    """Block torch/transformers/peft in a fresh interpreter, then import the core and replay a trace."""
    code = textwrap.dedent(
        f"""
        import sys
        for name in ("torch", "transformers", "peft", "accelerate"):
            sys.modules[name] = None  # any import of these now raises ImportError
        import importlib
        for pkg in {TORCH_FREE_CORE!r}:
            importlib.import_module("frag_tax." + pkg)
        import frag_tax.sim.policies
        from frag_tax.sim import NativeAllocator, ReplayOptions, replay
        from frag_tax.trace import synthetic
        res = replay(synthetic.training_like(layers=2, iters=2), NativeAllocator(""), ReplayOptions())
        assert res.peak_reserved > 0
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-800:]


def test_every_package_declares_a_deliberate_public_api() -> None:
    import importlib

    for pkg in ("trace", "bounds", "sim", "analysis", "capture", "config", "slurm"):
        mod = importlib.import_module(f"frag_tax.{pkg}")
        names = getattr(mod, "__all__", None)
        assert names, f"frag_tax.{pkg} has no __all__"
        assert all(hasattr(mod, n) for n in names)
        assert len(names) <= 16, f"frag_tax.{pkg} exports too much for a deliberate API"
