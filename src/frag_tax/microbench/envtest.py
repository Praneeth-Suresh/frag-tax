"""The one-minute environment test: does this node run the capture pipeline end to end?

One GPU, about a minute. For each of three allocator settings (default, ``expandable_segments:True``,
``max_split_size_mb:128``) it allocates and frees a few tensors, reads ``memory_stats()``, records the
allocator history, writes a ``.ftrace`` trace and loads it back through the schema validation. It
also checks the PyTorch version against the pin. Anything wrong ends in a non-zero exit with a
message that names the cause and the fix.

Structure, so that all of it can be tested without a GPU:

* **Plain functions** hold every decision: API checks, expected values, comparisons, failure
  messages, the report. They take a ``torch``-like module and an :class:`Ops` object.
* **The CUDA layer** is :class:`Ops` (allocate, free, empty the cache, read the stats) with one real
  implementation, :class:`TorchOps`; tests use ``tests/fake_torch.py`` through a small adapter.
* **Processes**: ``PYTORCH_CUDA_ALLOC_CONF`` is read once, when CUDA initialises, so each setting
  runs in a fresh child process (``--child NAME``) started by the driver (no ``--child``), the way
  :mod:`frag_tax.microbench.gpu_runner` runs its cases.

``python -m frag_tax.microbench.envtest --out-dir DIR`` is what the ``ftax submit env-check`` job runs
last; its exit status is the job's.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from frag_tax.capture.convert import RingBufferOverflowError, SnapshotFormatError
from frag_tax.capture.recorder import CaptureConfig, TraceRecorder
from frag_tax.cluster import envcheck
from frag_tax.cluster.envcheck import Verdict
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.trace.io import read_trace
from frag_tax.trace.validate import TraceError
from frag_tax.units import KiB, MiB

ALLOC_CONF_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
CHECK_ENV_FILE = "check-env.json"
REPORT_FILE = "env-test.json"


@dataclass(frozen=True)
class Setting:
    """One allocator configuration to exercise."""

    name: str
    conf: str


SETTINGS: tuple[Setting, ...] = (
    Setting("default", ""),
    Setting("expandable", "expandable_segments:True"),
    Setting("max_split", "max_split_size_mb:128"),
)

#: The allocation script: ``(op, key, bytes)``. Sizes are multiples of 512 B so requested == rounded.
SCRIPT: tuple[tuple[str, str, int], ...] = (
    ("alloc", "a", 512),
    ("alloc", "b", 100 * KiB),
    ("alloc", "c", 3 * MiB),
    ("alloc", "d", 24 * MiB),
    ("free", "b", 0),
    ("alloc", "e", 1 * MiB),
    ("free", "a", 0),
    ("free", "c", 0),
    ("free", "d", 0),
    ("free", "e", 0),
    ("empty_cache", "", 0),
)

MID_SCRIPT = 5
"""Index of the op after which the snapshot is taken: blocks are live, so expandable segments exist."""

#: What each failure means and what to do. ``docs/first-cluster-session.md`` repeats this table (a test
#: checks that every code is in it).
FAILURES: dict[str, tuple[str, str]] = {
    "no_torch": (
        "PyTorch cannot be imported",
        "activate the environment that has torch (profile software section)",
    ),
    "cpu_only_torch": (
        "this PyTorch build has no CUDA support",
        "install a CUDA build of torch (uv sync --extra gpu), or load the cuda module",
    ),
    "no_gpu": (
        "no GPU is visible to the job",
        "request one (--gres / --gpus-per-node in the profile) and check CUDA_VISIBLE_DEVICES in the log",
    ),
    "cuda_unusable": (
        "torch sees a GPU but CUDA fails when used",
        "driver too old for torch's CUDA runtime, or the GPU is busy: compare nvidia-smi with check-env.json",
    ),
    "version_mismatch": (
        "the PyTorch version is not the one the simulator is pinned to",
        "stop: follow docs/bumping-pytorch.md; do not run anything else",
    ),
    "check_env_failed": (
        "frag-tax check-env produced no result",
        "read the job log above the failure; fix the import error it shows",
    ),
    "history_api_missing": (
        "torch.cuda.memory lacks a function the recorder needs",
        "this PyTorch is too old or too new for the recorder: see docs/bumping-pytorch.md",
    ),
    "history_api_changed": (
        "the memory-history API or the snapshot layout is not what the recorder expects",
        "send the log and env-test.json to the project owner; the recorder needs an update",
    ),
    "setting_not_applied": (
        "PYTORCH_CUDA_ALLOC_CONF did not take effect in the process",
        "something overrides it (a wrapper script, a module); the test cannot compare allocator settings",
    ),
    "exercise_failed": (
        "allocating tensors on the GPU failed",
        "the GPU may be shared or out of memory; check nvidia-smi in the log",
    ),
    "trace_invalid": (
        "the recorded trace did not write, load or validate",
        "send the .ftrace directory and the log to the project owner",
    ),
    "setting_crashed": (
        "the child process for one setting died",
        "read its stderr tail in env-test.json",
    ),
}


@dataclass(frozen=True)
class Failure:
    """One reason the environment test failed."""

    code: str
    message: str
    fix: str = ""
    setting: str = ""

    def render(self) -> str:
        """``code (setting): message -> fix``."""
        where = f" [{self.setting}]" if self.setting else ""
        fix = f"\n      -> {self.fix}" if self.fix else ""
        return f"FAIL  {self.code}{where}: {self.message}{fix}"


def fail(code: str, detail: str, setting: str = "") -> Failure:
    """A failure with the standard meaning and fix of ``code`` and a specific ``detail``."""
    meaning, fix = FAILURES[code]
    return Failure(code, f"{meaning}: {detail}" if detail else meaning, fix, setting)


# -- the thin CUDA layer ---------------------------------------------------------------------------
class Ops(Protocol):
    """What the allocation script needs from the device."""

    def alloc(self, key: str, nbytes: int) -> None:
        """Allocate ``nbytes`` and keep them under ``key``."""
        ...

    def free(self, key: str) -> None:
        """Release the allocation under ``key``."""
        ...

    def empty_cache(self) -> None:
        """``torch.cuda.empty_cache()`` (looked up when called, so a recorder's wrapper applies)."""
        ...

    def stats(self) -> Mapping[str, Any]:
        """``torch.cuda.memory_stats()``."""
        ...

    def touch(self) -> None:
        """Run a trivial kernel and synchronize: proves CUDA works, not just that a device is listed."""
        ...


class TorchOps:  # pragma: no cover - needs a CUDA device; its logic is the three lines each method shows
    """:class:`Ops` on a real CUDA device."""

    def __init__(self, torch: Any, device: int = 0) -> None:
        self.t = torch
        self.device = f"cuda:{device}"
        self.index = device
        self.tensors: dict[str, Any] = {}

    def alloc(self, key: str, nbytes: int) -> None:
        """``torch.empty`` of ``nbytes`` bytes."""
        self.tensors[key] = self.t.empty(nbytes, dtype=self.t.uint8, device=self.device)

    def free(self, key: str) -> None:
        """Drop the tensor; its block returns to the allocator."""
        del self.tensors[key]

    def empty_cache(self) -> None:
        """``torch.cuda.empty_cache()``."""
        self.t.cuda.empty_cache()

    def stats(self) -> Mapping[str, Any]:
        """``memory_stats`` of the device."""
        return dict(self.t.cuda.memory_stats(self.index))

    def touch(self) -> None:
        """Fill a tensor and synchronize."""
        x = self.t.ones(1024, device=self.device)
        (x * 2).sum().item()
        self.t.cuda.synchronize(self.index)


# -- checks (pure functions) -----------------------------------------------------------------------
REQUIRED_MEMORY_API = ("_record_memory_history", "_snapshot", "_set_memory_metadata", "_get_memory_metadata")
RECORD_ARGUMENTS = ("enabled", "context", "stacks", "max_entries", "clear_history")


def check_cuda(torch: Any) -> list[Failure]:
    """Torch imports, was built with CUDA, sees a GPU and can use it."""
    if torch is None:
        return [fail("no_torch", "")]
    ver = getattr(torch, "version", None)
    if getattr(ver, "cuda", "present") is None:
        return [
            fail(
                "cpu_only_torch",
                f"torch {getattr(torch, '__version__', '?')} reports torch.version.cuda = None",
            )
        ]
    cuda = getattr(torch, "cuda", None)
    try:
        available = bool(cuda.is_available()) if cuda is not None else False
    except Exception as e:  # a broken driver can raise here
        return [fail("cuda_unusable", f"torch.cuda.is_available() raised {type(e).__name__}: {e}")]
    if not available:
        hidden = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
        built = getattr(ver, "cuda", "?")
        return [
            fail(
                "no_gpu",
                f"is_available() is False (CUDA_VISIBLE_DEVICES={hidden}, torch built for CUDA {built})",
            )
        ]
    return []


def check_memory_api(torch: Any) -> list[Failure]:
    """The functions the recorder uses exist, and ``_record_memory_history`` still takes its arguments."""
    mem = getattr(getattr(torch, "cuda", None), "memory", None)
    if mem is None:
        return [fail("history_api_missing", "torch.cuda.memory does not exist")]
    missing = [n for n in REQUIRED_MEMORY_API if not callable(getattr(mem, n, None))]
    if not callable(getattr(getattr(torch, "cuda", None), "memory_stats", None)):
        missing.append("torch.cuda.memory_stats")
    if missing:
        return [fail("history_api_missing", ", ".join(missing))]
    fn = getattr(mem, "_record_memory_history_impl", None) or mem._record_memory_history
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return []  # not inspectable: the real call in the exercise decides
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return []
    lost = [a for a in RECORD_ARGUMENTS if a not in params]
    return (
        [fail("history_api_changed", f"_record_memory_history lost the argument(s) {', '.join(lost)}")]
        if lost
        else []
    )


def normalise_conf(conf: str) -> str:
    """The allocator keeps the string without spaces; compare it the same way."""
    return "".join(conf.split())


def check_setting_applied(
    setting: Setting, snapshot: Mapping[str, Any], stats: Mapping[str, Any]
) -> list[Failure]:
    """The process really runs with the requested allocator setting.

    Reads the settings the allocator reports in its snapshot, and one behavioural effect: expandable
    segments show up as expandable segments, and ``max_split_size_mb:128`` as ``max_split_size``.
    """
    reported = normalise_conf(
        str((snapshot.get("allocator_settings") or {}).get("PYTORCH_CUDA_ALLOC_CONF", ""))
    )
    want = normalise_conf(setting.conf)
    out = []
    if reported != want:
        out.append(
            fail(
                "setting_not_applied", f"expected {want!r}, the allocator reports {reported!r}", setting.name
            )
        )
    expandable = [s for s in snapshot.get("segments", []) if s.get("is_expandable")]
    if "expandable_segments:True" in want and not expandable:
        out.append(fail("setting_not_applied", "no expandable segment exists after allocating", setting.name))
    if "expandable_segments" not in want and expandable:
        out.append(
            fail("setting_not_applied", "expandable segments are active but were not requested", setting.name)
        )
    if "max_split_size_mb:128" in want and "max_split_size" in stats and stats["max_split_size"] != 128 * MiB:
        out.append(
            fail(
                "setting_not_applied",
                f"max_split_size is {stats['max_split_size']}, expected {128 * MiB}",
                setting.name,
            )
        )
    return out


def run_script(ops: Ops, step: Callable[[int], None] | None = None) -> list[dict[str, int]]:
    """Execute :data:`SCRIPT`; return ``reserved``/``allocated``/``active`` bytes after each op."""
    rows = []
    for i, (op, key, nbytes) in enumerate(SCRIPT):
        if op == "alloc":
            ops.alloc(key, nbytes)
        elif op == "free":
            ops.free(key)
        else:
            ops.empty_cache()
        st = ops.stats()
        rows.append(
            {
                "reserved": int(st["reserved_bytes.all.current"]),
                "allocated": int(st["allocated_bytes.all.current"]),
                "active": int(st["active_bytes.all.current"]),
            }
        )
        if step:
            step(i)
    return rows


def simulate_script(conf: str) -> list[dict[str, int]]:
    """What the simulator predicts for :data:`SCRIPT` under ``conf`` (the same rows as :func:`run_script`)."""
    sim = NativeAllocator(conf, DeviceModel())
    handles: dict[str, int] = {}
    rows = []
    for op, key, nbytes in SCRIPT:
        if op == "alloc":
            handles[key] = sim.malloc(nbytes, 0)
        elif op == "free":
            sim.free(handles.pop(key))
        else:
            sim.empty_cache()
        st = sim.memory_stats()
        rows.append(
            {
                "reserved": st["reserved_bytes.all.current"],
                "allocated": st["allocated_bytes.all.current"],
                "active": st["active_bytes.all.current"],
            }
        )
    return rows


def diff_rows(observed: Sequence[Mapping[str, int]], predicted: Sequence[Mapping[str, int]]) -> list[str]:
    """Human-readable differences between the observed and predicted rows (empty = identical)."""
    out = []
    for i, (o, p) in enumerate(zip(observed, predicted, strict=True)):
        op = SCRIPT[i]
        for key in ("reserved", "allocated", "active"):
            if o[key] != p[key]:
                out.append(f"op #{i} {op[0]} {op[1]}: {key} observed {o[key]}, simulator predicts {p[key]}")
    return out


def expected_allocated(rows: Sequence[Mapping[str, int]]) -> list[str]:
    """Hand-derived invariants that need no simulator: allocated bytes are the live requests (every size
    in the script is a multiple of 512 B), and nothing is allocated or reserved after the last free +
    ``empty_cache``."""
    live: dict[str, int] = {}
    out = []
    for i, (op, key, nbytes) in enumerate(SCRIPT):
        if op == "alloc":
            live[key] = nbytes
        elif op == "free":
            live.pop(key)
        want = sum(live.values())
        if rows[i]["allocated"] != want:
            out.append(f"op #{i}: allocated {rows[i]['allocated']} B, expected {want} B")
    if rows[-1]["reserved"] != 0:
        out.append(f"after the final empty_cache {rows[-1]['reserved']} B are still reserved (expected 0)")
    return out


# -- one setting, in this process ------------------------------------------------------------------
@dataclass
class SettingReport:
    """Everything observed for one allocator setting."""

    setting: str
    conf: str
    rows: list[dict[str, int]] = field(default_factory=list)
    predicted_rows: list[dict[str, int]] = field(default_factory=list)
    simulator_differences: list[str] = field(default_factory=list)
    invariant_problems: list[str] = field(default_factory=list)
    trace_path: str | None = None
    trace_events: int | None = None
    replay_check: str = "not run"
    stats: dict[str, Any] = field(default_factory=dict)
    failures: list[Failure] = field(default_factory=list)


Observation = tuple[list[dict[str, int]], dict[str, Any], Mapping[str, Any]]


def _record_trace(
    torch: Any, ops: Ops, setting: Setting, trace_dir: Path, report: SettingReport
) -> Observation | None:
    """Run the script under a :class:`TraceRecorder`, save the trace and load it back.

    Returns the rows plus a snapshot and the stats taken mid-script (while blocks are live), or
    ``None`` after adding the failure to ``report``.
    """
    name = setting.name
    rec = TraceRecorder(CaptureConfig(max_entries=100_000, checkpoint_every=1), torch, {"envtest": name})
    mid: dict[str, Any] = {}

    def step(i: int) -> None:
        rec.step(i)
        if i == MID_SCRIPT:
            mid["snapshot"] = torch.cuda.memory._snapshot()
            mid["stats"] = dict(ops.stats())

    try:
        with rec:
            rows = run_script(ops, step=step)
    except (TypeError, AttributeError) as e:
        report.failures.append(fail("history_api_changed", f"{type(e).__name__}: {e}", name))
        return None
    except SnapshotFormatError as e:
        report.failures.append(fail("history_api_changed", str(e), name))
        return None
    except RingBufferOverflowError as e:
        report.failures.append(fail("trace_invalid", str(e), name))
        return None
    path = trace_dir / f"envtest_{name}.ftrace"
    try:
        rec.save(path)
        loaded = read_trace(path)  # schema version, column types and validity rules
    except (TraceError, OSError, ValueError, KeyError) as e:
        report.failures.append(fail("trace_invalid", f"{type(e).__name__}: {e}", name))
        return None
    report.trace_path = str(path)
    report.trace_events = len(loaded.events)
    if not loaded.events:
        report.failures.append(fail("trace_invalid", "the recorded trace has no events", name))
        return None
    try:  # a first comparison of simulator and device; informational: the micro-benchmarks are the test
        res = replay(loaded, NativeAllocator(setting.conf), ReplayOptions(validate=True))
        report.replay_check = (
            "ok"
            if res.mismatch is None
            else f"DIFFERS: {res.mismatch.what} at event {res.mismatch.event_index}"
        )
    except Exception as e:  # any replay problem is reported, never raised from here
        report.replay_check = f"error: {type(e).__name__}: {e}"
    return rows, mid["snapshot"], mid["stats"]


def run_setting(setting: Setting, torch: Any, ops: Ops | None, out_dir: Path) -> SettingReport:
    """Exercise one allocator setting in this process and collect the report (does not exit).

    ``ops`` may be ``None`` only when CUDA is unusable: the checks then report why and nothing runs.
    """
    rep = SettingReport(setting.name, setting.conf)
    pre = check_cuda(torch) or check_memory_api(torch)
    if pre or ops is None:
        rep.failures += [Failure(f.code, f.message, f.fix, setting.name) for f in pre]
        return rep
    try:
        ops.touch()
        obs = _record_trace(torch, ops, setting, out_dir, rep)
        final_stats = dict(ops.stats())
    except Exception as e:  # CUDA errors surface as RuntimeError and friends
        rep.failures.append(fail("exercise_failed", f"{type(e).__name__}: {e}", setting.name))
        return rep
    rep.stats = {
        k: v
        for k, v in final_stats.items()
        if k.endswith(".all.current") or k in ("max_split_size", "num_ooms")
    }
    if obs is None:
        return rep
    rows, snapshot, mid_stats = obs
    rep.rows = rows
    rep.predicted_rows = simulate_script(setting.conf)
    rep.simulator_differences = diff_rows(rows, rep.predicted_rows)
    rep.invariant_problems = expected_allocated(rows)
    if rep.invariant_problems:
        rep.failures.append(fail("exercise_failed", "; ".join(rep.invariant_problems[:3]), setting.name))
    rep.failures += check_setting_applied(setting, snapshot, mid_stats)
    return rep


def settings_by_name(name: str) -> Setting:
    """The setting called ``name``."""
    for s in SETTINGS:
        if s.name == name:
            return s
    raise KeyError(f"unknown setting {name!r}; choose from {[s.name for s in SETTINGS]}")


# -- the driver ------------------------------------------------------------------------------------
Runner = Callable[[Sequence[str], Mapping[str, str]], "subprocess.CompletedProcess[str]"]


def _run_child(cmd: Sequence[str], env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), env=dict(env), capture_output=True, text=True, check=False)


def child_env(setting: Setting, base: Mapping[str, str]) -> dict[str, str]:
    """The environment of a setting's child: both allocator variables cleared, then set for the setting."""
    env = {k: v for k, v in base.items() if k not in ALLOC_CONF_VARS}
    if setting.conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = setting.conf
    return env


def check_version(out_dir: Path) -> tuple[dict[str, Any], list[Failure]]:
    """Read ``check-env.json`` (written by the job's ``check-env`` step; computed here if absent)."""
    path = out_dir / CHECK_ENV_FILE
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            return {}, [fail("check_env_failed", f"{path} is not valid JSON ({e})")]
    else:
        facts, cmp, _ = envcheck.run_check()
        data = envcheck.to_dict(facts, cmp)
        path.write_text(json.dumps(data, indent=2) + "\n")
    verdict = data.get("verdict")
    if verdict is None:
        return data, [fail("check_env_failed", f"{path} has no verdict")]
    if verdict == Verdict.MISMATCH.value:
        why = "; ".join(data.get("reasons", [])) or "see check-env.json"
        return data, [fail("version_mismatch", why)]
    return data, []


def job_info(environ: Mapping[str, str]) -> dict[str, str]:
    """Slurm facts worth keeping in the report (no user names)."""
    keys = (
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_JOB_PARTITION",
        "SLURMD_NODENAME",
        "SLURM_GPUS_ON_NODE",
        "CUDA_VISIBLE_DEVICES",
    )
    return {k: environ[k] for k in keys if k in environ}


def run_driver(
    out_dir: Path,
    *,
    runner: Runner | None = None,
    python: str = sys.executable,
    environ: Mapping[str, str] | None = None,
    settings: Sequence[Setting] = SETTINGS,
) -> tuple[dict[str, Any], list[Failure]]:
    """Run every setting in its own process, add the version check, write ``env-test.json``."""
    env = dict(os.environ if environ is None else environ)
    runner = runner or _run_child
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for stale in [*out_dir.glob("setting-*.json"), out_dir / REPORT_FILE]:
        stale.unlink(
            missing_ok=True
        )  # a reused directory must not let an old result stand in for a crashed child
    check, failures = check_version(out_dir)
    reports: dict[str, Any] = {}
    for s in settings:
        cmd = [python, "-m", "frag_tax.microbench.envtest", "--child", s.name, "--out-dir", str(out_dir)]
        proc = runner(cmd, child_env(s, env))
        result_file = out_dir / f"setting-{s.name}.json"
        if result_file.is_file():
            data = json.loads(result_file.read_text())
            reports[s.name] = data
            failures += [Failure(**f) for f in data.get("failures", [])]
        else:
            tail = (proc.stderr or proc.stdout or "").strip()[-600:]
            failures.append(fail("setting_crashed", f"exit status {proc.returncode}: {tail}", s.name))
            reports[s.name] = {"setting": s.name, "conf": s.conf, "crashed": True, "stderr_tail": tail}
    report = {
        "passed": not failures,
        "failures": [asdict(f) for f in failures],
        "job": job_info(env),
        "check_env": {k: check.get(k) for k in ("verdict", "reasons", "pinned")},
        "settings": reports,
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report, failures


def render_summary(report: Mapping[str, Any], failures: Sequence[Failure]) -> str:
    """The text printed at the end of the job: one line per setting, then PASS or the failures."""
    lines = ["== environment test =="]
    check = report.get("check_env") or {}
    lines.append(f"PyTorch vs pin: {check.get('verdict', 'unknown')}")
    for name, s in report.get("settings", {}).items():
        if s.get("crashed"):
            lines.append(f"{name:11} crashed")
            continue
        ok = not s.get("failures")
        sim = (
            "simulator agrees"
            if not s.get("simulator_differences")
            else f"simulator DIFFERS in {len(s['simulator_differences'])} value(s)"
        )
        state = "ok" if ok else "FAILED"
        lines.append(
            f"{name:11} {state:6} events={s.get('trace_events')} replay={s.get('replay_check')} {sim}"
        )
        for d in (s.get("simulator_differences") or [])[:3]:
            lines.append(f"            {d}")
    lines.append("")
    if failures:
        lines += [f.render() for f in failures]
        n = len(failures)
        lines.append(
            f"ENVIRONMENT TEST FAILED ({n} problem(s)): run nothing else (see first-cluster-session.md)"
        )
    else:
        checks = [str(s.get("replay_check", "")) for s in report["settings"].values()]
        differs = any(s.get("simulator_differences") for s in report["settings"].values()) or any(
            c.startswith("DIFFERS") for c in checks
        )
        lines.append("ENVIRONMENT TEST PASSED")
        if differs:
            lines.append(
                "note: the simulator differs from the device: run the micro-benchmarks before any workload"
            )
        if any(c.startswith("error") for c in checks):
            lines.append(
                "note: the simulator could not replay a recorded trace (replay=error): send env-test.json"
            )
    return "\n".join(lines)


# -- entry point -----------------------------------------------------------------------------------
def child_main(name: str, out_dir: Path, torch: Any, ops: Ops | None) -> int:
    """One setting in this process. Writes ``setting-NAME.json``; exit status 1 when it failed."""
    setting = settings_by_name(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_setting(setting, torch, ops, out_dir)
    (out_dir / f"setting-{name}.json").write_text(json.dumps(asdict(rep), indent=2, default=str) + "\n")
    for f in rep.failures:
        sys.stderr.write(f.render() + "\n")
    return 1 if rep.failures else 0


def main(argv: list[str] | None = None) -> int:
    """Driver (no ``--child``) or one setting in a fresh process (``--child NAME``)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--child", default=None, help="run one setting in this process (used by the driver)")
    args = ap.parse_args(argv)
    if args.child:  # pragma: no cover - the real torch and a CUDA device
        torch = envcheck._import_torch()
        ops = TorchOps(torch) if torch is not None and not check_cuda(torch) else None
        return child_main(args.child, args.out_dir, torch, ops)
    report, failures = run_driver(args.out_dir)
    sys.stdout.write(render_summary(report, failures) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
