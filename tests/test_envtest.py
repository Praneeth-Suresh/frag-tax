"""The one-minute environment test: success on a fake torch, and every failure it must report."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from frag_tax.capture.recorder import TraceRecorder
from frag_tax.cluster import envcheck
from frag_tax.microbench import envtest as et
from frag_tax.microbench.envtest import FAILURES, SCRIPT, SETTINGS, Failure, Setting
from frag_tax.pin import PINNED_COMMIT, PINNED_VERSION
from frag_tax.trace.io import verify_checksums
from frag_tax.trace.schema import EventKind
from frag_tax.units import MiB
from tests.fake_torch import FakeTorch

DEFAULT, EXPANDABLE, MAX_SPLIT = SETTINGS


class FakeOps:
    """:class:`envtest.Ops` on a ``FakeTorch`` (the native simulator behind torch's interface)."""

    def __init__(
        self, ft: FakeTorch, *, leak: bool = False, extra_reserved: dict[int, int] | None = None
    ) -> None:
        self.ft = ft
        self.handles: dict[str, int] = {}
        self.leak = leak
        self.extra = extra_reserved or {}
        self.calls = 0

    def alloc(self, key: str, nbytes: int) -> None:
        self.handles[key] = self.ft.malloc(nbytes)

    def free(self, key: str) -> None:
        if self.leak and key == "a":
            return  # a buggy allocator that never releases the first block
        self.ft.mem.free(self.handles.pop(key))

    def empty_cache(self) -> None:
        self.ft.cuda.empty_cache()

    def stats(self) -> Mapping[str, Any]:
        st = dict(self.ft.cuda.memory_stats())
        st["reserved_bytes.all.current"] += self.extra.get(self.calls // 2, 0)
        self.calls += 1
        return st

    def touch(self) -> None:
        return None


def mem(ft: FakeTorch) -> Any:
    """The fake ``torch.cuda.memory`` as ``Any``: tests replace its functions to simulate API changes."""
    return ft.mem


def fake(conf: str = "") -> FakeTorch:
    ft = FakeTorch(conf)
    ft.__dict__["__version__"] = PINNED_VERSION
    ft.version = SimpleNamespace(git_version=PINNED_COMMIT, cuda="12.4")
    return ft


def run(setting: Setting, tmp: Path, ft: FakeTorch | None = None, ops: Any = None) -> et.SettingReport:
    ft = ft or fake(setting.conf)
    return et.run_setting(setting, ft, ops or FakeOps(ft), tmp)


def codes(rep: et.SettingReport) -> list[str]:
    return [f.code for f in rep.failures]


# -- success: numbers derived by hand from the allocator source -----------------------------------------------
def test_default_setting_passes_with_hand_derived_numbers(tmp_path: Path) -> None:
    rep = run(DEFAULT, tmp_path)
    assert rep.failures == [] and rep.replay_check == "ok" and rep.simulator_differences == []
    reserved = [r["reserved"] for r in rep.rows]
    # 512 B and 100 KiB share one 2 MiB small segment; 3 MiB takes a 20 MiB segment (1-10 MiB requests,
    # CUDACachingAllocator.cpp:3857-3865); 24 MiB is already a multiple of 2 MiB; a 1 MiB request is small.
    assert reserved[:6] == [2 * MiB, 2 * MiB, 22 * MiB, 46 * MiB, 46 * MiB, 46 * MiB]
    assert [r["allocated"] for r in rep.rows][:4] == [
        512,
        512 + 102400,
        512 + 102400 + 3 * MiB,
        512 + 102400 + 3 * MiB + 24 * MiB,
    ]
    assert reserved[-1] == 0 and rep.rows[-1]["allocated"] == 0  # everything freed, then empty_cache
    assert len(rep.rows) == len(SCRIPT)


def test_expandable_setting_maps_pages(tmp_path: Path) -> None:
    rep = run(EXPANDABLE, tmp_path)
    assert rep.failures == [] and rep.replay_check == "ok"
    reserved = [r["reserved"] for r in rep.rows]
    # 3 MiB maps one 20 MiB page; the 24 MiB request reuses its 17 MiB free tail and maps one more page
    # (find_expandable_block / try_allocate_expandable_block): 2 + 20 + 20 MiB, not 2 + 20 + 24.
    assert reserved[:4] == [2 * MiB, 2 * MiB, 22 * MiB, 42 * MiB] and reserved[-1] == 0


def test_max_split_setting_behaves_like_default_below_128_mib(tmp_path: Path) -> None:
    a, b = run(MAX_SPLIT, tmp_path), run(DEFAULT, tmp_path)
    assert a.failures == [] and a.rows == b.rows


def test_each_setting_writes_a_valid_trace_with_checksums(tmp_path: Path) -> None:
    for s in SETTINGS:
        rep = run(s, tmp_path)
        assert rep.trace_path == str(tmp_path / f"envtest_{s.name}.ftrace") and rep.trace_events
        assert verify_checksums(rep.trace_path) == []
        assert rep.stats["reserved_bytes.all.current"] == 0


def test_setting_conf_strings_are_the_ones_the_task_names() -> None:
    assert [(s.name, s.conf) for s in SETTINGS] == [
        ("default", ""),
        ("expandable", "expandable_segments:True"),
        ("max_split", "max_split_size_mb:128"),
    ]
    assert et.settings_by_name("expandable") is EXPANDABLE
    with pytest.raises(KeyError, match="choose from"):
        et.settings_by_name("nope")


def test_script_and_simulator_prediction_helpers() -> None:
    sim = et.simulate_script("")
    assert len(sim) == len(SCRIPT) and sim[3]["reserved"] == 46 * MiB
    assert et.diff_rows(sim, sim) == []
    other = [dict(r) for r in sim]
    other[3]["reserved"] += 1
    other[4]["allocated"] += 2
    d = et.diff_rows(other, sim)
    assert d == [
        "op #3 alloc d: reserved observed 48234497, simulator predicts 48234496",
        "op #4 free b: allocated observed "
        + str(sim[4]["allocated"] + 2)
        + ", simulator predicts "
        + str(sim[4]["allocated"]),
    ]
    assert et.expected_allocated(sim) == []
    broken = [dict(r) for r in sim]
    broken[1]["allocated"] = 0
    broken[-1]["reserved"] = 5
    probs = et.expected_allocated(broken)
    assert probs[0].startswith("op #1: allocated 0 B, expected 102912 B") and "still reserved" in probs[-1]


# -- failures that need no allocation: the GPU and the API ------------------------------------------------------------
def test_no_torch(tmp_path: Path) -> None:
    rep = et.run_setting(DEFAULT, None, None, tmp_path)
    assert (
        codes(rep) == ["no_torch"]
        and rep.failures[0].setting == "default"
        and "environment that has torch" in rep.failures[0].fix
    )


def test_cpu_only_torch(tmp_path: Path) -> None:
    ft = fake()
    ft.version = SimpleNamespace(git_version=PINNED_COMMIT, cuda=None)
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["cpu_only_torch"] and "version.cuda = None" in rep.failures[0].message


def test_no_gpu_names_the_visibility_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    ft = fake()
    ft.cuda.is_available = lambda: False
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["no_gpu"]
    assert (
        "CUDA_VISIBLE_DEVICES=," in rep.failures[0].message
        and "built for CUDA 12.4" in rep.failures[0].message
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert "<unset>" in et.check_cuda(ft)[0].message
    ft.cuda = None  # type: ignore[assignment]
    assert et.check_cuda(ft)[0].code == "no_gpu"


def test_cuda_unusable_when_the_query_raises(tmp_path: Path) -> None:
    ft = fake()

    def boom() -> bool:
        raise RuntimeError("CUDA driver version is insufficient for CUDA runtime version")

    ft.cuda.is_available = boom
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["cuda_unusable"] and "insufficient" in rep.failures[0].message


def test_cuda_failure_during_use_is_an_exercise_failure(tmp_path: Path) -> None:
    ft = fake()
    ops = FakeOps(ft)

    def touch() -> None:
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    setattr(ops, "touch", touch)
    rep = et.run_setting(DEFAULT, ft, ops, tmp_path)
    assert codes(rep) == ["exercise_failed"] and "illegal memory access" in rep.failures[0].message


def test_missing_memory_history_functions(tmp_path: Path) -> None:
    ft = fake()
    mem(ft)._snapshot = None  # exists, but is not callable
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["history_api_missing"] and "_snapshot" in rep.failures[0].message
    no_mem = fake()
    no_mem.cuda.memory = None
    assert et.check_memory_api(no_mem)[0].message.endswith("torch.cuda.memory does not exist")
    no_stats = fake()
    no_stats.cuda.memory_stats = None
    assert "torch.cuda.memory_stats" in et.check_memory_api(no_stats)[0].message


class Opaque:
    """A callable for which ``inspect.signature`` raises."""

    __signature__ = "not a signature"

    def __call__(self, *args: Any) -> None:
        return None


def test_changed_record_signature(tmp_path: Path) -> None:
    ft = fake()

    def impl(enabled: str | None = "all", context: str | None = None, max_entries: int = 1) -> None:
        return None

    mem(ft)._record_memory_history_impl = impl
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["history_api_changed"]
    assert "stacks, clear_history" in rep.failures[0].message
    ok = fake()
    mem(ok)._record_memory_history_impl = lambda enabled, context, stacks, max_entries, clear_history: None
    assert et.check_memory_api(ok) == []
    mem(ok)._record_memory_history_impl = lambda *a, **k: None
    assert et.check_memory_api(ok) == []  # **kwargs accepts anything: the real call decides
    mem(ok)._record_memory_history_impl = Opaque()  # a callable whose signature cannot be read
    assert et.check_memory_api(ok) == []


def test_recording_call_rejected_at_run_time(tmp_path: Path) -> None:
    ft = fake()

    def rejects(**kw: Any) -> None:
        raise TypeError("_record_memory_history() got an unexpected keyword argument 'clear_history'")

    mem(ft)._record_memory_history = rejects
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["history_api_changed"] and "unexpected keyword argument" in rep.failures[0].message


def test_snapshot_layout_changed(tmp_path: Path) -> None:
    ft = fake()
    orig = ft.mem._snapshot
    mem(ft)._snapshot = lambda: {k: v for k, v in orig().items() if k != "device_traces"}
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft), tmp_path)
    assert codes(rep) == ["history_api_changed"] and "device_traces" in rep.failures[0].message


# -- failures about the trace --------------------------------------------------------------------------------------------------
def test_trace_that_does_not_load_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig = TraceRecorder.save

    def truncating(self: TraceRecorder, path: str | Path) -> Path:
        out = orig(self, path)
        (out / "events.parquet").write_bytes(b"PAR1 cut short")
        return out

    monkeypatch.setattr(TraceRecorder, "save", truncating)
    rep = run(DEFAULT, tmp_path)
    assert codes(rep) == ["trace_invalid"] and rep.trace_path is None


def test_trace_failing_schema_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from frag_tax.trace.validate import TraceError

    def reject(path: Path) -> Any:
        raise TraceError("trace schema version 7 is not supported (this build reads 1)")

    monkeypatch.setattr("frag_tax.microbench.envtest.read_trace", reject)
    rep = run(DEFAULT, tmp_path)
    assert codes(rep) == ["trace_invalid"] and "schema version 7" in rep.failures[0].message


def test_ring_buffer_overflow_and_empty_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from frag_tax.capture.convert import RingBufferOverflowError
    from frag_tax.trace.schema import Trace

    class Overflow(TraceRecorder):
        def stop(self) -> Any:
            raise RingBufferOverflowError("allocator history holds 5 entries = max_entries (5)")

    monkeypatch.setattr("frag_tax.microbench.envtest.TraceRecorder", Overflow)
    assert codes(run(DEFAULT, tmp_path)) == ["trace_invalid"]
    monkeypatch.undo()
    monkeypatch.setattr("frag_tax.microbench.envtest.read_trace", lambda p: Trace())
    rep = run(DEFAULT, tmp_path)
    assert codes(rep) == ["trace_invalid"] and "no events" in rep.failures[0].message


def test_replay_problems_are_reported_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*a: Any, **k: Any) -> Any:
        raise RuntimeError("replay bug")

    monkeypatch.setattr("frag_tax.microbench.envtest.replay", explode)
    rep = run(DEFAULT, tmp_path)
    assert rep.failures == [] and rep.replay_check == "error: RuntimeError: replay bug"


# -- failures about what the allocator did ----------------------------------------------------------------------------------------------
def test_setting_not_applied(tmp_path: Path) -> None:
    ft = fake("")  # the process runs with the default allocator ...
    rep = et.run_setting(
        EXPANDABLE, ft, FakeOps(ft), tmp_path
    )  # ... but the test asked for expandable segments
    assert codes(rep) == ["setting_not_applied", "setting_not_applied"]
    assert (
        "the allocator reports ''" in rep.failures[0].message
        and "no expandable segment" in rep.failures[1].message
    )
    ft2 = fake("expandable_segments:True")
    rep = et.run_setting(DEFAULT, ft2, FakeOps(ft2), tmp_path)  # the other way round
    assert "expandable segments are active but were not requested" in " ".join(
        f.message for f in rep.failures
    )


def test_max_split_size_is_checked_when_reported() -> None:
    snap = {"allocator_settings": {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}, "segments": []}
    assert et.check_setting_applied(MAX_SPLIT, snap, {"max_split_size": 128 * MiB}) == []
    assert et.check_setting_applied(MAX_SPLIT, snap, {}) == []
    bad = et.check_setting_applied(MAX_SPLIT, snap, {"max_split_size": 2**63})
    assert bad[0].code == "setting_not_applied" and "expected 134217728" in bad[0].message
    spaced = {"allocator_settings": {"PYTORCH_CUDA_ALLOC_CONF": " max_split_size_mb : 128 "}, "segments": []}
    assert et.check_setting_applied(MAX_SPLIT, spaced, {}) == []  # the allocator strips spaces; so do we


def test_a_leaking_allocator_is_caught_by_the_invariants(tmp_path: Path) -> None:
    ft = fake()
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft, leak=True), tmp_path)
    assert (
        "exercise_failed" in codes(rep) and "allocated" in rep.failures[0].message and rep.invariant_problems
    )


def test_disagreement_with_the_simulator_is_reported_but_is_not_a_failure(tmp_path: Path) -> None:
    ft = fake()
    rep = et.run_setting(DEFAULT, ft, FakeOps(ft, extra_reserved={3: 2 * MiB}), tmp_path)
    assert rep.failures == [] and rep.simulator_differences
    assert (
        "reserved observed" in rep.simulator_differences[0]
        and "simulator predicts" in rep.simulator_differences[0]
    )


# -- the driver ---------------------------------------------------------------------------------------------------------------------------------
def write_check_env(out: Path, verdict: str = "MATCH", reasons: Sequence[str] = ()) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / et.CHECK_ENV_FILE).write_text(
        json.dumps(
            {
                "verdict": verdict,
                "reasons": list(reasons),
                "pinned": {"version": PINNED_VERSION, "commit": PINNED_COMMIT},
            }
        )
    )


class ChildRunner:
    """Runs the children in this process on a ``FakeTorch`` whose allocator setting is the child's environment."""

    def __init__(self, out: Path, crash: set[str] = frozenset(), fake_for: Any = None) -> None:  # type: ignore[assignment]
        self.out, self.crash = out, crash
        self.seen: list[tuple[list[str], dict[str, str]]] = []
        self.fake_for = fake_for or (lambda conf: fake(conf))

    def __call__(self, cmd: Sequence[str], env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        self.seen.append((list(cmd), dict(env)))
        name = cmd[cmd.index("--child") + 1]
        if name in self.crash:
            return subprocess.CompletedProcess(list(cmd), -11, "", "Segmentation fault (core dumped)\n" * 40)
        conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
        ft = self.fake_for(conf)
        rc = et.child_main(name, self.out, ft, FakeOps(ft))
        return subprocess.CompletedProcess(list(cmd), rc, "", "")


def test_driver_success_writes_the_report(tmp_path: Path) -> None:
    write_check_env(tmp_path)
    runner = ChildRunner(tmp_path)
    env = {
        "SLURM_JOB_ID": "4242",
        "SLURMD_NODENAME": "node007",
        "PYTORCH_CUDA_ALLOC_CONF": "stale",
        "PYTORCH_ALLOC_CONF": "stale",
        "HOME": "/h",
    }
    report, failures = et.run_driver(tmp_path, runner=runner, python="python-x", environ=env)
    assert (
        failures == []
        and report["passed"] is True
        and set(report["settings"]) == {"default", "expandable", "max_split"}
    )
    assert report["job"] == {"SLURM_JOB_ID": "4242", "SLURMD_NODENAME": "node007"}
    assert report["check_env"]["verdict"] == "MATCH"
    assert json.loads((tmp_path / et.REPORT_FILE).read_text())["passed"] is True
    # one fresh process per setting, with the allocator variables cleared and then set for that setting
    assert [c[0][:4] for c in runner.seen] == [
        ["python-x", "-m", "frag_tax.microbench.envtest", "--child"]
    ] * 3
    confs = [(e.get("PYTORCH_CUDA_ALLOC_CONF"), "PYTORCH_ALLOC_CONF" in e, e["HOME"]) for _, e in runner.seen]
    assert confs == [
        (None, False, "/h"),
        ("expandable_segments:True", False, "/h"),
        ("max_split_size_mb:128", False, "/h"),
    ]
    for s in SETTINGS:
        assert (tmp_path / f"envtest_{s.name}.ftrace" / "SHA256SUMS").is_file()
    text = et.render_summary(report, failures)
    assert (
        "ENVIRONMENT TEST PASSED" in text
        and "PyTorch vs pin: MATCH" in text
        and text.count("simulator agrees") == 3
    )


def test_driver_reports_a_version_mismatch_and_still_runs_the_settings(tmp_path: Path) -> None:
    write_check_env(tmp_path, "MISMATCH", ["torch 2.16.0 has another minor version than the pinned 2.15.0"])
    report, failures = et.run_driver(tmp_path, runner=ChildRunner(tmp_path), environ={})
    assert [f.code for f in failures] == ["version_mismatch"] and report["passed"] is False
    assert "another minor version" in failures[0].message and "bumping-pytorch.md" in failures[0].fix
    assert len(report["settings"]) == 3  # the rest of the evidence is still collected
    text = et.render_summary(report, failures)
    assert "FAIL  version_mismatch" in text and "ENVIRONMENT TEST FAILED (1 problem(s))" in text


def test_a_minor_mismatch_does_not_fail_the_test(tmp_path: Path) -> None:
    write_check_env(tmp_path, "MINOR MISMATCH", ["patch release 1 differs from the pinned 0"])
    report, failures = et.run_driver(tmp_path, runner=ChildRunner(tmp_path), environ={})
    assert failures == [] and report["check_env"]["verdict"] == "MINOR MISMATCH"


def test_a_crashing_child_is_reported_with_its_stderr(tmp_path: Path) -> None:
    write_check_env(tmp_path)
    report, failures = et.run_driver(tmp_path, runner=ChildRunner(tmp_path, crash={"expandable"}), environ={})
    assert [(f.code, f.setting) for f in failures] == [("setting_crashed", "expandable")]
    assert "exit status -11" in failures[0].message and "Segmentation fault" in failures[0].message
    assert (
        report["settings"]["expandable"]["crashed"] is True
        and len(report["settings"]["expandable"]["stderr_tail"]) <= 600
    )
    assert "expandable  crashed" in et.render_summary(report, failures)


def test_child_failures_reach_the_driver_report(tmp_path: Path) -> None:
    write_check_env(tmp_path)

    def no_gpu(conf: str) -> FakeTorch:
        ft = fake(conf)
        ft.cuda.is_available = lambda: False
        return ft

    report, failures = et.run_driver(tmp_path, runner=ChildRunner(tmp_path, fake_for=no_gpu), environ={})
    assert [f.code for f in failures] == ["no_gpu"] * 3 and [f.setting for f in failures] == [
        "default",
        "expandable",
        "max_split",
    ]
    assert report["settings"]["default"]["failures"][0]["code"] == "no_gpu"
    text = et.render_summary(report, failures)
    assert text.count("FAIL  no_gpu") == 3 and "-> request one" in text


def test_check_env_result_missing_unreadable_or_without_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(envcheck, "_import_torch", lambda: fake())
    monkeypatch.setattr(envcheck, "_run", lambda cmd: None)
    data, fails = et.check_version(tmp_path)  # absent: computed here and written for the record
    assert (
        fails == []
        and data["verdict"] == "MATCH"
        and json.loads((tmp_path / et.CHECK_ENV_FILE).read_text())["verdict"] == "MATCH"
    )
    (tmp_path / et.CHECK_ENV_FILE).write_text("{not json")
    assert [f.code for f in et.check_version(tmp_path)[1]] == ["check_env_failed"]
    (tmp_path / et.CHECK_ENV_FILE).write_text('{"facts": {}}')
    assert "has no verdict" in et.check_version(tmp_path)[1][0].message
    monkeypatch.setattr(envcheck, "_import_torch", lambda: None)
    (tmp_path / et.CHECK_ENV_FILE).unlink()
    data, fails = et.check_version(tmp_path)
    assert [f.code for f in fails] == ["version_mismatch"] and "not installed" in fails[0].message


def test_main_prints_the_summary_and_returns_the_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_check_env(tmp_path)
    monkeypatch.setattr("frag_tax.microbench.envtest._run_child", ChildRunner(tmp_path))
    assert et.main(["--out-dir", str(tmp_path)]) == 0
    assert "ENVIRONMENT TEST PASSED" in capsys.readouterr().out
    write_check_env(tmp_path, "MISMATCH", ["x"])
    assert et.main(["--out-dir", str(tmp_path)]) == 1
    assert "ENVIRONMENT TEST FAILED" in capsys.readouterr().out


def test_summary_notes_a_simulator_disagreement(tmp_path: Path) -> None:
    write_check_env(tmp_path)

    def drifting(conf: str) -> FakeTorch:
        return fake(conf)

    runner = ChildRunner(tmp_path, fake_for=drifting)
    orig = FakeOps.stats

    def stats(self: FakeOps) -> Mapping[str, Any]:
        st = dict(orig(self))
        if len(self.handles) == 4:  # while a, c, d and e... are live
            st["reserved_bytes.all.current"] += 2 * MiB
        return st

    setattr(FakeOps, "stats", stats)
    try:
        report, failures = et.run_driver(tmp_path, runner=runner, environ={})
    finally:
        setattr(FakeOps, "stats", orig)
    text = et.render_summary(report, failures)
    assert failures == [] and "ENVIRONMENT TEST PASSED" in text and "simulator DIFFERS" in text
    assert "run the micro-benchmarks before any workload" in text


# -- the failure table is complete and consistent -----------------------------------------------------------------------------------------------------
def test_every_failure_code_has_a_meaning_and_a_fix() -> None:
    assert len(FAILURES) == 12
    for code, (meaning, fix) in FAILURES.items():
        assert meaning and fix and code == code.lower()
        f = et.fail(code, "detail", "default")
        assert isinstance(f, Failure) and f.message == f"{meaning}: detail" and f.fix == fix
        assert f.render().startswith(f"FAIL  {code} [default]: ") and "\n      -> " in f.render()
    assert et.fail("no_gpu", "").message == FAILURES["no_gpu"][0]


def test_exercise_events_include_every_kind_the_replay_needs(tmp_path: Path) -> None:
    rep = run(DEFAULT, tmp_path)
    from frag_tax.trace.io import read_trace

    kinds = {e.kind for e in read_trace(rep.trace_path or "").events}
    assert {
        EventKind.ALLOC,
        EventKind.FREE_REQUESTED,
        EventKind.SEGMENT_ALLOC,
        EventKind.SEGMENT_FREE,
        EventKind.EMPTY_CACHE,
    } <= kinds


# -- the real driver in real subprocesses (no GPU here, so it must fail clearly) ---------------------------------------------------------
def run_module(out: Path, pythonpath: str) -> subprocess.CompletedProcess[str]:
    import os
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
    env["PYTHONPATH"] = pythonpath
    return subprocess.run(
        [sys.executable, "-m", "frag_tax.microbench.envtest", "--out-dir", str(out)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_without_torch_the_job_fails_with_clear_messages(tmp_path: Path) -> None:
    src = str(Path(__file__).resolve().parent.parent / "src")
    res = run_module(tmp_path / "out", src)
    assert res.returncode == 1, res.stdout + res.stderr
    out = res.stdout
    assert "ENVIRONMENT TEST FAILED" in out and "FAIL  version_mismatch" in out
    assert out.count("FAIL  no_torch") == 3 and "[expandable]" in out and "-> activate the environment" in out
    report = json.loads((tmp_path / "out" / et.REPORT_FILE).read_text())
    assert report["passed"] is False and {f["code"] for f in report["failures"]} == {
        "no_torch",
        "version_mismatch",
    }
    assert json.loads((tmp_path / "out" / et.CHECK_ENV_FILE).read_text())["verdict"] == "MISMATCH"


def test_a_cpu_only_torch_is_named_as_such(tmp_path: Path) -> None:
    lib = tmp_path / "lib" / "torch"
    lib.mkdir(parents=True)
    (lib / "__init__.py").write_text(
        "from types import SimpleNamespace\n__version__ = '2.15.0+cpu'\n"
        f"version = SimpleNamespace(git_version={PINNED_COMMIT!r}, cuda=None)\n"
        "cuda = SimpleNamespace(is_available=lambda: False)\n"
    )
    src = str(Path(__file__).resolve().parent.parent / "src")
    res = run_module(tmp_path / "out", f"{tmp_path / 'lib'}:{src}")
    assert res.returncode == 1
    assert res.stdout.count("FAIL  cpu_only_torch") == 3 and "no CUDA support" in res.stdout
    assert "version_mismatch" not in res.stdout  # version and commit match the pin: only the build is wrong


def test_a_replay_error_is_noted_in_a_passing_summary() -> None:
    report = {
        "check_env": {"verdict": "MATCH"},
        "settings": {"default": {"replay_check": "error: ReplayError: x", "trace_events": 3}},
    }
    text = et.render_summary(report, [])
    assert "ENVIRONMENT TEST PASSED" in text and "replay=error" in text and "could not replay" in text


def test_a_reused_output_directory_does_not_pass_a_crashed_child(tmp_path: Path) -> None:
    write_check_env(tmp_path)
    et.run_driver(
        tmp_path, runner=ChildRunner(tmp_path), environ={}
    )  # a good first run leaves setting-*.json
    assert (tmp_path / "setting-expandable.json").is_file()
    report, failures = et.run_driver(tmp_path, runner=ChildRunner(tmp_path, crash={"expandable"}), environ={})
    assert [(f.code, f.setting) for f in failures] == [("setting_crashed", "expandable")]
    assert report["settings"]["expandable"]["crashed"] is True
