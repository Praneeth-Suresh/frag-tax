"""Deterministic fingerprints of simulator, policy and bound outputs (see tests/test_golden_results.py).

``compute()`` replays a fixed corpus and returns JSON-serialisable fingerprints: per-event reserved /
allocated / requested timelines are hashed, peaks and statistics are stored verbatim. A refactor
must leave every value unchanged; an intended behaviour change must update the JSON in the same
commit and explain it.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import frag_tax.sim.policies  # noqa: F401
from frag_tax.analysis.pipeline import DEFAULT_POLICIES, analyze_trace
from frag_tax.bounds.instance import Instance
from frag_tax.bounds.lower import lb0
from frag_tax.bounds.packing import best_packing
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import create_policy
from frag_tax.sim.record import record_with_native
from frag_tax.trace import synthetic
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.io import read_trace
from frag_tax.trace.schema import Trace
from frag_tax.units import KiB, MiB
from tests.helpers import parse_size, run_script

ROOT = Path(__file__).resolve().parent.parent
POLICIES = (
    "pytorch_native",
    "pytorch_native@expandable_segments:True",
    "pytorch_native@max_split_size_mb:40",
    "pytorch_native@roundup_power2_divisions:4",
    "pytorch_native@garbage_collection_threshold:0.5,per_process_memory_fraction:0.9",
    "bestfit_global",
    "size_classes",
    "buddy",
    "learned",
    "offline_packer",
)


def _h(values: Any) -> str:
    return hashlib.sha256(json.dumps(list(values)).encode()).hexdigest()[:16]


def random_trace(seed: int, n: int = 400) -> Trace:
    rng = random.Random(seed)
    b = TraceBuilder(completed=seed % 2 == 0)
    live: list[str] = []
    sizes = [1, 300, 70 * KiB, MiB, MiB + 1, 3 * MiB, 9 * MiB, 10 * MiB, 14 * MiB, 33 * MiB]
    for i in range(n):
        if live and rng.random() < 0.48:
            b.free(live.pop(rng.randrange(len(live))))
        else:
            b.alloc(f"x{i}", rng.choice(sizes) + rng.randint(0, 2000), rng.choice([0, 0, 0, 1]))
            live.append(f"x{i}")
    return b.build()


def corpus() -> dict[str, Trace]:
    out = {f"random{s}": random_trace(s) for s in range(6)}
    for kind in synthetic.KINDS:
        out[f"synthetic_{kind}"] = synthetic.make(kind, 1)
    out["example_training"] = read_trace(ROOT / "examples" / "synthetic_training.ftrace")
    out["recorded_fsdp"] = record_with_native(
        synthetic.fsdp_like(layers=4, iters=3), "expandable_segments:True", checkpoint_every=50
    )
    return out


def fingerprint_replay(trace: Trace, spec: str, capacity: int | None) -> dict[str, Any]:
    dev = DeviceModel(capacity_bytes=capacity) if capacity else None
    pol = create_policy(spec, device=dev) if dev else create_policy(spec)
    res = replay(trace, pol, ReplayOptions(frag_samples=25, on_oom="skip", private_pools="skip"))
    fp: dict[str, Any] = {
        "reserved": _h(res.reserved),
        "allocated": _h(res.allocated),
        "requested": _h(res.requested),
        "frag": _h(zip(res.frag_free_bytes, res.frag_largest_free, strict=True)),
        "peak_reserved": res.peak_reserved,
        "peak_allocated": res.peak_allocated,
        "peak_requested": res.peak_requested,
        "peak_event_index": res.peak_event_index,
        "first_oom": res.first_oom_index,
        "n_oom": res.n_oom,
        "final_reserved": res.final_reserved,
        "stats": json.loads(json.dumps(res.policy_stats, sort_keys=True, default=str)),
    }
    if isinstance(pol, NativeAllocator):
        fp["layout"] = _h(json.dumps(pol.layout(), default=str))
    return fp


def compute() -> dict[str, Any]:
    result: dict[str, Any] = {"known_answer": {}, "replay": {}, "bounds": {}, "analysis": {}, "validate": {}}
    for path in sorted((ROOT / "tests" / "data" / "known_answer").glob("*.json")):
        doc = json.loads(path.read_text())
        sim, rows = run_script(doc["conf"], parse_size(doc["capacity"]), doc["ops"])
        result["known_answer"][path.stem] = {
            "rows": _h(json.dumps(r, sort_keys=True) for r in rows),
            "layout": _h(json.dumps(sim.layout(), default=str)),
            "events": _h(f"{e.kind}:{e.size}:{e.stream}" for e in sim.drain_events()),
        }
    for name, tr in corpus().items():
        for spec in POLICIES:
            for cap in (None, 600 * MiB):
                result["replay"][f"{name}|{spec}|{cap}"] = fingerprint_replay(tr, spec, cap)
        inst = Instance.from_trace(tr, lambda s: -(-max(s, 1) // 512) * 512)
        pk = best_packing(inst)
        result["bounds"][name] = {
            "lb0": lb0(inst),
            "pack_peak": pk.peak,
            "method": pk.method,
            "n": len(inst.items),
            "offsets": _h(pk.offsets),
        }
        an = analyze_trace(tr, name, list(DEFAULT_POLICIES), use_solver=False)
        result["analysis"][name] = [{k: v for k, v in r.items() if k != "replay_seconds"} for r in an.rows]
        if name.startswith(("recorded", "example")):
            conf = tr.meta.get("alloc_conf", "")
            res = replay(tr, NativeAllocator(conf), ReplayOptions(validate=True))
            result["validate"][name] = {
                "ok": res.mismatch is None,
                "checked": res.checkpoints_checked,
                "peak": res.peak_reserved,
            }
    out: dict[str, Any] = json.loads(json.dumps(result, default=str))
    return out
