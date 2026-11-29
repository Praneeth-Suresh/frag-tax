"""Run the micro-benchmark cases through the simulator and write the pre-registered predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from frag_tax.microbench.cases import CASES, Case
from frag_tax.pin import PINNED_COMMIT, PINNED_TAG
from frag_tax.sim.native import NativeAllocator
from frag_tax.units import MiB

PREDICTION_VERSION = 1


def predict_case(case: Case) -> dict[str, Any]:
    """Per-op predicted ``memory_reserved`` / ``memory_allocated`` / ``memory_active`` (bytes).

    ``allocated`` and ``active`` follow ``torch.cuda.memory_stats()`` ``allocated_bytes.all.current``
    and ``active_bytes.all.current``. After a ``sync`` the next ``alloc`` first completes all
    pending frees (``process_events``), as the real allocator does at the start of ``malloc``.
    """
    sim = NativeAllocator(case.conf)
    handles: dict[str, int] = {}
    pending: list[str] = []
    stream_use: set[str] = set()
    synced = False
    rows: list[dict[str, Any]] = []
    for op in case.ops:
        kind = op["op"]
        if kind == "alloc":
            if synced:
                for name in pending:
                    sim.free_completed(handles.pop(name))
                pending, synced = [], False
            handles[op["id"]] = sim.malloc(op["size"], op.get("stream", 0))
        elif kind == "record_stream":
            stream_use.add(op["id"])
        elif kind == "free":
            if op["id"] in stream_use:
                sim.free_requested(handles[op["id"]])
                pending.append(op["id"])
            else:
                sim.free(handles.pop(op["id"]))
        elif kind == "sync":
            synced = True
        elif kind == "empty_cache":
            sim.empty_cache()
        else:
            raise ValueError(f"unknown op {kind!r}")
        st = sim.memory_stats()
        rows.append(
            {
                "op": op,
                "reserved": st["reserved_bytes.all.current"],
                "allocated": st["allocated_bytes.all.current"],
                "active": st["active_bytes.all.current"],
            }
        )
    return {
        "name": case.name,
        "doc": case.doc,
        "conf": case.conf,
        "rows": rows,
        "peak_reserved": max(r["reserved"] for r in rows),
    }


def write_predictions(out_dir: Path) -> list[Path]:
    """Write ``<case>.json`` for every case plus ``index.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    index = []
    for c in CASES:
        pred = predict_case(c)
        p = out_dir / f"{c.name}.json"
        p.write_text(
            json.dumps(
                {
                    "version": PREDICTION_VERSION,
                    "simulator": f"pytorch {PINNED_TAG} {PINNED_COMMIT}",
                    **pred,
                },
                indent=1,
            )
            + "\n"
        )
        paths.append(p)
        index.append({"name": c.name, "conf": c.conf, "peak_reserved_mib": pred["peak_reserved"] / MiB})
    (out_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return paths
