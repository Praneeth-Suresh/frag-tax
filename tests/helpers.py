"""Shared test helpers: size parsing, scripted runs of the native allocator."""

from __future__ import annotations

import re
from typing import Any

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import OutOfMemory
from frag_tax.units import GiB, KiB, MiB

_UNITS = {"B": 1, "KiB": KiB, "MiB": MiB, "GiB": GiB}


def parse_size(text: str | int | None) -> int | None:
    """Parse ``"3MiB+1B"``, ``"20MiB"``, ``"512B"`` or ``"0"`` into bytes."""
    if text is None:
        return None
    if isinstance(text, int):
        return text
    total = 0
    for sign, num, unit in re.findall(r"([+-]?)\s*(\d+)\s*(B|KiB|MiB|GiB)?", text.replace(" ", "")):
        val = int(num) * _UNITS[unit or "B"]
        total += -val if sign == "-" else val
    return total


def run_script(
    conf: str, capacity: int | None, ops: list[dict[str, Any]]
) -> tuple[NativeAllocator, list[dict[str, int]]]:
    """Run a known-answer script; assert every expectation; return allocator and observed rows."""
    sim = NativeAllocator(conf, DeviceModel(capacity_bytes=capacity))
    handles: dict[str, int] = {}
    rows: list[dict[str, int]] = []
    for i, op in enumerate(ops):
        kind = op["op"]
        where = f"op #{i} {op}"
        if kind == "alloc":
            try:
                handles[op["id"]] = sim.malloc(parse_size(op["size"]) or 0, op.get("stream", 0), i)
                assert not op.get("oom"), f"{where}: expected OOM"
            except OutOfMemory:
                assert op.get("oom"), f"{where}: unexpected OOM"
        elif kind == "free":
            sim.free(handles.pop(op["id"]), i)
        elif kind == "free_requested":
            sim.free_requested(handles[op["id"]], i)
        elif kind == "free_completed":
            sim.free_completed(handles.pop(op["id"]), i)
        elif kind == "empty_cache":
            sim.empty_cache(i)
        else:  # pragma: no cover
            raise AssertionError(f"unknown op {kind}")
        sim.check_invariants()
        st = sim.memory_stats()
        row = {
            "reserved": st["reserved_bytes.all.current"],
            "allocated": st["allocated_bytes.all.current"],
            "active": st["active_bytes.all.current"],
            "requested": st["requested_bytes.all.current"],
            "inactive_split": st["inactive_split_bytes.all.current"],
        }
        rows.append(row)
        for key, val in row.items():
            if key in op:
                assert row[key] == parse_size(op[key]), f"{where}: {key} {row[key]} != {op[key]}"
        if "num_ooms" in op:
            assert sim.num_ooms == op["num_ooms"], where
        if "num_alloc_retries" in op:
            assert sim.num_alloc_retries == op["num_alloc_retries"], where
    return sim, rows
