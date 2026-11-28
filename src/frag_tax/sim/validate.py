"""Compare a replay against the recorded allocator behaviour and report the first disagreement.

Used by ``ftax validate`` (``ReplayOptions(validate=True)``). Three things are compared: the
allocator's own output events (``SEGMENT_*``, ``OOM``: kind, size, stream), the offset of every
block inside its segment, and the ``memory_stats()`` checkpoints. Absolute addresses are not
comparable (the simulator assigns its own), so a per-segment base offset is learned from the first
event of each segment and checked afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import Handle, SimEvent
from frag_tax.trace.schema import Checkpoint, Event, EventKind, Trace


class Discrepancy(NamedTuple):
    """One difference between simulation and recording."""

    event_index: int
    what: str
    expected: str
    got: str


@dataclass
class Mismatch:
    """The first disagreement between simulation and the recorded trace."""

    event_index: int
    what: str
    expected: str
    got: str
    sim_state: list[str] = field(default_factory=list)
    trace_state: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Human-readable report with both allocator states side by side."""
        lines = [
            f"first mismatch at event #{self.event_index}: {self.what}",
            f"  expected (trace): {self.expected}",
            f"  simulated:        {self.got}",
            "  --- simulated segments ---",
            *[f"  {x}" for x in self.sim_state],
            "  --- trace-derived segments ---",
            *[f"  {x}" for x in self.trace_state],
        ]
        return "\n".join(lines)


class OutputValidator:
    """Compares simulated segment events and block offsets with the recorded ones."""

    def __init__(self, sim: NativeAllocator, trace: Trace) -> None:
        self.sim = sim
        self.trace_base: dict[int, int] = {seg.address: seg.address for seg in trace.initial}
        """simulated segment base -> recorded segment base (learned per segment)"""

    def compare_outputs(self, expected: list[tuple[int, Event]], got: list[SimEvent]) -> Discrepancy | None:
        """First difference between recorded output events and the ones the simulator emitted."""
        idx0 = expected[0][0] if expected else -1
        if len(expected) != len(got):
            fmt_e = [f"{e.kind.name}({e.size})" for _, e in expected]
            fmt_g = [f"{g.kind.name}({g.size})" for g in got]
            return Discrepancy(idx0, "different number of allocator output events", str(fmt_e), str(fmt_g))
        for (idx, e), g in zip(expected, got, strict=True):
            if e.kind != g.kind or e.size != g.size or e.stream != g.stream:
                return Discrepancy(
                    idx,
                    "allocator output differs",
                    f"{e.kind.name} size={e.size} stream={e.stream}",
                    f"{g.kind.name} size={g.size} stream={g.stream}",
                )
            if e.kind is EventKind.OOM:
                continue  # an OOM entry carries no segment address
            offset = g.addr - g.base
            known = self.trace_base.get(g.base)
            if known is None:
                self.trace_base[g.base] = e.addr - offset
            elif known + offset != e.addr:
                return Discrepancy(
                    idx,
                    "segment address differs",
                    f"{e.kind.name} at {e.addr:#x}",
                    f"{g.kind.name} at {known + offset:#x}",
                )
        return None

    def check_alloc_addr(self, idx: int, ev: Event, h: Handle) -> Discrepancy | None:
        """The simulated block must sit at the recorded offset inside its segment."""
        sim_addr = self.sim.address_of(h)
        base = self.sim.segment_of(h)
        known = self.trace_base.get(base)
        offset = sim_addr - base
        if known is None:
            self.trace_base[base] = ev.addr - offset
            return None
        if known + offset != ev.addr:
            return Discrepancy(
                idx,
                "block placed at a different offset in its segment",
                f"{ev.addr:#x} (offset {ev.addr - known:#x})",
                f"{known + offset:#x} (offset {offset:#x})",
            )
        return None

    def sim_state(self) -> list[str]:
        """Readable one-line-per-segment dump of the simulated allocator."""
        rows = []
        for s in self.sim.segments():
            blocks = " ".join(f"[{o:#x}+{sz // 1024}K {st[:1]}]" for o, sz, st in s["blocks"][:24])
            more = "" if len(s["blocks"]) <= 24 else f" ...(+{len(s['blocks']) - 24})"
            kind = "L" if s["is_large"] else "S"
            exp = "E" if s["is_expandable"] else "-"
            rows.append(f"seg {kind}{exp} stream={s['stream']} {s['total_size'] // 1024} KiB: {blocks}{more}")
        return rows[:40]


def check_checkpoint(cp: Checkpoint, native: NativeAllocator, event_index: int) -> Discrepancy | None:
    """Compare one ``memory_stats()`` reading with the simulator's counters."""
    st = native.memory_stats()
    pairs = [
        ("reserved_bytes", cp.reserved_bytes, st["reserved_bytes.all.current"]),
        ("allocated_bytes", cp.allocated_bytes, st["allocated_bytes.all.current"]),
        ("active_bytes", cp.active_bytes, st["active_bytes.all.current"]),
        ("inactive_split_bytes", cp.inactive_split_bytes, st["inactive_split_bytes.all.current"]),
    ]
    for name, want, got in pairs:
        if want != got:
            return Discrepancy(
                event_index, f"memory_stats checkpoint (step {cp.step}) {name} differs", str(want), str(got)
            )
    return None


def trace_segments(trace: Trace, upto: int) -> list[str]:
    """Segments implied by the recorded events ``[0, upto)`` plus the initial state."""
    segs: dict[int, int] = {}
    for s in trace.initial:
        segs[s.address] = s.total_size
    mapped: dict[int, int] = {}
    for e in trace.events[:upto]:
        if e.kind is EventKind.SEGMENT_ALLOC:
            segs[e.addr] = e.size
        elif e.kind is EventKind.SEGMENT_FREE:
            segs.pop(e.addr, None)
        elif e.kind is EventKind.SEGMENT_MAP:
            mapped[e.addr] = e.size
        elif e.kind is EventKind.SEGMENT_UNMAP:
            mapped.pop(e.addr, None)
    rows = [f"segment @ {a:#x} size {sz // 1024} KiB" for a, sz in sorted(segs.items())]
    rows += [f"mapped   @ {a:#x} size {sz // 1024} KiB" for a, sz in sorted(mapped.items())]
    return rows[:40]
