"""Turn an input-only trace into a *recorded-style* trace by running the native simulator.

The result contains the allocator's own ``SEGMENT_*``/``OOM`` events and the simulator's block
addresses, i.e. what ``torch.cuda.memory._snapshot()`` would hold. It is used to build synthetic
traces for ``ftax validate`` on CPU and for the bundled quickstart trace. It is *self-consistent*
by construction; it only proves that the validate machinery works, not that the simulator matches
real hardware (that is what the pre-registered cluster predictions are for).
"""

from __future__ import annotations

from frag_tax.sim.config import AllocConf, DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import Handle, OutOfMemory
from frag_tax.trace.schema import Checkpoint, Event, EventKind, Trace


def record_with_native(
    trace: Trace,
    conf: AllocConf | str | None = None,
    device: DeviceModel | None = None,
    *,
    checkpoint_every: int = 0,
) -> Trace:
    """Replay the inputs of ``trace`` on the native model and emit a full recorded-style trace.

    ``ALLOC`` events whose allocation fails become ``OOM`` events (and their frees are dropped),
    matching what a real run that caught the error would record.

    Args:
        trace: Input events (``ALLOC``, ``FREE_REQUESTED``, ``FREE_COMPLETED``, ``EMPTY_CACHE``).
        conf: Allocator settings.
        device: Device model (capacity).
        checkpoint_every: Add a ``memory_stats`` checkpoint every N events (0 = none).
    """
    sim = NativeAllocator(conf, device)
    out: list[Event] = []
    handles: dict[int, Handle] = {}
    lost: set[int] = set()
    sim_addr: dict[int, int] = {}
    cps: list[Checkpoint] = []
    immediate = not trace.has_free_completed
    t = 0

    def emit_outputs() -> None:
        for se in sim.drain_events():
            out.append(Event(t, se.kind, se.stream, se.addr, se.size))

    for i, ev in enumerate(trace.events):
        t = ev.t_us
        if ev.kind is EventKind.ALLOC:
            try:
                h = sim.malloc(ev.size, ev.stream, t)
            except OutOfMemory:
                emit_outputs()
                lost.add(ev.addr)
            else:
                emit_outputs()
                handles[ev.addr] = h
                sim_addr[ev.addr] = sim.address_of(h)
                out.append(Event(t, EventKind.ALLOC, ev.stream, sim_addr[ev.addr], ev.size))
        elif ev.kind in (EventKind.FREE_REQUESTED, EventKind.FREE_COMPLETED):
            if ev.addr in lost:
                continue
            h = handles[ev.addr]
            addr = sim_addr[ev.addr]
            if ev.kind is EventKind.FREE_REQUESTED:
                out.append(Event(t, EventKind.FREE_REQUESTED, ev.stream, addr, ev.size))
                if immediate:
                    sim.free(h, t)
                    out.append(Event(t, EventKind.FREE_COMPLETED, ev.stream, addr, ev.size))
                    del handles[ev.addr]
                else:
                    sim.free_requested(h, t)
            else:
                sim.free_completed(h, t)
                out.append(Event(t, EventKind.FREE_COMPLETED, ev.stream, addr, ev.size))
                del handles[ev.addr]
        elif ev.kind is EventKind.EMPTY_CACHE:
            sim.empty_cache(t)
            emit_outputs()
        if checkpoint_every and (i + 1) % checkpoint_every == 0:
            st = sim.memory_stats()
            cps.append(
                Checkpoint(
                    event_index=len(out),
                    step=i + 1,
                    reserved_bytes=st["reserved_bytes.all.current"],
                    allocated_bytes=st["allocated_bytes.all.current"],
                    active_bytes=st["active_bytes.all.current"],
                    inactive_split_bytes=st["inactive_split_bytes.all.current"],
                    requested_bytes=st["requested_bytes.all.current"],
                    num_ooms=st["num_ooms"],
                )
            )
    meta = dict(trace.meta)
    meta["source"] = "record_with_native"
    meta["alloc_conf"] = sim.conf.raw
    return Trace(events=out, initial=[], checkpoints=cps, meta=meta)

