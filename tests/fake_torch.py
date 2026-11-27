"""A CPU stand-in for ``torch`` + ``torch.cuda.memory`` backed by the native simulator.

It reproduces the *interface* of the pinned PyTorch version (record_memory_history, _snapshot,
_set_memory_metadata, memory_stats, empty_cache, device properties) and the *shape* of the
snapshot dictionaries, so capture, conversion and ``ftax validate`` can be tested without a GPU.
It does not prove that the simulator matches CUDA; the pre-registered micro-benchmarks do.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import OutOfMemory
from frag_tax.trace.schema import EventKind

ACTION = {
    EventKind.SEGMENT_ALLOC: "segment_alloc",
    EventKind.SEGMENT_FREE: "segment_free",
    EventKind.SEGMENT_MAP: "segment_map",
    EventKind.SEGMENT_UNMAP: "segment_unmap",
}


class FakeMemory:
    """``torch.cuda.memory`` look-alike."""

    def __init__(self, sim: NativeAllocator) -> None:
        self.sim = sim
        self.entries: list[dict[str, Any]] = []
        self.recording = False
        self.max_entries = 10**18
        self.metadata = ""
        self.calls: list[dict[str, Any]] = []
        self.clock = 1_000

    # -- torch API ---------------------------------------------------------------------------
    def _record_memory_history(self, enabled: str | None = "all", **kw: Any) -> None:
        self.calls.append({"enabled": enabled, **kw})
        self.recording = enabled is not None
        if kw.get("clear_history"):
            self.entries = []
        self.max_entries = kw.get("max_entries", self.max_entries)

    def _set_memory_metadata(self, m: str) -> None:
        self.metadata = m

    def _get_memory_metadata(self) -> str:
        return self.metadata

    def _snapshot(self) -> dict[str, Any]:
        segs = []
        for s in self.sim.segments():
            off = 0
            blocks = []
            for _o, size, state in s["blocks"]:
                blocks.append({"address": s["addr"] + off, "size": size, "requested_size": 0, "state": state})
                off += size
            segs.append(
                {
                    "address": s["addr"],
                    "total_size": s["total_size"],
                    "stream": s["stream"],
                    "segment_type": "large" if s["is_large"] else "small",
                    "is_expandable": s["is_expandable"],
                    "segment_pool_id": (0, 0),
                    "blocks": blocks,
                }
            )
        # the real ring buffer keeps only the newest max_entries entries
        kept = self.entries[-self.max_entries :] if len(self.entries) > self.max_entries else self.entries
        return {
            "segments": segs,
            "device_traces": [list(kept)],
            "allocator_settings": {"PYTORCH_CUDA_ALLOC_CONF": self.sim.conf.raw},
        }

    # -- allocator operations (what torch.empty / del / empty_cache do) ---------------------------
    def _log(self, action: str, addr: int, size: int, stream: int, **kw: Any) -> None:
        if self.recording:
            self.clock += 3
            self.entries.append(
                {
                    "action": action,
                    "addr": addr,
                    "size": size,
                    "stream": stream,
                    "time_us": self.clock,
                    "pool_id": (0, 0),
                    "user_metadata": self.metadata,
                    **kw,
                }
            )

    def _flush_sim(self, was_pending: list[int]) -> None:
        done = [h for h in was_pending if h not in self.sim.pending_handles()]
        for h in done:
            self._log("free_completed", self.addr[h], self.req[h], self.stream[h])
        for e in self.sim.drain_events():
            if e.kind is EventKind.OOM:
                self._log("oom", 0, e.size, e.stream, device_free=e.addr)
            else:
                self._log(ACTION[e.kind], e.addr, e.size, e.stream)

    addr: dict[int, int]
    req: dict[int, int]
    stream: dict[int, int]

    def malloc(self, size: int, stream: int = 0) -> int:
        pend = self.sim.pending_handles()
        try:
            h = self.sim.malloc(size, stream, 0)
        except OutOfMemory:
            self._flush_sim(pend)
            raise
        self._flush_sim(pend)
        self.addr[h], self.req[h], self.stream[h] = self.sim.address_of(h), size, stream
        self._log("alloc", self.addr[h], size, stream)
        return h

    def free(self, h: int, defer: bool = False) -> None:
        self._log("free_requested", self.addr[h], self.req[h], self.stream[h])
        if defer:
            self.sim.free_requested(h, 0)
            return
        self.sim.free(h, 0)
        self._log("free_completed", self.addr[h], self.req[h], self.stream[h])

    def complete(self, h: int) -> None:
        self.sim.free_completed(h, 0)
        self._log("free_completed", self.addr[h], self.req[h], self.stream[h])

    def empty_cache(self) -> None:
        pend = self.sim.pending_handles()
        self.sim.empty_cache(0)
        self._flush_sim(pend)


class FakeTorch:
    """The subset of ``torch`` the capture code touches."""

    __version__ = "2.15.0+fake"

    def __init__(self, conf: str = "", capacity: int | None = None, gpu_memory: int = 80 * 2**30) -> None:
        sim = NativeAllocator(conf, DeviceModel(capacity_bytes=capacity))
        mem = FakeMemory(sim)
        mem.addr, mem.req, mem.stream = {}, {}, {}
        self.mem = mem
        self.version = SimpleNamespace(git_version="deadbeef", cuda="12.9")
        self._empty = mem.empty_cache
        self.cuda = SimpleNamespace(
            memory=mem,
            is_available=lambda: True,
            get_device_properties=lambda d: SimpleNamespace(name="FakeGPU", total_memory=gpu_memory),
            empty_cache=lambda: self._empty(),
            memory_stats=lambda device=0: dict(mem.sim.memory_stats()),
            current_device=lambda: 0,
        )
        _ = time

    def malloc(self, size: int, stream: int = 0) -> int:
        return self.mem.malloc(size, stream)
