"""Record allocator traces with ``torch.cuda.memory`` (GPU side).

``torch`` is injected (``TraceRecorder(torch_module=...)``) so the whole class is tested on CPU
with a mock that behaves like ``torch.cuda.memory`` at the pinned version.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from pydantic import BaseModel, Field

from frag_tax.capture.convert import TAG_CHECKPOINT, TAG_EMPTY_CACHE, TAG_SEPARATOR, snapshots_to_trace
from frag_tax.capture.metadata import collect_metadata
from frag_tax.trace.io import write_trace
from frag_tax.trace.schema import Trace

log = logging.getLogger(__name__)


class CaptureConfig(BaseModel):
    """How to record.

    ``stack_level`` trades overhead for information: ``none`` records no stacks (cheapest, enough
    for fragmentation analysis), ``state`` keeps stacks only for live blocks, ``alloc`` also for
    allocation events, ``all`` for every event. ``python`` stacks are cheaper than ``all``.
    """

    enabled: bool = True
    max_entries: int = Field(default=20_000_000, ge=1_000)
    stack_level: Literal["none", "state", "alloc", "all"] = "none"
    stacks: Literal["python", "all"] = "python"
    checkpoint_every: int = Field(default=10, ge=0, description="steps between memory_stats readings")
    device: int = 0


class TraceRecorder:
    """Context manager that records one device's allocator history.

    Usage::

        with TraceRecorder(cfg, torch, workload_config=cfg_dict) as rec:
            for step in range(n):
                train_step()
                rec.step(step)
        rec.save("traces/run1.ftrace")
    """

    def __init__(
        self,
        cfg: CaptureConfig,
        torch_module: Any,
        workload_config: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.t = torch_module
        self.workload_config = workload_config or {}
        self._initial: dict[str, Any] | None = None
        self._checkpoints: list[dict[str, Any]] = []
        self.trace: Trace | None = None
        self._orig_empty_cache: Any = None

    @property
    def _mem(self) -> Any:
        return self.t.cuda.memory

    def start(self) -> None:
        """Enable history, take the initial snapshot (allocator state at record start)."""
        ctx = None if self.cfg.stack_level == "none" else self.cfg.stack_level
        self._mem._record_memory_history(
            enabled="all",
            context=ctx,
            stacks=self.cfg.stacks,
            max_entries=self.cfg.max_entries,
            clear_history=True,
        )
        self._initial = self._mem._snapshot()
        # tag subsequent entries so empty_cache() calls can be recognised in the trace
        self._orig_empty_cache = self.t.cuda.empty_cache
        recorder = self

        def tagged_empty_cache() -> None:
            prev = recorder._mem._get_memory_metadata()
            # keep a pending checkpoint tag: a checkpoint followed directly by empty_cache() must still
            # be placed before the release, not after it
            recorder._mem._set_memory_metadata(
                f"{TAG_EMPTY_CACHE}{TAG_SEPARATOR}{prev}" if prev else TAG_EMPTY_CACHE
            )
            try:
                recorder._orig_empty_cache()
            finally:
                recorder._mem._set_memory_metadata(prev)

        self.t.cuda.empty_cache = tagged_empty_cache
        self._mem._set_memory_metadata(f"{TAG_CHECKPOINT}-1")

    def step(self, step: int) -> None:
        """Call once per training/inference step; reads ``memory_stats`` every N steps."""
        n = self.cfg.checkpoint_every
        if n and step % n == 0:
            self.checkpoint(step)

    def checkpoint(self, step: int) -> None:
        """Read ``memory_stats()`` now and tag the next allocator event with this step."""
        self._mem._set_memory_metadata(f"{TAG_CHECKPOINT}{step}")
        self._checkpoints.append({"step": step, "stats": dict(self.t.cuda.memory_stats(self.cfg.device))})

    def stop(self) -> Trace:
        """Take the final snapshot, disable recording and build the trace.

        Raises:
            RingBufferOverflowError: if the ring buffer may have dropped events.
        """
        if self._initial is None:
            raise RuntimeError("TraceRecorder.stop() called before start()")
        final = self._mem._snapshot()
        self._mem._record_memory_history(enabled=None)
        self.t.cuda.empty_cache = self._orig_empty_cache
        meta = collect_metadata(self.t, self.workload_config, self.cfg.device)
        meta["capture_config"] = self.cfg.model_dump()
        self.trace = snapshots_to_trace(
            self._initial,
            final,
            device=self.cfg.device,
            max_entries=self.cfg.max_entries,
            checkpoints=self._checkpoints,
            meta=meta,
        )
        return self.trace

    def save(self, path: str | Path) -> Path:
        """Write the recorded trace (call after :meth:`stop` / leaving the ``with`` block)."""
        if self.trace is None:
            raise RuntimeError("nothing recorded yet")
        return write_trace(self.trace, path)

    def __enter__(self) -> TraceRecorder:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.stop()
        else:  # do not mask the original error with a snapshot failure
            self._mem._record_memory_history(enabled=None)
            if self._orig_empty_cache is not None:
                self.t.cuda.empty_cache = self._orig_empty_cache
