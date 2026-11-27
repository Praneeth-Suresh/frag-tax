"""A tiny DSL for building traces by hand (tests, known-answer traces, synthetic workloads)."""

from __future__ import annotations

from frag_tax.trace.schema import Event, EventKind, Trace


class TraceBuilder:
    """Builds ``ALLOC``/``FREE`` event streams with fresh, never-reused addresses.

    Example:
        >>> b = TraceBuilder()
        >>> b.alloc("x", 1024); b.free("x")
        >>> len(b.build().events)
        3
    """

    def __init__(self, *, completed: bool = True, device: int = 0) -> None:
        self._events: list[Event] = []
        self._addr: dict[str, tuple[int, int]] = {}
        self._sizes: dict[str, int] = {}
        self._next = 0x1000_0000
        self._t = 0
        self.completed = completed
        self.device = device

    def _tick(self) -> int:
        self._t += 1
        return self._t

    def alloc(self, name: str, size: int, stream: int = 0) -> None:
        """Allocate ``size`` requested bytes under ``name``."""
        if name in self._addr:
            raise ValueError(f"{name!r} is already live")
        addr = self._next
        self._next += max(size, 512) + 4096
        self._addr[name] = (addr, stream)
        self._events.append(Event(self._tick(), EventKind.ALLOC, stream, addr, size, self.device))
        self._sizes[name] = size

    def free_requested(self, name: str) -> None:
        """Record ``FREE_REQUESTED`` only; call :meth:`free_completed` later to model a delay."""
        addr, stream = self._addr[name]
        self._events.append(
            Event(self._tick(), EventKind.FREE_REQUESTED, stream, addr, self._sizes[name], self.device)
        )

    def free_completed(self, name: str) -> None:
        """Record ``FREE_COMPLETED`` for a block whose free was requested."""
        addr, stream = self._addr.pop(name)
        self._events.append(
            Event(self._tick(), EventKind.FREE_COMPLETED, stream, addr, self._sizes[name], self.device)
        )

    def free(self, name: str) -> None:
        """Free ``name``. With ``completed=True`` both events are recorded back to back."""
        self.free_requested(name)
        if self.completed:
            self.free_completed(name)
        else:
            self._addr.pop(name)

    def empty_cache(self) -> None:
        """Record an ``EMPTY_CACHE`` input."""
        self._events.append(Event(self._tick(), EventKind.EMPTY_CACHE, 0, 0, 0, self.device))

    def build(self) -> Trace:
        """Return the trace (events copied)."""
        return Trace(events=list(self._events), meta={"source": "TraceBuilder"})
