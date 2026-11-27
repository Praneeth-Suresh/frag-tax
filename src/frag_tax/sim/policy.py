"""The :class:`AllocatorPolicy` interface and the policy registry.

Every allocator (the faithful PyTorch simulator, size-class allocators, the learned planner, ...)
implements this interface so that one replay engine and one set of metrics serve them all.
Adding a policy is one new file that calls :func:`register_policy` (see ``docs/extending.md``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, TypeVar

from frag_tax.sim.config import DeviceModel
from frag_tax.trace.schema import EventKind, Trace

Handle = int
"""Opaque id of a live allocation."""


class OutOfMemory(Exception):
    """The policy could not satisfy a request within the device capacity."""

    def __init__(self, requested: int, reserved: int, allocated: int) -> None:
        super().__init__(
            f"out of memory: requested {requested} B with {reserved} B reserved "
            f"and {allocated} B allocated"
        )
        self.requested = requested
        self.reserved = reserved
        self.allocated = allocated


@dataclass(frozen=True)
class SimEvent:
    """An allocator output event produced while serving a request (segment/map/OOM)."""

    kind: EventKind
    addr: int
    size: int
    stream: int
    base: int = 0
    """Simulated base address of the segment the event belongs to (for address translation)."""


class AllocatorPolicy(ABC):
    """An allocator that can be driven by the replay engine.

    Subclasses must set :attr:`name` and :attr:`online`. *Online* policies decide each
    ``malloc`` using only the past, so they could run inside a real allocator. *Offline* policies
    may look at the whole trace and only provide a feasible upper bound on OPT.
    """

    name: ClassVar[str]
    online: ClassVar[bool]
    empty_cache_releases_all: ClassVar[bool] = True
    """Whether freeing everything and calling ``empty_cache`` returns ``reserved_bytes`` to 0.
    Static-arena policies (``learned``, ``offline_packer``) set this to ``False``."""

    def __init__(self, device: DeviceModel | None = None) -> None:
        self.device = device or DeviceModel()
        self.sim_events: list[SimEvent] = []
        """Segment/map/unmap/OOM events emitted since the engine last drained the list."""

    # -- required interface -------------------------------------------------------------
    @abstractmethod
    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Allocate ``size`` requested bytes on ``stream`` at time ``t``.

        Raises:
            OutOfMemory: if the request cannot be served within the device capacity.
        """

    @abstractmethod
    def free_requested(self, h: Handle, t: int = 0) -> None:
        """The caller released ``h``. The memory may stay unusable until :meth:`free_completed`."""

    @abstractmethod
    def free_completed(self, h: Handle, t: int = 0) -> None:
        """The memory of ``h`` became reusable (stream events finished)."""

    def free(self, h: Handle, t: int = 0) -> None:
        """Release ``h`` and make it reusable immediately (no cross-stream delay)."""
        self.free_requested(h, t)
        self.free_completed(h, t)

    @abstractmethod
    def empty_cache(self, t: int = 0) -> None:
        """Return cached, fully free memory to the device (``torch.cuda.empty_cache``)."""

    @abstractmethod
    def reserved_bytes(self) -> int:
        """Bytes currently obtained from the device (reserved, in PyTorch terms)."""

    @abstractmethod
    def allocated_bytes(self) -> int:
        """Bytes in live blocks after the policy's own rounding (PyTorch ``allocated_bytes``)."""

    @abstractmethod
    def requested_live_bytes(self) -> int:
        """Sum of requested (unrounded) sizes of live allocations."""

    @abstractmethod
    def free_block_sizes(self) -> list[int]:
        """Sizes of cached free blocks that could serve a request, for fragmentation ratios."""

    # -- optional hooks -----------------------------------------------------------------
    def prepare(self, trace: Trace) -> None:  # noqa: B027 - optional hook
        """Called once before replay. Offline policies read the whole trace here; online ones must not."""

    def finish(self) -> None:  # noqa: B027 - optional hook
        """Called once after the last event. Default: nothing."""

    def stats(self) -> dict[str, Any]:
        """Policy-specific counters for result tables (hits, fallbacks, retries, ...)."""
        return {}

    def drain_events(self) -> list[SimEvent]:
        """Return and clear the output events emitted since the last call."""
        out, self.sim_events = self.sim_events, []
        return out


P = TypeVar("P", bound=type[AllocatorPolicy])

_REGISTRY: dict[str, Callable[..., AllocatorPolicy]] = {}


def register_policy(name: str) -> Callable[[P], P]:
    """Class decorator that registers a policy under ``name``.

    Raises:
        ValueError: if the name is already taken.
    """

    def deco(cls: P) -> P:
        if name in _REGISTRY:
            raise ValueError(f"policy {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def available_policies() -> list[str]:
    """Names of all registered policies, sorted."""
    return sorted(_REGISTRY)


def create_policy(name: str, **kwargs: Any) -> AllocatorPolicy:
    """Instantiate a registered policy. ``"pytorch_native@expandable_segments:True"`` passes the
    text after ``@`` as the ``conf`` keyword.

    Raises:
        KeyError: for an unknown name (the message lists the valid ones).
    """
    name, _, conf = name.partition("@")
    if conf:
        kwargs.setdefault("conf", conf)
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown policy {name!r}; available: {available_policies()}") from None
    return factory(**kwargs)
