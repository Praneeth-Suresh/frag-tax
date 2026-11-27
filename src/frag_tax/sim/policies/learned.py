"""Learned allocation hints from repeated training steps.

**Online.** Training loops repeat the same allocation pattern every step. This policy:

1. *Watches* the stream of allocator calls and detects a repeating *period* (a cycle of
   ``(alloc size, stream)`` and ``(free, distance)`` tokens seen ``min_repeats`` times in a row).
2. *Plans*: once a period is confirmed it solves a cyclic offline packing for one period (items that
   outlive the period are placed first and wrap around), and reserves one arena of that size.
3. *Serves* later periods from the plan: the ``j``-th allocation of a period goes to the planned
   offset if its ``(size, stream)`` matches and the slot is free. Anything else, and everything
   before the plan exists, is served by a fallback best-fit allocator (``bestfit_global``).

Statistics: ``hits``, ``fallbacks`` (split by cause) and ``locks``/``desyncs``. Only the past is
used, so this could run inside a real allocator (needs an iteration-agnostic ordinal counter).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any

import numpy as np

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policies.bestfit_global import BestFitGlobal
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, SimEvent, register_policy
from frag_tax.trace.schema import EventKind
from frag_tax.units import MiB

Token = tuple[int, int, int]  # (0, size, stream) alloc, (1, distance, 0) free


@dataclass
class _Plan:
    period: int  # number of tokens
    allocs: list[tuple[int, int]]  # per allocation ordinal: (size, stream)
    offsets: list[int]
    arena: int
    signature: tuple[Token, ...]


def find_period(tokens: list[Token], min_repeats: int, max_period: int) -> int | None:
    """Smallest ``p`` such that the last ``min_repeats * p`` tokens consist of one block repeated."""
    n = len(tokens)
    for p in range(2, min(max_period, n // min_repeats) + 1):
        block = tokens[n - p :]
        if all(tokens[n - (r + 1) * p : n - r * p] == block for r in range(1, min_repeats)):
            return p
    return None


def solve_cyclic_plan(period_tokens: list[Token]) -> tuple[list[tuple[int, int]], list[int], int]:
    """Pack one period of tokens as a cyclic DSA instance. Returns (allocs, offsets, arena).

    Token position ``q`` is the "time" inside the period. An allocation at position ``s`` freed at
    position ``f`` occupies ``[s, f)``; if the free falls in a later period the allocation also
    occupies ``[0, f)`` of the next period, so it has two pieces. An allocation that is not freed
    within one period (or lives longer) occupies the whole cycle. Items with two pieces are placed
    first (largest first), then the rest, each at the lowest offset free of every conflicting piece.
    """
    p = len(period_tokens)
    allocs: list[tuple[int, int]] = []
    pos_of: dict[int, int] = {}
    for q, (kind, a, b) in enumerate(period_tokens):
        if kind == 0:
            pos_of[q] = len(allocs)
            allocs.append((a, b))
    n = len(allocs)
    lo1 = [0] * n
    hi1 = [p] * n  # default: occupies the whole cycle
    lo2 = [0] * n
    hi2 = [0] * n
    for q, (kind, a, _b) in enumerate(period_tokens):
        if kind != 1 or a >= p:
            continue
        src = q - a
        k = pos_of.get(src % p)
        if k is None:
            continue
        s = src % p
        if src >= 0:
            lo1[k], hi1[k], lo2[k], hi2[k] = s, q, 0, 0
        else:
            lo1[k], hi1[k], lo2[k], hi2[k] = s, p, 0, q
    sizes = np.array([-(-sz // 512) * 512 for sz, _ in allocs], dtype=np.int64)
    L1, H1, L2, H2 = (np.array(x, dtype=np.int64) for x in (lo1, hi1, lo2, hi2))
    off = np.zeros(n, dtype=np.int64)
    placed = np.zeros(n, dtype=bool)

    def ov(a: int, b: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return (a < hi) & (lo < b)

    order = sorted(range(n), key=lambda i: (hi2[i] == 0, -int(sizes[i]), i))
    for i in order:
        hit = (
            ov(lo1[i], hi1[i], L1, H1)
            | ov(lo1[i], hi1[i], L2, H2)
            | ov(lo2[i], hi2[i], L1, H1)
            | ov(lo2[i], hi2[i], L2, H2)
        ) & placed
        busy = sorted((int(off[j]), int(off[j] + sizes[j])) for j in np.nonzero(hit)[0])
        pos = 0
        for lo, hi in busy:
            if lo - pos >= sizes[i]:
                break
            pos = max(pos, hi)
        off[i] = pos
        placed[i] = True
    arena = int(max((int(off[i] + sizes[i]) for i in range(n)), default=0))
    return allocs, [int(o) for o in off], arena


@register_policy("learned")
class LearnedPlanAllocator(AllocatorPolicy):
    """Watch, detect the step pattern, plan one step offline, serve later steps from the plan."""

    online = True
    empty_cache_releases_all = False

    def __init__(
        self,
        device: DeviceModel | None = None,
        *,
        min_repeats: int = 3,
        max_period: int = 200_000,
        check_growth: float = 1.25,
        conf: str | None = None,
    ) -> None:
        super().__init__(device)
        self.min_repeats = min_repeats
        self.max_period = max_period
        self.check_growth = check_growth
        self.fallback: NativeAllocator = BestFitGlobal(conf, device)
        self._tokens: list[Token] = []
        self._op_of_alloc: dict[Handle, int] = {}
        self._next = 1
        self._plan: _Plan | None = None
        self._arena_bytes = 0
        self._ordinal = 0  # position of the next token within the plan period
        self._synced = False
        self._next_check = 64
        self._live: dict[Handle, tuple[str, Any]] = {}  # kind, payload
        self._planned: list[tuple[int, int, Handle]] = []  # sorted (off, end, handle)
        self._allocated = 0
        self._requested = 0
        self.hits = 0
        self.fb_unplanned = 0
        self.fb_mismatch = 0
        self.fb_occupied = 0
        self.locks = 0
        self.desyncs = 0

    # -- pattern learning ---------------------------------------------------------------
    def _observe(self, tok: Token) -> None:
        self._tokens.append(tok)
        if self._synced:
            return
        if len(self._tokens) >= self._next_check:
            self._next_check = int(len(self._tokens) * self.check_growth) + 1
            self._try_lock()

    def _try_lock(self) -> None:
        p = find_period(self._tokens, self.min_repeats, self.max_period)
        if p is None:
            return
        block = tuple(self._tokens[-p:])
        if self._plan is not None:
            sig = self._plan.signature
            if len(sig) == len(block):
                for r in range(len(sig)):  # the same cycle seen from a different phase
                    if sig[r:] + sig[:r] == block:
                        self._synced = True
                        self._ordinal = r
                        self.locks += 1
                        return
        allocs, offsets, arena = solve_cyclic_plan(list(block))
        if not allocs:
            return
        arena = -(-arena // (2 * MiB)) * (2 * MiB)
        avail = self.device.available
        extra = arena - (self._plan.arena if self._plan else 0)
        if avail is not None and self.fallback.reserved_bytes() + self._arena_bytes + max(extra, 0) > avail:
            return  # cannot afford the arena; keep serving from the fallback
        self._plan = _Plan(p, allocs, offsets, arena, block)
        self._arena_bytes = max(self._arena_bytes, arena)
        self._update_fallback_capacity()
        self.fallback.empty_cache()  # drop the learning phase's cache now that a plan exists
        self.sim_events.extend(self.fallback.drain_events())
        self._synced = True
        self._ordinal = 0
        self.locks += 1

    def _update_fallback_capacity(self) -> None:
        avail = self.device.available
        if avail is not None:
            self.fallback.device = DeviceModel(capacity_bytes=max(avail - self._arena_bytes, 0))

    def _desync(self) -> None:
        self.desyncs += 1
        self._synced = False
        self._next_check = len(self._tokens) + 64

    # -- policy interface ----------------------------------------------------------------
    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Serve from the plan on a hit, else from the best-fit fallback."""
        tok: Token = (0, size, stream)
        planned_slot: int | None = None
        if self._plan is not None and self._synced:
            plan = self._plan
            expect = plan.signature[self._ordinal % plan.period]
            if expect == tok:
                ord_alloc = sum(1 for x in plan.signature[: self._ordinal % plan.period] if x[0] == 0)
                planned_slot = ord_alloc
            else:
                self.fb_mismatch += 1
                self._desync()
        elif self._plan is not None:
            self.fb_unplanned += 1
        else:
            self.fb_unplanned += 1
        h = self._next
        self._next += 1
        served = False
        if planned_slot is not None and self._plan is not None:
            off = self._plan.offsets[planned_slot]
            sz = -(-size // 512) * 512
            i = bisect.bisect_left(self._planned, (off, 0, 0))
            conflict = (i > 0 and self._planned[i - 1][1] > off) or (
                i < len(self._planned) and self._planned[i][0] < off + sz
            )
            if not conflict:
                self._planned.insert(i, (off, off + sz, h))
                self._live[h] = ("plan", (off, sz, size))
                self._allocated += sz
                self._requested += size
                self.hits += 1
                served = True
            else:
                self.fb_occupied += 1
        if not served:
            try:
                fh = self.fallback.malloc(size, stream, t)
            except OutOfMemory:
                self.sim_events.extend(self.fallback.drain_events())
                raise
            self.sim_events.extend(self.fallback.drain_events())
            self._live[h] = ("fb", fh)
        self._op_of_alloc[h] = len(self._tokens)
        was_synced = self._synced
        self._observe(tok)
        if was_synced and self._synced:
            self._ordinal += 1
        return h

    def free_requested(self, h: Handle, t: int = 0) -> None:
        """Program-level free."""
        kind, payload = self._live[h]
        if kind == "plan":
            _, sz, req = payload
            self._allocated -= sz
            self._requested -= req
        else:
            self.fallback.free_requested(payload, t)

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """Release the slot (planned) or the fallback block, and record the free token."""
        kind, payload = self._live.pop(h)
        dist = len(self._tokens) - self._op_of_alloc.pop(h)
        if kind == "plan":
            off = payload[0]
            i = bisect.bisect_left(self._planned, (off, 0, 0))
            del self._planned[i]
        else:
            self.fallback.free_completed(payload, t)
            self.sim_events.extend(self.fallback.drain_events())
        tok: Token = (1, dist, 0)
        if self._plan is not None and self._synced:
            expect = self._plan.signature[self._ordinal % self._plan.period]
            if expect != tok:
                self._desync()
        was_synced = self._synced
        self._observe(tok)
        if was_synced and self._synced:
            self._ordinal += 1

    def empty_cache(self, t: int = 0) -> None:
        """Release the fallback's cache; the plan arena is permanent."""
        self.fallback.empty_cache(t)
        self.sim_events.extend(self.fallback.drain_events())

    def reserved_bytes(self) -> int:
        """Fallback segments plus the plan arena."""
        return self.fallback.reserved_bytes() + self._arena_bytes

    def allocated_bytes(self) -> int:
        """Planned live bytes plus fallback allocated bytes."""
        return self._allocated + self.fallback.allocated_bytes()

    def requested_live_bytes(self) -> int:
        """Requested live bytes."""
        return self._requested + self.fallback.requested_live_bytes()

    def free_block_sizes(self) -> list[int]:
        """Fallback free blocks plus the arena gaps between planned live blocks."""
        sizes = self.fallback.free_block_sizes()
        pos = 0
        for lo, hi, _ in self._planned:
            if lo > pos:
                sizes.append(lo - pos)
            pos = max(pos, hi)
        if self._arena_bytes > pos:
            sizes.append(self._arena_bytes - pos)
        return sizes

    def stats(self) -> dict[str, Any]:
        """Hit and fallback counts (the requested report)."""
        total = self.hits + self.fb_unplanned + self.fb_mismatch + self.fb_occupied
        return {
            "hits": self.hits,
            "fallbacks": total - self.hits,
            "fallback_unplanned": self.fb_unplanned,
            "fallback_mismatch": self.fb_mismatch,
            "fallback_occupied": self.fb_occupied,
            "hit_rate": self.hits / total if total else 0.0,
            "locks": self.locks,
            "desyncs": self.desyncs,
            "arena_bytes": self._arena_bytes,
            "period_tokens": self._plan.period if self._plan else 0,
        }


_ = (EventKind, SimEvent)
