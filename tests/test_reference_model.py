"""Differential test of the native allocator against a deliberately naive re-derivation of the rules.

The reference below uses plain lists and linear scans (no sorted containers, no linked blocks), so
it shares no data-structure code with ``NativeAllocator``. It models the non-expandable path with
no ``max_split_size_mb``: rounding, pools, segment sizes, best fit with the (stream, size, segment
order, offset) tie-break, split thresholds, coalescing, the retry after a failed segment
allocation, ``empty_cache``, and capacity. Rules come from CUDACachingAllocator.cpp (round_size
L3207, get_allocation_size L3857, should_split L3837, get_free_block L3867, free_block L3664,
release_cached_blocks L4218).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from hypothesis import given
from hypothesis import strategies as st

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import OutOfMemory
from frag_tax.units import MiB
from tests.strategies import CAPACITY, SIZES

MIN_BLOCK, SMALL, LARGE_SEG, MIN_LARGE = 512, MiB, 20 * MiB, 10 * MiB


@dataclass
class Seg:
    stream: int
    small: bool
    order: int
    blocks: list[list[int]] = field(default_factory=list)  # [size, allocated(0/1), requested]


class Reference:
    def __init__(self, capacity: int | None) -> None:
        self.segs: list[Seg] = []
        self.capacity = capacity
        self.next_order = 0
        self.live: dict[int, tuple[Seg, int]] = {}  # handle -> (segment, identity token)
        self.tokens: dict[int, list[int]] = {}
        self.n = 0

    @staticmethod
    def rnd(size: int) -> int:
        return max(MIN_BLOCK, -(-size // MIN_BLOCK) * MIN_BLOCK)

    def total(self) -> int:
        return sum(sum(b[0] for b in s.blocks) for s in self.segs)

    def _find(self, r: int, stream: int) -> tuple[Seg, int] | None:
        best = None
        for s in self.segs:
            if s.stream != stream or s.small != (r <= SMALL):
                continue
            off = 0
            for i, b in enumerate(s.blocks):
                if not b[1] and b[0] >= r:
                    key = (b[0], s.order, off)
                    if best is None or key < best[0]:
                        best = (key, s, i)
                off += b[0]
        return None if best is None else (best[1], best[2])

    def _new_segment(self, r: int, stream: int) -> Seg | None:
        size = 2 * MiB if r <= SMALL else LARGE_SEG if r < MIN_LARGE else -(-r // (2 * MiB)) * 2 * MiB
        if self.capacity is not None and self.total() + size > self.capacity:
            return None
        s = Seg(stream, r <= SMALL, self.next_order, [[size, 0, 0]])
        self.next_order += 1
        self.segs.append(s)
        return s

    def empty_cache(self) -> None:
        self.segs = [s for s in self.segs if not (len(s.blocks) == 1 and not s.blocks[0][1])]

    def malloc(self, size: int, stream: int) -> int | None:
        r = self.rnd(size)
        found = self._find(r, stream)
        if found is None:
            seg = self._new_segment(r, stream)
            if seg is None:
                self.empty_cache()  # release_cached_blocks, then retry
                seg = self._new_segment(r, stream)
                if seg is None:
                    return None
            found = (seg, 0)
        seg, i = found
        blk = seg.blocks[i]
        rem = blk[0] - r
        split = rem >= MIN_BLOCK if seg.small else rem > SMALL
        if split:
            seg.blocks[i : i + 1] = [[r, 1, size], [rem, 0, 0]]
        else:
            blk[1], blk[2] = 1, size
        self.n += 1
        token = [self.n]
        seg.blocks[i].append(self.n)  # identity tag at index 3
        self.live[self.n] = (seg, self.n)
        self.tokens[self.n] = token
        return self.n

    def free(self, h: int) -> None:
        seg, tag = self.live.pop(h)
        i = next(k for k, b in enumerate(seg.blocks) if len(b) > 3 and b[3] == tag)
        seg.blocks[i] = [seg.blocks[i][0], 0, 0]
        if i + 1 < len(seg.blocks) and not seg.blocks[i + 1][1]:
            seg.blocks[i][0] += seg.blocks.pop(i + 1)[0]
        if i > 0 and not seg.blocks[i - 1][1]:
            seg.blocks[i - 1][0] += seg.blocks.pop(i)[0]

    def layout(self) -> list[tuple[bool, int, list[tuple[int, str]]]]:
        return [
            (not s.small, s.stream, [(b[0], "active_allocated" if b[1] else "inactive") for b in s.blocks])
            for s in self.segs
        ]


@st.composite
def scripts(draw: st.DrawFn) -> list[tuple[str, int, int]]:
    ops = []
    for _ in range(draw(st.integers(1, 70))):
        kind = draw(st.sampled_from("aaaafffe"))
        ops.append(
            (
                kind,
                draw(SIZES) if kind == "a" else draw(st.integers(0, 10**6)),
                draw(st.sampled_from([0, 0, 1])),
            )
        )
    return ops


@given(ops=scripts(), cap=CAPACITY)
def test_native_matches_the_naive_reference(ops: list[tuple[str, int, int]], cap: int | None) -> None:
    sim = NativeAllocator("", DeviceModel(capacity_bytes=cap))
    ref = Reference(cap)
    live: list[tuple[int, int]] = []
    for kind, a, stream in ops:
        if kind == "a":
            r = ref.malloc(a, stream)
            try:
                h = sim.malloc(a, stream)
            except OutOfMemory:
                assert r is None
            else:
                assert r is not None
                live.append((h, r))
        elif kind == "f" and live:
            h, r = live.pop(a % len(live))
            sim.free(h)
            ref.free(r)
        elif kind == "e":
            sim.empty_cache()
            ref.empty_cache()
        assert sim.reserved_bytes() == ref.total()
        assert [
            (lg, st_, [(sz, state) for _, sz, state in blocks]) for lg, st_, _, blocks in sim.layout()
        ] == ref.layout()


def test_reference_model_agrees_on_the_devlog_example() -> None:
    ref = Reference(None)
    hs = [ref.malloc(16 * MiB, 0) for _ in range(8)]
    for h in hs:
        assert h is not None
        ref.free(h)
    assert ref.total() == 128 * MiB
    for _ in range(4):
        ref.malloc(32 * MiB, 0)
    assert ref.total() == 256 * MiB


@pytest.mark.parametrize("size", [0, 1, 511, 512, MiB, MiB + 1, 10 * MiB - 512, 10 * MiB, 10 * MiB + 1])
def test_boundary_sizes_pool_and_segment(size: int) -> None:
    sim = NativeAllocator("")
    ref = Reference(None)
    sim.malloc(size, 0)
    ref.malloc(size, 0)
    assert sim.reserved_bytes() == ref.total()
