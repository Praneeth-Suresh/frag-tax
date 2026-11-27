"""The PyTorch devlog's worked examples (2026-06-01, 'When does fragmentation occur ...').

The published numbers are reproduced exactly. Each test replays the same sequence of
``torch.empty`` / ``del`` calls the post uses (uint8 tensors of N MiB on one stream).
"""

from __future__ import annotations

from frag_tax.sim.native import NativeAllocator
from frag_tax.units import MiB


def _alloc(sim: NativeAllocator, n: int, mib: float) -> list[int]:
    return [sim.malloc(int(mib * MiB), 0, 0) for _ in range(n)]


def _free(sim: NativeAllocator, hs: list[int]) -> None:
    for h in hs:
        sim.free(h)
    hs.clear()


def _reserved_mib(sim: NativeAllocator) -> int:
    return sim.reserved_bytes() // MiB


def _blocks(sim: NativeAllocator, segment: int = 0) -> list[tuple[int, str]]:
    return [(sz // MiB, st) for _, sz, st in sim.segments()[segment]["blocks"]]


def test_segments_blocks_and_splitting() -> None:
    sim = NativeAllocator("")
    t = _alloc(sim, 1, 32)
    assert _blocks(sim) == [(32, "active_allocated")]
    _free(sim, t)
    ts = _alloc(sim, 2, 16)
    assert _blocks(sim) == [(16, "active_allocated"), (16, "active_allocated")]
    sim.free(ts[0])
    assert _blocks(sim) == [(16, "inactive"), (16, "active_allocated")]  # cannot merge across live
    sim.free(ts[1])
    assert _blocks(sim) == [(32, "inactive")]  # merged back to 32M


def test_small_then_large_bad_order_256mib() -> None:
    sim = NativeAllocator("expandable_segments:False")
    small = _alloc(sim, 8, 16)
    assert _reserved_mib(sim) == 128
    assert len(sim.segments()) == 8
    _free(sim, small)
    assert _reserved_mib(sim) == 128  # eight separate 16 MiB segments, cannot merge
    large = _alloc(sim, 4, 32)
    assert _reserved_mib(sim) == 256
    _free(sim, large)


def test_large_then_small_good_order_128mib() -> None:
    sim = NativeAllocator("expandable_segments:False")
    large = _alloc(sim, 4, 32)
    assert _reserved_mib(sim) == 128
    _free(sim, large)
    assert _reserved_mib(sim) == 128
    small = _alloc(sim, 8, 16)
    assert _reserved_mib(sim) == 128  # each 32 MiB segment split into two 16 MiB blocks
    assert all(_blocks(sim, i) == [(16, "active_allocated")] * 2 for i in range(4))
    _free(sim, small)


def test_expandable_eight_16mib_maps_140mib_step_by_step() -> None:
    sim = NativeAllocator("expandable_segments:True")
    expected_mapped = [20, 40, 60, 80, 80, 100, 120, 140]  # devlog walk-through, steps 1-6
    expected_free_tail = [4, 8, 12, 16, 0, 4, 8, 12]
    ts = []
    for i in range(8):
        ts += _alloc(sim, 1, 16)
        assert _reserved_mib(sim) == expected_mapped[i]
        tail = [b for b in _blocks(sim) if b[1] == "inactive"]
        assert (tail[0][0] if tail else 0) == expected_free_tail[i]
    assert _reserved_mib(sim) == 140  # "7 large pages: 140 MiB for 128 MiB of allocations"
    _free(sim, ts)
    assert _blocks(sim) == [(140, "inactive")]  # one merged free block
    big = _alloc(sim, 4, 32)  # 4x32 MiB fit without mapping any new page
    assert _reserved_mib(sim) == 140
    _free(sim, big)


def test_expandable_pins_splits_while_blocks_live() -> None:
    sim = NativeAllocator("expandable_segments:True")
    ts = _alloc(sim, 4, 16)
    assert _reserved_mib(sim) == 80
    sim.free(ts[0])
    sim.free(ts[2])  # keep #1 and #3 alive
    assert [b[1] for b in _blocks(sim)] == [
        "inactive",
        "active_allocated",
        "inactive",
        "active_allocated",
        "inactive",
    ]
    big = _alloc(sim, 1, 32)  # the largest free block is only 16M (+16M tail): segment must grow
    assert _reserved_mib(sim) > 80
    sim.free(big[0])
    for h in (ts[1], ts[3]):
        sim.free(h)
    assert len(_blocks(sim)) == 1  # all merged
    before = sim.reserved_bytes()
    big = _alloc(sim, 1, 32)
    assert sim.reserved_bytes() == before  # fits without growing after the full free


def test_one_mib_loophole() -> None:
    # 2M then 0.5M, expandable: 20 MiB large page + 2 MiB small page
    sim = NativeAllocator("expandable_segments:True")
    a = _alloc(sim, 1, 2)
    _free(sim, a)
    _alloc(sim, 1, 0.5)
    assert _reserved_mib(sim) == 22
    # 2M then 2M reuses the large segment
    sim2 = NativeAllocator("expandable_segments:True")
    a2 = _alloc(sim2, 1, 2)
    _free(sim2, a2)
    _alloc(sim2, 1, 2)
    assert _reserved_mib(sim2) == 20
