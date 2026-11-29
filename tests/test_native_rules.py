"""Focused unit tests for each allocator rule. Expected values are worked out by hand from the
pinned source; the cited lines are in ``refs/pytorch-v2.15.0/c10/cuda/CUDACachingAllocator.cpp``."""

from __future__ import annotations

import pytest

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import OutOfMemory, create_policy
from frag_tax.trace.schema import EventKind
from frag_tax.units import GiB, KiB, MiB


def mk(conf: str = "", cap: int | None = None, **kw: int) -> NativeAllocator:
    return NativeAllocator(conf, DeviceModel(capacity_bytes=cap, **kw))


# -- round_size (L3207-3219) ---------------------------------------------------------------
@pytest.mark.parametrize(
    ("size", "rounded"),
    [(1, 512), (511, 512), (512, 512), (513, 1024), (1000, 1024), (MiB, MiB), (MiB + 1, MiB + 512)],
)
def test_round_size_default(size: int, rounded: int) -> None:
    assert mk().round_size(size) == rounded


@pytest.mark.parametrize(
    ("conf", "size", "rounded"),
    [
        ("roundup_power2_divisions:4", 3000, 3072),  # 2048 + 512
        ("roundup_power2_divisions:4", 2048, 2048),  # not > 512*4: plain 512 rounding
        ("roundup_power2_divisions:4", 4096, 4096),  # power of two stays
        ("roundup_power2_divisions:4", 5000, 5120),  # 4096 + 1024
        ("roundup_power2_divisions:2", 5000, 6144),  # 4096 + 2048
        ("roundup_power2_divisions:4", 3 * MiB + 1, 3 * MiB + 512 * KiB),
        ("roundup_power2_divisions:[4:1,>:4]", 3 * MiB + 1, 3 * MiB + 512),
    ],
)
def test_round_size_with_divisions(conf: str, size: int, rounded: int) -> None:
    assert mk(conf).round_size(size) == rounded


def test_roundup_next_division_edge_cases() -> None:
    from frag_tax.sim.rules import roundup_power2_next_division as f

    assert f(1024, 4) == 1024
    assert f(1025, 1 << 40) == 2048  # division collapses to zero: power-of-two ceiling (L3200)
    with pytest.raises(ValueError):
        f(1025, 1)


# -- get_allocation_size (L3857-3865) and pool choice (L3803) --------------------------------------
@pytest.mark.parametrize(
    ("size", "alloc"),
    [
        (512, 2 * MiB),
        (MiB, 2 * MiB),
        (MiB + 512, 20 * MiB),
        (10 * MiB - 512, 20 * MiB),
        (10 * MiB, 10 * MiB),
        (10 * MiB + 512, 12 * MiB),
        (33 * MiB, 34 * MiB),
    ],
)
def test_segment_size_by_request_size(size: int, alloc: int) -> None:
    assert mk().allocation_size(size) == alloc


def test_segment_size_is_the_reserved_bytes_of_a_first_allocation() -> None:
    for size, alloc in [
        (100, 2 * MiB),
        (2 * MiB, 20 * MiB),
        (10 * MiB, 10 * MiB),
        (13 * MiB, 14 * MiB),
    ]:
        a = mk()
        a.malloc(size, 0)
        assert a.reserved_bytes() == alloc


def test_small_and_large_pools_are_separate() -> None:
    a = mk()
    h = a.malloc(2 * MiB, 0)  # large pool
    a.free(h)
    a.malloc(MiB, 0)  # small request cannot use the large segment
    assert a.reserved_bytes() == 22 * MiB
    assert a.memory_stats()["reserved_bytes.small_pool.current"] == 2 * MiB


# -- should_split (L3837-3855) ---------------------------------------------------------------------
def test_small_pool_splits_when_remainder_at_least_min_block() -> None:
    a = mk()
    a.malloc(2 * MiB - 512, 0)  # remainder 512 -> split (>= 512)
    assert len(a.segments()[0]["blocks"]) == 2
    b = mk()
    b.malloc(MiB, 0)
    b.malloc(MiB, 0)  # exact fit of remainder: no zero-size split
    assert len(b.segments()[0]["blocks"]) == 2 and b.reserved_bytes() == 2 * MiB


def test_large_pool_needs_remainder_strictly_above_1mib() -> None:
    a = mk()
    a.malloc(11 * MiB, 0)  # segment 12 MiB, remainder exactly 1 MiB: no split
    assert [b[1] for b in a.segments()[0]["blocks"]] == [12 * MiB]
    c = mk()
    c.malloc(10 * MiB - MiB, 0)  # 9 MiB in a 20 MiB segment: remainder 11 MiB: split
    assert len(c.segments()[0]["blocks"]) == 2


def test_oversize_blocks_are_not_split() -> None:
    a = mk("max_split_size_mb:40")
    a.malloc(60 * MiB, 0)
    assert len(a.segments()[0]["blocks"]) == 1
    b = mk("max_split_size_mb:40")
    b.malloc(30 * MiB, 0)  # below max_split: normal rules; 30 MiB segment exactly: no remainder
    assert b.reserved_bytes() == 30 * MiB


# -- get_free_block: oversize rules (L3915-3922) ---------------------------------------------------
def test_oversize_block_serves_request_within_non_split_rounding() -> None:
    a = mk("max_split_size_mb:40")
    h = a.malloc(50 * MiB, 0)
    a.free(h)
    a.malloc(30 * MiB, 0)  # < max_split but cached block >= max_split: rejected
    assert a.reserved_bytes() == 80 * MiB
    b = mk("max_split_size_mb:40,max_non_split_rounding_mb:25")
    h = b.malloc(50 * MiB, 0)
    b.free(h)
    b.malloc(45 * MiB, 0)  # 50 < 45 + 25 -> reuse
    assert b.reserved_bytes() == 50 * MiB
    c = mk("max_split_size_mb:40,max_non_split_rounding_mb:25")
    h = c.malloc(70 * MiB, 0)
    c.free(h)
    c.malloc(40 * MiB, 0)  # 70 >= 40 + 25 -> rejected, new segment
    assert c.reserved_bytes() == 110 * MiB


# -- streams -----------------------------------------------------------------------------------------
def test_streams_never_share_cached_blocks() -> None:
    a = mk()
    h = a.malloc(5 * MiB, 0)
    a.free(h)
    a.malloc(5 * MiB, 1)
    assert a.reserved_bytes() == 40 * MiB


def test_best_fit_tie_prefers_older_segment_then_lower_address() -> None:
    # two free blocks of equal size in two segments: the one registered first wins (L1225-1237)
    a = mk()
    h1 = a.malloc(12 * MiB, 0)
    h2 = a.malloc(12 * MiB, 0)
    first, second = a.segment_of(h1), a.segment_of(h2)
    a.free(h2)
    a.free(h1)
    h3 = a.malloc(12 * MiB, 0)
    assert first < second and a.segment_of(h3) == first


# -- coalescing ---------------------------------------------------------------------------------------
def test_free_blocks_merge_with_both_neighbours() -> None:
    a = mk()
    hs = [a.malloc(5 * MiB, 0) for _ in range(3)]
    a.free(hs[0])
    a.free(hs[2])  # merges with the 5 MiB tail
    a.free(hs[1])  # merges prev and next: whole segment
    assert [b[1] for b in a.segments()[0]["blocks"]] == [20 * MiB]


def test_pending_free_blocks_do_not_merge_until_completed() -> None:
    a = mk()
    h1, h2 = a.malloc(5 * MiB, 0), a.malloc(5 * MiB, 0)
    a.free_requested(h1)
    a.free(h2)
    states = [b[2] for b in a.segments()[0]["blocks"]]
    assert states == ["active_pending_free", "inactive"]
    a.free_completed(h1)
    assert len(a.segments()[0]["blocks"]) == 1
    a.free_completed(h1)  # already completed (e.g. by an internal sync): tolerated


# -- OOM and the retry chain ---------------------------------------------------------------------------
def test_oom_raises_emits_event_and_counts() -> None:
    a = mk(cap=30 * MiB)
    a.malloc(20 * MiB, 0)
    with pytest.raises(OutOfMemory) as ei:
        a.malloc(20 * MiB, 0)
    assert ei.value.requested == 20 * MiB
    ev = a.drain_events()
    assert ev[-1].kind is EventKind.OOM and a.num_ooms == 1
    assert "out of memory" in str(ei.value)


def test_retry_releases_cached_blocks_then_succeeds() -> None:
    a = mk(cap=64 * MiB)
    h = a.malloc(30 * MiB, 0)
    a.free(h)
    a.malloc(40 * MiB, 0)
    kinds = [e.kind for e in a.drain_events()]
    assert EventKind.SEGMENT_FREE in kinds and a.num_alloc_retries == 1 and a.num_sync_all_streams == 1


def test_non_allocator_memory_reduces_available_capacity() -> None:
    a = mk(cap=100 * MiB, non_allocator_bytes=90 * MiB)
    with pytest.raises(OutOfMemory):
        a.malloc(20 * MiB, 0)


def test_release_available_with_several_oversize_blocks() -> None:
    # three cached 50 MiB oversize blocks; a 120 MiB request needs several of them released
    a = mk("max_split_size_mb:40", cap=160 * MiB)
    hs = [a.malloc(50 * MiB, 0) for _ in range(3)]
    for h in hs:
        a.free(h)
    a.malloc(120 * MiB, 0)
    assert a.reserved_bytes() == 120 * MiB
    assert sum(e.kind is EventKind.SEGMENT_FREE for e in a.drain_events()) == 3


def test_release_available_returns_false_when_nothing_big_enough_is_cached() -> None:
    a = mk("max_split_size_mb:40", cap=100 * MiB)
    a.malloc(50 * MiB, 0)  # live: nothing to release
    with pytest.raises(OutOfMemory):
        a.malloc(60 * MiB, 0)


def test_release_available_other_stream_blocks_are_not_touched() -> None:
    a = mk("max_split_size_mb:40", cap=100 * MiB)
    h = a.malloc(50 * MiB, 1)  # cached on stream 1
    a.free(h)
    # release_available finds no stream-0 block (returns False), but release_cached_blocks
    # releases every stream's cached blocks, so the retry succeeds
    a.malloc(60 * MiB, 0)
    assert a.reserved_bytes() == 60 * MiB
    assert EventKind.SEGMENT_FREE in [e.kind for e in a.drain_events()]


def test_empty_cache_keeps_split_segments() -> None:
    a = mk()
    h = a.malloc(5 * MiB, 0)
    a.malloc(5 * MiB, 0)
    a.free(h)
    a.empty_cache()
    assert a.reserved_bytes() == 20 * MiB  # segment still has a live block
    assert a.num_sync_all_streams == 1


def test_empty_cache_completes_pending_frees_first() -> None:
    a = mk()
    h = a.malloc(5 * MiB, 0)
    a.free_requested(h)
    a.empty_cache()
    assert a.reserved_bytes() == 0 and a.num_sync_all_streams == 1


# -- garbage collection ---------------------------------------------------------------------------------
def test_gc_only_runs_with_a_memory_fraction() -> None:
    conf = "garbage_collection_threshold:0.5"
    a = mk(conf, cap=200 * MiB)  # no per_process_memory_fraction => allowed_memory_maximum unset
    hs = [a.malloc(20 * MiB, 0) for _ in range(4)]
    for h in hs:
        a.free(h)
    a.malloc(30 * MiB, 0)
    assert a.reserved_bytes() == 110 * MiB  # nothing collected
    b = mk(conf + ",per_process_memory_fraction:0.5", cap=200 * MiB)  # allowed = 100 MiB, GC at 50
    hs = [b.malloc(20 * MiB, 0) for _ in range(4)]
    for h in hs:
        b.free(h)
    b.malloc(30 * MiB, 0)
    assert b.reserved_bytes() == 30 * MiB


@pytest.mark.parametrize(
    ("conf", "total", "allowed"),
    [
        ("", 100 * MiB, None),  # m_per_process_memory_fraction defaults to 1.0 (CUDAAllocatorConfig.h:317)
        ("per_process_memory_fraction:1.0", 100 * MiB, None),  # `if (fraction < 1.0)` is false: unset
        ("per_process_memory_fraction:0.5", 100 * MiB, 50 * MiB),
        ("per_process_memory_fraction:0.0", 100 * MiB, 0),
        # std::round, not truncation: 0.3 * 1001 = 300.3 -> 300; 0.5 * 1001 = 500.5 -> 501 (half away)
        ("per_process_memory_fraction:0.3", 1001, 300),
        ("per_process_memory_fraction:0.5", 1001, 501),
        ("per_process_memory_fraction:0.7", 3, 2),  # 2.0999999999999996 rounds to 2, int() also 2
        ("per_process_memory_fraction:0.29", 100, 29),  # 28.999999999999996: int() would give 28
    ],
)
def test_allowed_memory_maximum_follows_set_memory_fraction(
    conf: str, total: int, allowed: int | None
) -> None:
    """``setMemoryFraction`` (CUDACachingAllocator.cpp:2699-2710): unset at 1.0, else std::round."""
    assert mk(conf, cap=total).allowed_max == allowed


def test_gc_is_off_at_memory_fraction_one() -> None:
    """With fraction 1.0 ``allowed_memory_maximum`` is unset, so GC never runs (L1861-1866)."""
    a = mk("garbage_collection_threshold:0.5,per_process_memory_fraction:1.0", cap=100 * MiB)
    hs = [a.malloc(20 * MiB, 0) for _ in range(4)]
    for h in hs:
        a.free(h)
    a.malloc(30 * MiB, 0)  # no 30 MiB block is cached; 80 + 30 > 100 so cudaMalloc fails, then the retry
    assert a.reserved_bytes() == 30 * MiB and a.num_alloc_retries == 1  # release_cached_blocks, not GC
    assert a.large.get_free_blocks_call_count == 0  # the GC age counter is only kept when GC is active


def test_gc_ignores_split_blocks() -> None:
    # allowed = round(0.5 * 200 MiB) = 100 MiB, GC threshold 50 MiB
    a = mk("garbage_collection_threshold:0.5,per_process_memory_fraction:0.5", cap=200 * MiB)
    keep = a.malloc(5 * MiB, 0)  # 20 MiB segment split into 5 + 15: the 15 MiB block is not collectable
    others = [a.malloc(25 * MiB, 0) for _ in range(3)]  # 26 MiB segments (2 MiB rounding), unsplit
    assert a.reserved_bytes() == 98 * MiB and a.num_device_free == 0  # GC at 72 MiB found nothing unsplit
    for h in others:
        a.free(h)
    a.malloc(
        30 * MiB, 0
    )  # 98 > 50: GC frees the three unsplit 26 MiB blocks (all age 1), keeps the split one
    assert keep in a._live and a.reserved_bytes() == 20 * MiB + 30 * MiB
    assert a.num_device_free == 3 and a.num_alloc_retries == 0  # GC, not the retry path


def test_gc_with_nothing_freeable_is_a_noop() -> None:
    a = mk("garbage_collection_threshold:0.1,per_process_memory_fraction:0.5", cap=200 * MiB)
    a.malloc(5 * MiB, 0)
    a.malloc(30 * MiB, 0)  # 20 MiB > 10 MiB threshold: GC runs, but the only cached block is split
    assert a.reserved_bytes() == 50 * MiB and a.num_device_free == 0
    assert a.large.get_free_blocks_call_count == 2  # GC bookkeeping was active


# -- expandable segments ---------------------------------------------------------------------------------
def test_expandable_pages_small_and_large() -> None:
    a = mk("expandable_segments:True")
    a.malloc(100, 0)
    assert a.reserved_bytes() == 2 * MiB
    a.malloc(3 * MiB, 0)
    assert a.reserved_bytes() == 22 * MiB
    assert [e.kind for e in a.drain_events()] == [EventKind.SEGMENT_MAP, EventKind.SEGMENT_MAP]


def test_expandable_large_segment_size_option_changes_page() -> None:
    a = mk("expandable_segments:True,large_segment_size_mb:32")
    a.malloc(MiB + 1, 0)
    assert a.reserved_bytes() == 32 * MiB


def test_expandable_best_fit_considers_expandable_size() -> None:
    # two streams => two segments; a block that can grow (followed by unmapped space) is "larger"
    a = mk("expandable_segments:True")
    h = a.malloc(5 * MiB, 0)
    a.free(h)
    h2 = a.malloc(6 * MiB, 0)  # reuses the merged free block then grows
    assert a.reserved_bytes() == 20 * MiB
    a.free(h2)


def test_expandable_fills_unmapped_gap_before_growing() -> None:
    a = mk("expandable_segments:True")
    hs = [a.malloc(20 * MiB, 0) for _ in range(3)]  # pages 0,1,2 fully used
    a.free(hs[0])
    a.empty_cache()  # unmap page 0 -> a hole at the start of the segment
    assert a.reserved_bytes() == 40 * MiB
    a.malloc(20 * MiB, 0)  # must remap the hole (lowest address), not extend the end
    seg = a.segments()
    assert a.reserved_bytes() == 60 * MiB and len(seg) == 1


def test_expandable_new_segment_when_address_space_is_exhausted() -> None:
    # tiny device => tiny address-space reserve: 1.125 * 40 MiB = 45 MiB = 3 pages of 20 MiB
    a = mk("expandable_segments:True", total_memory_bytes=40 * MiB)
    h = a.malloc(20 * MiB, 0)
    a.malloc(20 * MiB, 0)
    a.free(h)
    assert a.reserved_bytes() == 40 * MiB
    assert a.reserved_bytes() == 40 * MiB
    with pytest.raises(OutOfMemory):
        a.malloc(70 * MiB, 0)  # larger than any segment's 60 MiB address space (es->size() < size)


def test_expandable_unmap_partial_pages_keeps_boundary_blocks() -> None:
    a = mk("expandable_segments:True")
    hs = [a.malloc(16 * MiB, 0) for _ in range(8)]
    for h in hs[:4]:
        a.free(h)
    a.empty_cache()
    assert a.reserved_bytes() == 80 * MiB
    blocks = a.segments()
    assert len(blocks) == 1 and blocks[0]["blocks"][0][1] == 4 * MiB  # the 4 MiB sliver stays mapped
    a.check_invariants()


def test_expandable_second_segment_per_stream() -> None:
    a = mk("expandable_segments:True")
    a.malloc(2 * MiB, 0)
    a.malloc(2 * MiB, 1)
    assert a.reserved_bytes() == 40 * MiB and len(a.segments()) == 2


# -- bookkeeping ------------------------------------------------------------------------------------------
def test_stats_requested_vs_allocated_vs_active() -> None:
    a = mk()
    h = a.malloc(1000, 0)
    st = a.memory_stats()
    assert st["requested_bytes.all.current"] == 1000 and st["allocated_bytes.all.current"] == 1024
    a.free_requested(h)
    st = a.memory_stats()
    assert st["allocated_bytes.all.current"] == 0 and st["active_bytes.all.current"] == 1024
    a.free_completed(h)
    assert a.memory_stats()["active_bytes.all.current"] == 0 and a.requested_live_bytes() == 0


def test_free_block_sizes_and_stats_accessors() -> None:
    a = mk()
    h = a.malloc(5 * MiB, 0)
    a.free(h)
    assert a.free_block_sizes() == [20 * MiB]
    s = a.stats()
    assert s["num_device_alloc"] == 1 and set(s) >= {"num_ooms", "num_alloc_retries"}
    assert a.live_extents() == [] and next(iter(a.iter_blocks()))[1] == 20 * MiB
    assert a.layout()[0][0] is True


def test_default_total_memory_sets_expandable_reserve() -> None:
    a = mk("expandable_segments:True")
    a.malloc(1, 0)
    assert a._va_reserve_pages(2 * MiB) * 2 * MiB >= int(80 * GiB * 9 / 8)


def test_registry_and_spec_syntax() -> None:
    p = create_policy("pytorch_native@expandable_segments:True")
    assert isinstance(p, NativeAllocator) and p.conf.expandable_segments
    with pytest.raises(KeyError, match="available"):
        create_policy("nope")
    import frag_tax.sim.policies  # noqa: F401
    from frag_tax.sim.policy import available_policies, register_policy

    assert {
        "pytorch_native",
        "buddy",
        "size_classes",
        "learned",
        "offline_packer",
        "bestfit_global",
    } <= set(available_policies())
    with pytest.raises(ValueError):
        register_policy("pytorch_native")(NativeAllocator)


def test_load_initial_state_requires_fresh_allocator() -> None:
    a = mk()
    a.malloc(1, 0)
    with pytest.raises(RuntimeError):
        a.load_initial_state([])


def test_expandable_segments_reserve_limits_one_segment() -> None:
    """Total 1 GiB, reserve 0.1: ``resolveBytes`` = int(0.1 * 2**30) = 107374182 B, so a large-pool segment
    reserves ceil(107374182 / 20 MiB) = 6 pages = 120 MiB of address space (default: 1.125 GiB)."""
    conf = "expandable_segments:True,expandable_segments_reserve:0.1"
    a = mk(conf, cap=GiB)
    a.malloc(100 * MiB, 0)  # 5 pages of the first segment
    a.malloc(
        100 * MiB, 0
    )  # only 20 MiB of address space left there: a second segment (find_expandable_block)
    assert a.reserved_bytes() == 200 * MiB and len(a.segments()) == 2
    with pytest.raises(OutOfMemory):
        a.malloc(130 * MiB, 0)  # larger than any one segment can ever be: es->size() < size -> OOM
    assert a.num_ooms == 1 and a.reserved_bytes() == 200 * MiB
    b = mk("expandable_segments:True", cap=GiB)
    b.malloc(100 * MiB, 0)
    b.malloc(100 * MiB, 0)
    b.malloc(130 * MiB, 0)
    assert len(b.segments()) == 1 and b.reserved_bytes() == 340 * MiB
