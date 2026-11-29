"""The pure allocator rules in ``frag_tax.sim.rules``, with hand-derived expectations."""

from __future__ import annotations

import pytest

from frag_tax.sim import rules
from frag_tax.sim.blocks import PoolKind
from frag_tax.sim.config import parse_alloc_conf
from frag_tax.units import GiB, MiB

DEFAULT = parse_alloc_conf("")


def test_pool_boundary_is_on_the_rounded_size() -> None:
    assert rules.pool_kind_for(MiB) is PoolKind.SMALL
    assert rules.pool_kind_for(MiB + 512) is PoolKind.LARGE
    assert rules.pool_kind_for(rules.round_size(MiB + 1, DEFAULT)) is PoolKind.LARGE


@pytest.mark.parametrize(
    ("size", "segment"),
    [
        (512, 2 * MiB),
        (MiB, 2 * MiB),
        (MiB + 512, 20 * MiB),
        (10 * MiB - 512, 20 * MiB),
        (10 * MiB, 10 * MiB),
        (10 * MiB + 512, 12 * MiB),
        (12 * MiB, 12 * MiB),
    ],
)
def test_segment_size(size: int, segment: int) -> None:
    assert rules.segment_size_for(size, DEFAULT) == segment


def test_should_split_thresholds() -> None:
    small, large = PoolKind.SMALL, PoolKind.LARGE
    assert rules.should_split(2 * MiB, 2 * MiB - 512, small, False, DEFAULT)  # remainder 512: split
    assert not rules.should_split(1024, 600, small, False, DEFAULT)  # remainder 424 < 512
    assert not rules.should_split(12 * MiB, 11 * MiB, large, False, DEFAULT)  # remainder exactly 1 MiB
    assert rules.should_split(12 * MiB, 11 * MiB - 512, large, False, DEFAULT)  # remainder 1 MiB + 512
    assert rules.should_split(12 * MiB, 11 * MiB, large, True, DEFAULT)  # expandable: >= 512 suffices
    capped = parse_alloc_conf("max_split_size_mb:40")
    assert not rules.should_split(100 * MiB, 40 * MiB, large, False, capped)  # request >= max_split


def test_block_acceptable_oversize_rules() -> None:
    conf = parse_alloc_conf("max_split_size_mb:40")  # max_non_split_rounding defaults to 20 MiB
    assert rules.block_acceptable(30 * MiB, 39 * MiB, conf)
    assert not rules.block_acceptable(30 * MiB, 40 * MiB, conf)  # oversize block, normal request
    assert rules.block_acceptable(45 * MiB, 64 * MiB, conf)  # 64 < 45 + 20
    assert not rules.block_acceptable(45 * MiB, 65 * MiB, conf)  # 65 >= 45 + 20
    assert rules.block_acceptable(10 * MiB, 10 * GiB, DEFAULT)  # unlimited max_split: no oversize


def test_page_arithmetic() -> None:
    assert rules.pages_to_map(0, 16 * MiB, 20 * MiB) == 1
    assert rules.pages_to_map(20 * MiB, 21 * MiB, 20 * MiB) == 2
    assert rules.whole_pages_inside(0, 64 * MiB, 20 * MiB) == (0, 3)
    assert rules.whole_pages_inside(128 * MiB, 12 * MiB, 20 * MiB) == (7, 7)  # no whole page: empty
    assert rules.whole_pages_inside(5 * MiB, 40 * MiB, 20 * MiB) == (1, 2)


def test_va_reserve_is_nine_eighths_of_the_device_in_pages() -> None:
    assert rules.va_reserve_pages(80 * GiB, 20 * MiB) * 20 * MiB >= 90 * GiB
    assert rules.va_reserve_pages(40 * MiB, 20 * MiB) == 3  # 45 MiB -> 3 pages


def test_allowed_memory_maximum_without_a_device_size_or_fraction() -> None:
    assert rules.allowed_memory_maximum(None, 100) is None
    assert rules.allowed_memory_maximum(0.5, None) is None
    assert rules.allowed_memory_maximum(0.999, 1000) == 999


def test_va_reserve_follows_expandable_segments_reserve() -> None:
    """``growableReserveBytes`` (CUDACachingAllocator.cpp:418-458) with a global reserve: the reserve is
    ``resolveBytes`` (CUDAAllocatorConfig.h:33-46) capped at 9/8 of the device (``clamp_reserve_bytes``)."""
    total, page = 80 * GiB, 20 * MiB
    assert rules.va_reserve_pages(total, page) == 4608  # 90 GiB / 20 MiB, the default
    quarter = parse_alloc_conf("expandable_segments_reserve:0.25").expandable_segments_reserve
    assert rules.va_reserve_pages(total, page, quarter) == 1024  # 20 GiB / 20 MiB
    assert rules.va_reserve_pages(total, 2 * MiB, quarter) == 10240
    two_gib = parse_alloc_conf("expandable_segments_reserve:2G").expandable_segments_reserve
    assert rules.va_reserve_pages(total, page, two_gib) == 103  # ceil(2048 MiB / 20 MiB)
    huge = parse_alloc_conf("expandable_segments_reserve:200G").expandable_segments_reserve
    assert rules.va_reserve_pages(total, page, huge) == 4608  # capped at the full 90 GiB reserve
    sat = parse_alloc_conf("expandable_segments_reserve:1e30G").expandable_segments_reserve
    assert sat is not None and sat.resolve_bytes(total) == 2**64 - 1  # saturates, then the cap applies
    assert rules.va_reserve_pages(total, page, sat) == 4608
