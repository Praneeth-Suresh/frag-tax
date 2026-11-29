"""The allocator's pure decisions: sizes, thresholds and tie-free predicates.

Each function is one rule of ``DeviceCachingAllocator`` with its source citation, free of allocator
state so it can be tested on its own (``tests/test_rules.py``). The stateful rules (search, split,
merge, release) are in :mod:`frag_tax.sim.native`.
"""

from __future__ import annotations

import math

from frag_tax.sim.blocks import PoolKind
from frag_tax.sim.config import AllocConf, ReserveSpec
from frag_tax.sim.constants import (
    LARGE_ROUNDING,
    LARGE_SEGMENT_THRESHOLD,
    MIN_BLOCK_SIZE,
    SMALL_REQUEST_MAX,
    SMALL_SEGMENT_SIZE,
    VA_RESERVE_EXTRA_DIVISOR,
)


def roundup_power2_next_division(size: int, divisions: int) -> int:
    """Round ``size`` up to the next of ``divisions`` equal steps inside its power-of-two interval."""
    # src: c10/cuda/CUDACachingAllocator.cpp:3188-3205 roundup_power2_next_division
    if size & (size - 1) == 0:
        return size
    if divisions < 2:
        raise ValueError("Only 2 or more divisions are supported")
    power2_floor = 1 << (size.bit_length() - 1)
    power2_division = power2_floor >> (divisions.bit_length() - 1)
    if power2_division == 0:
        return power2_floor << 1
    round_size_floor = size & ~(power2_division - 1)
    return size if round_size_floor == size else round_size_floor + power2_division


def round_size(size: int, conf: AllocConf) -> int:
    """Block size that serves a request: at least 512 B, a multiple of 512 B or a power-2 division."""
    # src: c10/cuda/CUDACachingAllocator.cpp:3207-3219 round_size
    if size < MIN_BLOCK_SIZE:
        return MIN_BLOCK_SIZE
    divisions = conf.divisions_for(size)
    if divisions > 1 and size > MIN_BLOCK_SIZE * divisions:
        return roundup_power2_next_division(size, divisions)
    return MIN_BLOCK_SIZE * ((size + MIN_BLOCK_SIZE - 1) // MIN_BLOCK_SIZE)


def pool_kind_for(rounded_size: int) -> PoolKind:
    """Small pool up to and including 1 MiB, large pool above (on the *rounded* size)."""
    # src: c10/cuda/CUDACachingAllocator.cpp:3803-3827 get_pool
    return PoolKind.SMALL if rounded_size <= SMALL_REQUEST_MAX else PoolKind.LARGE


def segment_size_for(rounded_size: int, conf: AllocConf) -> int:
    """Bytes requested from the driver when no cached block fits (``get_allocation_size``)."""
    # src: c10/cuda/CUDACachingAllocator.cpp:3857-3865 get_allocation_size
    if rounded_size <= SMALL_REQUEST_MAX:
        return SMALL_SEGMENT_SIZE
    if rounded_size < LARGE_SEGMENT_THRESHOLD:
        return conf.large_segment_size
    return LARGE_ROUNDING * ((rounded_size + LARGE_ROUNDING - 1) // LARGE_ROUNDING)


def should_split(
    block_size: int, request_size: int, pool: PoolKind, expandable: bool, conf: AllocConf
) -> bool:
    """Whether the remainder of a block becomes a new free block after serving ``request_size``."""
    # src: c10/cuda/CUDACachingAllocator.cpp:3837-3855 should_split
    remaining = block_size - request_size
    if pool is PoolKind.SMALL or expandable:
        return remaining >= MIN_BLOCK_SIZE
    return request_size < conf.max_split_size and remaining > SMALL_REQUEST_MAX


def block_acceptable(request_size: int, block_size: int, conf: AllocConf) -> bool:
    """The oversize rules of the free-block search: may this block serve this request?"""
    # src: c10/cuda/CUDACachingAllocator.cpp:3915-3922 oversize rules
    if request_size < conf.max_split_size and block_size >= conf.max_split_size:
        return False  # never hand an oversize block to a normal request
    return not (
        request_size >= conf.max_split_size and block_size >= request_size + conf.max_non_split_rounding_size
    )  # an oversize block may be rounded up, but only within max_non_split_rounding_mb


def allowed_memory_maximum(fraction: float | None, total_memory: int | None) -> int | None:
    """``allowed_memory_maximum``: the per-process cap, or ``None`` when no cap applies.

    PyTorch sets it only for a fraction strictly below 1.0 and rounds half away from zero
    (``std::round``). ``fraction=None`` is the default 1.0. ``total_memory=None`` (an unlimited
    device model) has no cap either.
    """
    if fraction is None or total_memory is None:
        return None
    # src: c10/cuda/CUDACachingAllocator.cpp:2699-2710 setMemoryFraction (fraction < 1.0, std::round)
    if fraction >= 1.0:
        return None
    return math.floor(fraction * float(total_memory) + 0.5)


def va_reserve_pages(total_memory: int, page: int, reserve_spec: ReserveSpec | None = None) -> int:
    """Pages of address space reserved per expandable segment.

    The default is 1 1/8 of device memory. ``expandable_segments_reserve`` replaces it, capped at
    that default (every stream in a trace is untagged, so only the global setting applies).
    """
    # src: c10/cuda/CUDACachingAllocator.cpp:418-457 growableReserveBytes
    reserve = total_memory + total_memory // VA_RESERVE_EXTRA_DIVISOR
    if reserve_spec is not None:
        # src: c10/cuda/CUDAAllocatorConfig.h:125-132 clamp_reserve_bytes
        reserve = min(reserve_spec.resolve_bytes(total_memory), reserve)
    # src: c10/cuda/CUDACachingAllocator.cpp:1088-1090 numSegments
    return (reserve + page - 1) // page


def pages_to_map(offset: int, size: int, page: int) -> int:
    """Whole pages needed to back ``size`` bytes starting at page-aligned ``offset``."""
    # src: c10/cuda/CUDACachingAllocator.cpp:538-540 map (first and last page of the range)
    return (offset + size + page - 1) // page - offset // page


def whole_pages_inside(offset: int, size: int, page: int) -> tuple[int, int]:
    """``(first, end)`` page indexes of the pages lying entirely inside ``[offset, offset+size)``."""
    # src: c10/cuda/CUDACachingAllocator.cpp:662-673 unmap (whole free pages only)
    return (offset + page - 1) // page, (offset + size) // page
