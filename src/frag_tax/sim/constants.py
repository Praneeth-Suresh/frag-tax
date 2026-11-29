"""Every allocator constant in one place, each with its PyTorch source citation.

Values are bytes. Source files are relative to ``refs/pytorch-v2.15.0`` (tag v2.15.0, commit
31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457).
"""

from __future__ import annotations

from frag_tax.units import GiB, MiB

# src: c10/core/AllocatorConfig.h:15-23 kSmallBuffer
SMALL_SEGMENT_SIZE = 2097152
"""A "small" allocation is carved from a 2 MiB segment (``kSmallBuffer``); also the small-pool page."""
MIN_BLOCK_SIZE = 512
"""Every request is rounded up to at least 512 bytes (``kMinBlockSize``)."""
SMALL_REQUEST_MAX = 1048576
"""Requests of at most 1 MiB use the small pool (``kSmallSize``)."""
LARGE_SEGMENT_THRESHOLD = 10485760
"""Below 10 MiB a large-pool request uses the default large segment size (``kMinLargeAlloc``)."""
LARGE_ROUNDING = 2097152
"""From 10 MiB on, the segment is the request rounded up to 2 MiB (``kRoundLarge``)."""
# src: c10/core/AllocatorConfig.h:338-338 large_segment_size_
DEFAULT_LARGE_SEGMENT_SIZE = 20 * MiB
"""Default ``large_segment_size_mb``: segment size for 1-10 MiB requests and large-pool page size."""

# src: c10/core/AllocatorConfig.cpp:12-17 kRoundUpPowerOfTwoIntervals
ROUNDUP_INTERVALS = 16
"""``roundup_power2_divisions`` has one slot per power-of-two interval from 1 MiB to 64 GiB."""
ROUNDUP_START = 1 * MiB
"""First interval start for ``roundup_power2_divisions`` (``kRoundUpPowerOfTwoStart``)."""

# src: c10/cuda/CUDACachingAllocator.cpp:418-457 growableReserveBytes
VA_RESERVE_EXTRA_DIVISOR = 8
"""An expandable segment reserves ``total + total / 8`` bytes (1 1/8 of the device) of address space."""
DEFAULT_TOTAL_MEMORY = 80 * GiB
"""``totalGlobalMem`` assumed when the capacity is unlimited (affects only the address-space reserve)."""

# Not PyTorch constants: simulator conventions for synthetic addresses.
ADDRESS_ALIGNMENT = 2 * MiB
INITIAL_ADDRESS = 0x7F00_0000_0000
