"""Faithful re-implementation of PyTorch's native CUDA caching allocator (``DeviceCachingAllocator``).

Reference: ``refs/pytorch-v2.15.0`` (tag v2.15.0, commit 31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457).
Every rule below carries a ``# src: <file>:<first>-<last> <anchor>`` comment. ``tests/test_citations.py``
checks that each range exists in the pinned file and contains its anchor text.

**Online policy**: it uses only the past, exactly as the real allocator does.

Fidelity contract (``docs/simulator.md``, ADR-0001): reserved, allocated, active and requested
bytes and the block layout (offset of every block inside its segment) equal the real allocator's.
Absolute addresses differ. Out of scope for v1: CUDA-graph private pools, ``MemPool`` custom
allocators, NCCL registration, IPC sharing, memory outside the allocator.

Cross-stream semantics: the real allocator keeps a block unavailable while CUDA events recorded
by ``record_stream`` are pending (``event_count > 0``). Here that state is the ``pending`` flag:
:meth:`NativeAllocator.free_requested` sets it, :meth:`NativeAllocator.free_completed` clears it
and merges the block, mirroring ``FREE_REQUESTED`` / ``FREE_COMPLETED`` trace entries.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from sortedcontainers import SortedKeyList

from frag_tax.sim.config import (
    DEFAULT_LARGE_SEGMENT_SIZE,
    K_MIN_BLOCK_SIZE,
    K_MIN_LARGE_ALLOC,
    K_ROUND_LARGE,
    K_SMALL_BUFFER,
    K_SMALL_SIZE,
    AllocConf,
    DeviceModel,
    parse_alloc_conf,
)
from frag_tax.sim.policy import (
    AllocatorPolicy,
    Handle,
    OutOfMemory,
    SimEvent,
    register_policy,
)
from frag_tax.trace.schema import EventKind, InitialSegment
from frag_tax.units import GiB

log = logging.getLogger(__name__)

DEFAULT_TOTAL_MEMORY = 80 * GiB
"""``totalGlobalMem`` assumed when the device capacity is unlimited (sets VA reserve only)."""


class _Seg:
    """An ``ExpandableSegment`` (virtual reservation + mapped pages)."""

    __slots__ = ("base", "mapped_pages", "page", "pages")

    def __init__(self, base: int, page: int, pages: int) -> None:
        self.base = base
        self.page = page
        self.pages = pages  # max_handles_
        self.mapped_pages = 0

    @property
    def size(self) -> int:
        # src: c10/cuda/CUDACachingAllocator.cpp:893-895 size
        return self.pages * self.page


class _Block:
    """A ``Block``. ``prev``/``next`` are address-order neighbours inside one segment."""

    __slots__ = (
        "addr",
        "allocated",
        "counter",
        "gc_base",
        "mapped",
        "next",
        "pending",
        "pool",
        "prev",
        "requested",
        "seg",
        "size",
        "stream",
    )

    def __init__(self, stream: int, size: int, pool: _Pool | None, addr: int) -> None:
        self.stream = stream
        self.size = size
        self.pool = pool
        self.addr = addr
        self.requested = 0
        self.allocated = False
        self.pending = False  # event_count > 0
        self.mapped = True
        self.prev: _Block | None = None
        self.next: _Block | None = None
        self.counter = -1
        self.gc_base = 0
        self.seg: _Seg | None = None

    def is_split(self) -> bool:
        return self.prev is not None or self.next is not None

    def splice(self, before: _Block | None, after: _Block | None) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:283-293 splice
        if before:
            before.next = self
        self.prev = before
        if after:
            after.prev = self
        self.next = after


def _size_key(b: _Block) -> tuple[int, int, int, int]:
    # src: c10/cuda/CUDACachingAllocator.cpp:1225-1237 BlockComparatorSizeCounterAddress
    return (b.stream, b.size, b.counter, b.addr)


def _addr_key(b: _Block) -> tuple[int, int]:
    # src: c10/cuda/CUDACachingAllocator.cpp:1240-1245 BlockComparatorAddress
    return (b.stream, b.addr)


class _Pool:
    """A ``BlockPool``: free blocks ordered by (stream, size, registration counter, address)."""

    def __init__(self, small: bool) -> None:
        self.is_small = small
        # src: c10/cuda/CUDACachingAllocator.cpp:204-221 BlockPool
        self.blocks: SortedKeyList[_Block] = SortedKeyList(key=_size_key)
        self.unmapped: SortedKeyList[_Block] = SortedKeyList(key=_addr_key)
        self.get_free_blocks_call_count = 0

    def insert(self, b: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:297-304 insert_into_blocks
        b.gc_base = self.get_free_blocks_call_count
        self.blocks.add(b)

    def erase(self, b: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:306-311 erase_from_blocks
        self.blocks.remove(b)


@dataclass
class _Params:
    """``AllocParams``."""

    stream: int
    size: int
    pool: _Pool
    alloc_size: int
    expandable: bool
    block: _Block | None = None


_STAT_KEYS = ("reserved", "allocated", "active", "requested", "inactive_split")


class NativeAllocator(AllocatorPolicy):
    """Byte-exact model of PyTorch's native caching allocator for one device.

    Args:
        conf: Parsed settings, a ``PYTORCH_CUDA_ALLOC_CONF`` string, or ``None`` for defaults.
        device: Device capacity model. ``capacity_bytes=None`` never runs out of memory.
    """

    online = True

    def __init__(
        self, conf: AllocConf | str | None = None, device: DeviceModel | None = None
    ) -> None:
        super().__init__(device)
        self.conf = parse_alloc_conf(conf) if not isinstance(conf, AllocConf) else conf
        self.small = _Pool(True)
        self.large = _Pool(False)
        self._live: dict[Handle, _Block] = {}
        self._blocks: set[_Block] = set()
        self._next_handle = 1
        self._next_base = 0x7F00_0000_0000
        self._reg_counter = 0
        self.total_allocated = 0  # total_allocated_memory == reserved bytes
        # stats[kind][0] aggregate, [1] small pool, [2] large pool
        self.stats_cur: dict[str, list[int]] = {k: [0, 0, 0] for k in _STAT_KEYS}
        self.num_ooms = 0
        self.num_alloc_retries = 0
        self.num_sync_all_streams = 0
        self.num_device_alloc = 0
        self.num_device_free = 0
        self.num_segments = 0
        frac = self.conf.per_process_memory_fraction
        total = self.device.total
        # src: c10/cuda/CUDACachingAllocator.cpp:2689-2712 setMemoryFraction (allowed_memory_maximum)
        self.allowed_max: int | None = (
            int(frac * total) if frac is not None and total is not None else None
        )

    # -- small helpers --------------------------------------------------------------------
    def _bump(self, kind: str, small: bool, delta: int) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:3829-3835 get_stat_types_for_pool
        s = self.stats_cur[kind]
        s[0] += delta
        s[1 if small else 2] += delta

    def _emit(self, kind: EventKind, addr: int, size: int, stream: int, base: int | None = None) -> None:
        self.sim_events.append(SimEvent(kind, addr, size, stream, addr if base is None else base))

    def _new_block(
        self, stream: int, size: int, pool: _Pool | None, addr: int
    ) -> _Block:
        b = _Block(stream, size, pool, addr)
        self._blocks.add(b)
        return b

    def _delete_block(self, b: _Block) -> None:
        self._blocks.discard(b)

    def _fresh_counter(self) -> int:
        # src: c10/cuda/CUDACachingAllocator.cpp:3544-3547 registration_counter_global.fetch_add
        c = self._reg_counter
        self._reg_counter += 1
        return c

    def _fresh_base(self, span: int) -> int:
        base = self._next_base
        self._next_base += (span + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024) * (2 * 1024 * 1024)
        self._next_base += 2 * 1024 * 1024  # guard gap so segments are never address-adjacent
        return base

    # -- configuration-dependent rules ---------------------------------------------------
    @staticmethod
    def _roundup_power2_next_division(size: int, divisions: int) -> int:
        # src: c10/cuda/CUDACachingAllocator.cpp:3188-3206 roundup_power2_next_division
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

    def round_size(self, size: int) -> int:
        """Round a request to the allocator's block size (``round_size``)."""
        # src: c10/cuda/CUDACachingAllocator.cpp:3207-3219 round_size
        if size < K_MIN_BLOCK_SIZE:
            return K_MIN_BLOCK_SIZE
        divisions = self.conf.divisions_for(size)
        if divisions > 1 and size > K_MIN_BLOCK_SIZE * divisions:
            return self._roundup_power2_next_division(size, divisions)
        return K_MIN_BLOCK_SIZE * ((size + K_MIN_BLOCK_SIZE - 1) // K_MIN_BLOCK_SIZE)

    def allocation_size(self, size: int) -> int:
        """Segment size requested from the driver for a rounded request (``get_allocation_size``)."""
        # src: c10/cuda/CUDACachingAllocator.cpp:3857-3865 get_allocation_size
        if size <= K_SMALL_SIZE:
            return K_SMALL_BUFFER
        if size < K_MIN_LARGE_ALLOC:
            return self.conf.large_segment_size
        return K_ROUND_LARGE * ((size + K_ROUND_LARGE - 1) // K_ROUND_LARGE)

    def _pool_for(self, size: int) -> _Pool:
        # src: c10/cuda/CUDACachingAllocator.cpp:3803-3827 get_pool
        return self.small if size <= K_SMALL_SIZE else self.large

    def _should_split(self, block: _Block, size: int, expandable: bool) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:3837-3855 should_split
        remaining = block.size - size
        assert block.pool is not None
        if block.pool.is_small or expandable:
            return remaining >= K_MIN_BLOCK_SIZE
        return size < self.conf.max_split_size and remaining > K_SMALL_SIZE

    def _gc_active(self) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:3871-3878 get_free_block (gc counter guard)
        return self.allowed_max is not None and self.conf.garbage_collection_threshold > 0.0

    # -- malloc ---------------------------------------------------------------------------
    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Serve a request exactly as ``DeviceCachingAllocator::malloc`` does.

        Raises:
            OutOfMemory: after the free-and-retry chain also failed.
        """
        # src: c10/cuda/CUDACachingAllocator.cpp:1825-2113 malloc
        # (process_events is replaced by explicit FREE_COMPLETED events from the trace)
        rsize = self.round_size(size)
        pool = self._pool_for(rsize)
        p = _Params(stream, rsize, pool, self.allocation_size(rsize), self.conf.expandable_segments)

        # src: c10/cuda/CUDACachingAllocator.cpp:1852-1858 block_found = get_free_block || callbacks
        # (no free-memory callbacks are registered in a stock process, so the 2nd arm is false)
        found = self._get_free_block(p)
        if not found:
            # src: c10/cuda/CUDACachingAllocator.cpp:1861-1866 garbage_collect_cached_blocks
            if self._gc_active():
                self._garbage_collect_cached_blocks()
            # src: c10/cuda/CUDACachingAllocator.cpp:1873-1873 alloc_block
            found = self._alloc_block(p, False)
            if not found:
                # src: c10/cuda/CUDACachingAllocator.cpp:1877-1897 retry chain
                # (try_mempool_fallback is false without user mempools)
                found = (self._release_available_cached_blocks(p) and self._alloc_block(p, False)) or (
                    self._release_cached_blocks() and self._alloc_block(p, True)
                )
        if not found:
            # src: c10/cuda/CUDACachingAllocator.cpp:1950-1962 OOM trace entry and counter
            self.num_ooms += 1
            avail = self.device.available
            free = 0 if avail is None else max(avail - self.total_allocated, 0)
            self._emit(EventKind.OOM, free, p.size, stream)
            raise OutOfMemory(p.alloc_size, self.total_allocated, self.stats_cur["allocated"][0])

        assert p.block is not None
        split = self._should_split(p.block, p.size, p.expandable)
        blk = self._alloc_found_block(p, size, split)
        h = self._next_handle
        self._next_handle += 1
        self._live[h] = blk
        return h

    def _get_free_block(self, p: _Params) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:3867-3925 get_free_block
        pool = p.pool
        if self._gc_active():
            pool.get_free_blocks_call_count += 1
        blocks = pool.blocks
        idx = blocks.bisect_key_left((p.stream, p.size, -1, 0))
        n = len(blocks)
        if idx == n or blocks[idx].stream != p.stream:
            return False
        it = blocks[idx]
        if it.seg is not None:
            if p.expandable:
                # src: c10/cuda/CUDACachingAllocator.cpp:3886-3900 expandable_size best fit
                def expandable_size(b: _Block) -> int:
                    return b.size + (b.next.size if b.next is not None and not b.next.mapped else 0)

                j = idx + 1
                while (
                    it.seg is not None
                    and j < n
                    and blocks[j].stream == p.stream
                    and expandable_size(blocks[j]) < expandable_size(it)
                ):
                    it = blocks[j]
                    j += 1
            else:
                # src: c10/cuda/CUDACachingAllocator.cpp:3901-3912 expandable turned off
                j = idx + 1
                while j < n and blocks[j].seg is not None and blocks[j].stream == p.stream:
                    j += 1
                if j == n or blocks[j].stream != p.stream:
                    return False
                it = blocks[j]
        # src: c10/cuda/CUDACachingAllocator.cpp:3915-3922 oversize rules
        if p.size < self.conf.max_split_size and it.size >= self.conf.max_split_size:
            return False
        if p.size >= self.conf.max_split_size and (
            it.size >= p.size + self.conf.max_non_split_rounding_size
        ):
            return False
        p.block = it
        pool.erase(it)
        return True

    def _alloc_found_block(self, p: _Params, orig_size: int, split_remainder: bool) -> _Block:
        # src: c10/cuda/CUDACachingAllocator.cpp:2234-2340 alloc_found_block
        size = p.size
        pool = p.pool
        block = p.block
        assert block is not None
        already_split = block.is_split()
        small = pool.is_small
        if split_remainder:
            remaining = block
            block = self._new_block(p.stream, size, pool, remaining.addr)
            block.seg = remaining.seg
            block.counter = remaining.counter
            block.prev = remaining.prev
            if block.prev:
                block.prev.next = block
            block.next = remaining
            remaining.prev = block
            remaining.addr += size
            remaining.size -= size
            pool.insert(remaining)
            if already_split and block.seg is None:
                self._bump("inactive_split", small, -block.size)
            elif block.seg is None:
                self._bump("inactive_split", small, remaining.size)
        elif already_split and block.seg is None:
            self._bump("inactive_split", small, -block.size)
        block.allocated = True
        block.requested = orig_size
        self._bump("allocated", small, block.size)
        self._bump("active", small, block.size)
        self._bump("requested", small, block.requested)
        return block

    # -- segment acquisition ---------------------------------------------------------------
    def _alloc_block(self, p: _Params, is_retry: bool) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:4003-4159 alloc_block
        size = p.alloc_size
        if is_retry:
            self.num_alloc_retries += 1
        if self.allowed_max is not None and self.total_allocated + size > self.allowed_max:
            return False
        if p.expandable:
            p.block = self._try_allocate_expandable_block(p.stream, p.pool, p.size)
            return p.block is not None
        avail = self.device.available
        if avail is not None and self.total_allocated + size > avail:
            return False  # cudaMalloc returned cudaErrorMemoryAllocation
        base = self._fresh_base(size)
        self.total_allocated += size
        blk = self._new_block(p.stream, size, p.pool, base)
        blk.counter = self._fresh_counter()
        self._bump("reserved", p.pool.is_small, size)
        self.num_segments += 1
        self.num_device_alloc += 1
        self._emit(EventKind.SEGMENT_ALLOC, base, size, p.stream)
        p.block = blk
        return True

    def _va_reserve_pages(self, page: int) -> int:
        # src: c10/cuda/CUDACachingAllocator.cpp:418-438 growableReserveBytes (1 1/8 of totalGlobalMem)
        total = self.device.total if self.device.total is not None else DEFAULT_TOTAL_MEMORY
        reserve = total + total // 8
        # src: c10/cuda/CUDACachingAllocator.cpp:1088-1090 numSegments
        return (reserve + page - 1) // page

    def _find_expandable_block(self, stream: int, pool: _Pool, size: int) -> _Block | None:
        # src: c10/cuda/CUDACachingAllocator.cpp:3490-3548 find_expandable_block
        def allocatable(b: _Block | None) -> bool:
            return b is not None and not b.allocated and not b.pending

        def has_available_address_space(b: _Block | None) -> bool:
            nbytes = 0
            while nbytes < size and allocatable(b):
                assert b is not None
                nbytes += b.size
                b = b.next
            return nbytes >= size

        unm = pool.unmapped
        idx = unm.bisect_key_left((stream, 0))
        while idx < len(unm) and unm[idx].stream == stream:
            c = unm[idx]
            # a free segment may sit right before the lowest unmapped address
            if allocatable(c.prev):
                c = c.prev  # type: ignore[assignment]
            if has_available_address_space(c):
                return c
            idx += 1
        page = K_SMALL_BUFFER if pool.is_small else self.conf.large_segment_size
        seg = _Seg(self._fresh_base(0), page, self._va_reserve_pages(page))
        # src: c10/cuda/CUDACachingAllocator.cpp:3530-3538 es->size() < size -> nullptr
        if seg.size < size:
            return None
        self._next_base = seg.base + seg.size + 2 * 1024 * 1024
        cand = self._new_block(stream, seg.size, pool, seg.base)
        cand.mapped = False
        cand.seg = seg
        cand.counter = self._fresh_counter()
        pool.unmapped.add(cand)
        return cand

    def _seg_map(self, to_map: _Block, size: int) -> int:
        """``ExpandableSegment::map``: map whole pages covering ``size``; 0 on physical OOM."""
        # src: c10/cuda/CUDACachingAllocator.cpp:538-659 map
        seg = to_map.seg
        assert seg is not None
        begin = (to_map.addr - seg.base) // seg.page
        end = (to_map.addr - seg.base + size + seg.page - 1) // seg.page
        npages = end - begin
        avail = self.device.available
        if avail is not None and self.total_allocated + npages * seg.page > avail:
            return 0  # cuMemCreate returned CUDA_ERROR_OUT_OF_MEMORY; pages rolled back
        seg.mapped_pages += npages
        return npages * seg.page

    def _map_block(self, to_map: _Block, size: int) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:3550-3623 map_block
        assert not to_map.mapped and size <= to_map.size
        mapped_size = self._seg_map(to_map, size)
        if mapped_size == 0:
            return False
        pool = to_map.pool
        assert pool is not None
        pool.unmapped.remove(to_map)
        to_map.mapped = True
        if mapped_size < to_map.size:
            remaining = self._new_block(
                to_map.stream, to_map.size - mapped_size, pool, to_map.addr + mapped_size
            )
            remaining.mapped = False
            remaining.seg = to_map.seg
            remaining.counter = to_map.counter
            remaining.splice(to_map, to_map.next)
            pool.unmapped.add(remaining)
            to_map.size = mapped_size
        self._try_merge_blocks(to_map, to_map.prev, pool)
        self._try_merge_blocks(to_map, to_map.next, pool)
        pool.insert(to_map)
        self.total_allocated += mapped_size
        self._bump("reserved", pool.is_small, mapped_size)
        self.num_device_alloc += 1
        self._emit(EventKind.SEGMENT_MAP, to_map.addr, mapped_size, to_map.stream,
                   to_map.seg.base if to_map.seg else None)
        return True

    def _try_allocate_expandable_block(
        self, stream: int, pool: _Pool, size: int
    ) -> _Block | None:
        # src: c10/cuda/CUDACachingAllocator.cpp:3625-3662 try_allocate_expandable_block
        cand = self._find_expandable_block(stream, pool, size)
        if cand is None:
            return None
        if not cand.mapped and not self._map_block(cand, min(cand.size, size)):
            return None
        assert cand.mapped
        while cand.size < size:
            remaining = size - cand.size
            new_cand = cand.next
            assert new_cand is not None
            if not self._map_block(new_cand, min(remaining, new_cand.size)):
                return None
            cand = new_cand
        pool.erase(cand)
        return cand

    # -- freeing ----------------------------------------------------------------------------
    def free_requested(self, h: Handle, t: int = 0) -> None:
        """The program freed ``h``; the block stays unusable until :meth:`free_completed`."""
        # src: c10/cuda/CUDACachingAllocator.cpp:2560-2621 free_locked (stream_uses non-empty branch)
        block = self._live[h]
        self._begin_free(block)
        block.pending = True

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """The events of ``h`` completed; coalesce it with free neighbours."""
        # src: c10/cuda/CUDACachingAllocator.cpp:4538-4575 process_events (event_count-- then free_block)
        block = self._live.pop(h, None)
        if block is None:  # already completed by an internal synchronize (OOM retry / empty_cache)
            return
        assert block.pending and not block.allocated
        block.pending = False
        self._free_block(block)

    def free(self, h: Handle, t: int = 0) -> None:
        """Free without any delay: ``free_locked`` -> ``free_block`` (no recorded stream uses)."""
        # src: c10/cuda/CUDACachingAllocator.cpp:2600-2614 free_block (else branch of free_locked)
        block = self._live.pop(h)
        self._begin_free(block)
        self._free_block(block)

    def _begin_free(self, block: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:2560-2575 free_locked (allocated=false; stats)
        assert block.allocated and block.pool is not None
        block.allocated = False
        self._bump("allocated", block.pool.is_small, -block.size)

    def _free_block(self, block: _Block) -> None:
        """Move a block into the pool of cached free blocks, merging with free neighbours."""
        # src: c10/cuda/CUDACachingAllocator.cpp:3664-3740 free_block
        pool = block.pool
        assert pool is not None
        original_block_size = block.size
        requested_size = block.requested
        net_blocks = 0
        net_size = 0
        for cand in (block.prev, block.next):
            subsumed = self._try_merge_blocks(block, cand, pool)
            if subsumed > 0:
                net_blocks -= 1
                net_size -= subsumed
        pool.insert(block)
        if block.is_split():
            net_blocks += 1
            net_size += block.size
        if block.seg is None:
            self._bump("inactive_split", pool.is_small, net_size)
        self._bump("active", pool.is_small, -original_block_size)
        self._bump("requested", pool.is_small, -requested_size)

    def _try_merge_blocks(self, dst: _Block, src: _Block | None, pool: _Pool) -> int:
        """Merge ``src`` into ``dst`` if both are free and equally mapped. Returns bytes merged."""
        # src: c10/cuda/CUDACachingAllocator.cpp:3742-3774 try_merge_blocks
        if src is None or src.allocated or src.pending or dst.mapped != src.mapped:
            return 0
        assert dst.is_split() and src.is_split()
        if dst.prev is src:  # [src dst]
            dst.addr = src.addr
            dst.prev = src.prev
            if dst.prev:
                dst.prev.next = dst
        else:  # [dst src]
            dst.next = src.next
            if dst.next:
                dst.next.prev = dst
        subsumed = src.size
        dst.size += subsumed
        if src.mapped:
            pool.erase(src)
        else:
            pool.unmapped.remove(src)
        self._delete_block(src)
        return subsumed

    # -- releasing cached memory ---------------------------------------------------------------
    def empty_cache(self, t: int = 0) -> None:
        """``torch.cuda.empty_cache()``."""
        # src: c10/cuda/CUDACachingAllocator.cpp:2729-2734 emptyCache
        self._release_cached_blocks()

    def _synchronize_and_free_events(self) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:4435-4466 synchronize_and_free_events
        self.num_sync_all_streams += 1
        pend = [(h, b) for h, b in self._live.items() if b.pending]
        for h, b in pend:
            del self._live[h]
            b.pending = False
            self._free_block(b)

    def _release_cached_blocks(self) -> bool:
        # src: c10/cuda/CUDACachingAllocator.cpp:4218-4262 release_cached_blocks
        self._synchronize_and_free_events()
        self._release_blocks(self.large)
        self._release_blocks(self.small)
        return True

    def _release_blocks(self, pool: _Pool) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:4408-4430 release_blocks
        to_unmap: list[_Block] = []
        for block in list(pool.blocks):
            if block.seg is not None:
                to_unmap.append(block)
            elif block.prev is None and block.next is None:
                self._release_block(block)
        for block in to_unmap:
            self._unmap_block(block)
            if block.prev is None and block.next is None:
                self._release_expandable_segment(block)

    def _release_expandable_segment(self, block: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:4264-4276 release_expandable_segment
        assert block.pool is not None
        block.pool.unmapped.remove(block)
        self._delete_block(block)

    def _release_block(self, block: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:4278-4328 release_block
        pool = block.pool
        assert pool is not None and block.seg is None
        self.num_device_free += 1
        self.num_segments -= 1
        self._emit(EventKind.SEGMENT_FREE, block.addr, block.size, block.stream)
        self.total_allocated -= block.size
        self._bump("reserved", pool.is_small, -block.size)
        pool.erase(block)
        self._delete_block(block)

    def _unmap_block(self, block: _Block) -> None:
        # src: c10/cuda/CUDACachingAllocator.cpp:4330-4406 unmap_block
        seg = block.seg
        pool = block.pool
        assert seg is not None and pool is not None
        # src: c10/cuda/CUDACachingAllocator.cpp:662-673 unmap (whole free pages only)
        off = block.addr - seg.base
        begin = (off + seg.page - 1) // seg.page
        end = (off + block.size) // seg.page
        if begin >= end:
            return
        un_addr = seg.base + begin * seg.page
        un_size = (end - begin) * seg.page
        seg.mapped_pages -= end - begin
        pool.erase(block)
        before_size = un_addr - block.addr
        if before_size > 0:
            before_free = self._new_block(block.stream, before_size, pool, block.addr)
            before_free.seg = block.seg
            before_free.counter = block.counter
            before_free.splice(block.prev, block)
            pool.insert(before_free)
        after_size = block.size - (before_size + un_size)
        if after_size > 0:
            after_free = self._new_block(block.stream, after_size, pool, un_addr + un_size)
            after_free.seg = block.seg
            after_free.counter = block.counter
            after_free.splice(block, block.next)
            pool.insert(after_free)
        block.addr = un_addr
        block.size = un_size
        block.mapped = False
        self._try_merge_blocks(block, block.prev, pool)
        self._try_merge_blocks(block, block.next, pool)
        pool.unmapped.add(block)
        self.total_allocated -= un_size
        self._bump("reserved", pool.is_small, -un_size)
        self.num_device_free += 1
        self._emit(EventKind.SEGMENT_UNMAP, un_addr, un_size, block.stream, seg.base)

    def _release_available_cached_blocks(self, p: _Params) -> bool:
        """Free one (or several) oversize cached blocks big enough for ``p``."""
        # src: c10/cuda/CUDACachingAllocator.cpp:4161-4216 release_available_cached_blocks
        if self.conf.max_split_size == (1 << 64) - 1:
            return False
        pool = p.pool
        key_size = p.size if p.size >= self.conf.max_split_size else self.conf.max_split_size
        blocks = pool.blocks
        snap = list(blocks)
        idx = blocks.bisect_key_left((p.stream, key_size, -1, 0))
        n = len(snap)
        if idx == n or snap[idx].stream != p.stream or snap[idx].seg is not None:
            if idx == 0:
                return False
            total_released = 0
            idx -= 1  # the largest block for the correct stream
            while (
                total_released < key_size
                and snap[idx].size >= self.conf.max_split_size
                and snap[idx].stream == p.stream
            ):
                cur = snap[idx]
                is_first = idx == 0
                if not is_first:
                    idx -= 1
                if cur.seg is None:
                    total_released += cur.size
                    self._release_block(cur)
                if is_first:
                    break
            if total_released < key_size:
                return False
        else:
            self._release_block(snap[idx])
        return True

    def _garbage_collect_cached_blocks(self) -> None:
        """Release old, unsplit cached large blocks when reserved exceeds the GC threshold."""
        # src: c10/cuda/CUDACachingAllocator.cpp:3936-4001 garbage_collect_cached_blocks
        assert self.allowed_max is not None
        gc_threshold = int(self.conf.garbage_collection_threshold * float(self.allowed_max))
        if self.total_allocated <= gc_threshold:
            return
        target = self.total_allocated - gc_threshold
        reclaimed = 0
        pool = self.large

        def gc_count(b: _Block) -> int:
            return pool.get_free_blocks_call_count - b.gc_base

        total_age = 0
        freeable = 0
        for b in pool.blocks:
            if not b.is_split():
                total_age += gc_count(b)
                freeable += 1
        if freeable == 0:
            return
        freed = True
        while reclaimed < target and freed and freeable > 0:
            age_threshold = total_age / freeable
            freed = False
            for block in list(pool.blocks):
                if not block.is_split() and block.seg is None and gc_count(block) >= age_threshold:
                    freed = True
                    reclaimed += block.size
                    total_age -= gc_count(block)
                    freeable -= 1
                    self._release_block(block)

    # -- observation ------------------------------------------------------------------------------
    def reserved_bytes(self) -> int:
        """Bytes obtained from the device: sum of segments plus mapped expandable pages."""
        return self.total_allocated

    def allocated_bytes(self) -> int:
        """PyTorch ``allocated_bytes.all.current``: sum of ``block.size`` of live blocks."""
        return self.stats_cur["allocated"][0]

    def requested_live_bytes(self) -> int:
        """PyTorch ``requested_bytes.all.current``."""
        return self.stats_cur["requested"][0]

    def free_block_sizes(self) -> list[int]:
        """Sizes of cached free blocks (expandable blocks include their unmapped headroom)."""
        return [b.size for b in self.small.blocks] + [b.size for b in self.large.blocks]

    def memory_stats(self) -> dict[str, int]:
        """Counters named like ``torch.cuda.memory_stats()`` (aggregate and per pool)."""
        out: dict[str, int] = {}
        names = {
            "reserved": "reserved_bytes",
            "allocated": "allocated_bytes",
            "active": "active_bytes",
            "requested": "requested_bytes",
            "inactive_split": "inactive_split_bytes",
        }
        for k, nm in names.items():
            for i, scope in enumerate(("all", "small_pool", "large_pool")):
                out[f"{nm}.{scope}.current"] = self.stats_cur[k][i]
        out["num_ooms"] = self.num_ooms
        out["num_alloc_retries"] = self.num_alloc_retries
        out["segment.all.current"] = self.num_segments
        return out

    def stats(self) -> dict[str, Any]:
        """Counters for result tables."""
        return {
            "num_ooms": self.num_ooms,
            "num_alloc_retries": self.num_alloc_retries,
            "num_device_alloc": self.num_device_alloc,
            "num_device_free": self.num_device_free,
            "num_sync_all_streams": self.num_sync_all_streams,
        }

    def segments(self) -> list[dict[str, Any]]:
        """A snapshot like ``torch.cuda.memory._snapshot()['segments']`` with *relative* offsets.

        One entry per segment, or per contiguous mapped range for expandable segments.
        ``blocks`` lists ``(offset, size, state)`` with ``offset`` relative to the entry start.
        """
        heads = [b for b in self._blocks if b.mapped and (b.prev is None or not b.prev.mapped)]
        heads.sort(key=lambda b: (b.counter, b.addr))
        out: list[dict[str, Any]] = []
        for h in heads:
            assert h.pool is not None
            blocks: list[tuple[int, int, str]] = []
            off = 0
            cur: _Block | None = h
            while cur is not None and cur.mapped:
                state = (
                    "active_allocated"
                    if cur.allocated
                    else "active_pending_free"
                    if cur.pending
                    else "inactive"
                )
                blocks.append((off, cur.size, state))
                off += cur.size
                cur = cur.next
            out.append(
                {
                    "addr": h.addr,
                    "total_size": off,
                    "stream": h.stream,
                    "is_large": not h.pool.is_small,
                    "is_expandable": h.seg is not None,
                    "blocks": blocks,
                }
            )
        return out

    def layout(self) -> list[tuple[bool, int, bool, list[tuple[int, int, str]]]]:
        """Address-free layout ``(is_large, stream, expandable, blocks)`` for equality checks."""
        return [
            (s["is_large"], s["stream"], s["is_expandable"], s["blocks"]) for s in self.segments()
        ]

    def iter_blocks(self) -> Iterator[tuple[int, int, bool]]:
        """Yield ``(addr, size, allocated)`` for every mapped block (for overlap checks)."""
        for b in self._blocks:
            if b.mapped:
                yield b.addr, b.size, b.allocated

    def live_extents(self) -> list[tuple[int, int]]:
        """``(addr, size)`` of live (allocated or pending) blocks."""
        return [(b.addr, b.size) for b in self._blocks if b.allocated or b.pending]

    def live_handles(self) -> dict[int, Handle]:
        """Map simulated address -> handle for every live (allocated or pending) block."""
        return {b.addr: h for h, b in self._live.items()}

    def pending_handles(self) -> list[Handle]:
        """Handles whose free was requested but not yet completed."""
        return [h for h, b in self._live.items() if b.pending]

    def address_of(self, h: Handle) -> int:
        """Simulated absolute address of a live allocation."""
        return self._live[h].addr

    def segment_of(self, h: Handle) -> int:
        """Simulated base address of the segment containing ``h``."""
        b = self._live[h]
        while b.prev is not None and b.prev.mapped:
            b = b.prev
        return b.addr

    # -- invariants (used by tests and ``--check``) -----------------------------------------------
    def check_invariants(self) -> None:
        """Assert linked-list, set and statistics consistency. Raises AssertionError."""
        alloc = active = requested = inactive_split = 0
        for b in self._blocks:
            assert b.pool is not None
            if b.prev is not None:
                assert b.prev.next is b and b.prev.addr + b.prev.size == b.addr
            if b.next is not None:
                assert b.next.prev is b
            if not b.mapped:
                assert b in b.pool.unmapped and not b.allocated and not b.pending
            elif b.allocated or b.pending:
                assert b not in b.pool.blocks
                active += b.size
                requested += b.requested
                alloc += b.size if b.allocated else 0
            else:
                assert b in b.pool.blocks
                if b.is_split() and b.seg is None:
                    inactive_split += b.size
        # reserved: all mapped bytes of expandable segments + every non-expandable segment
        total = 0
        for b in self._blocks:
            if b.mapped:
                total += b.size
        assert total == self.total_allocated, (total, self.total_allocated)
        assert alloc == self.stats_cur["allocated"][0]
        assert active == self.stats_cur["active"][0], (active, self.stats_cur["active"][0])
        assert requested == self.stats_cur["requested"][0]
        assert inactive_split == self.stats_cur["inactive_split"][0]
        for pool in (self.small, self.large):
            for b in pool.blocks:
                assert b.mapped and not b.allocated and not b.pending

    # -- restoring an initial state -----------------------------------------------------------------
    def load_initial_state(self, segments: list[InitialSegment]) -> None:
        """Rebuild the allocator state captured when recording started.

        Non-expandable segments are restored one by one in address order (the registration
        counter that breaks size ties is not exposed by the snapshot API; address order is the
        best available proxy). Expandable runs of one (pool, stream) are restored into a single
        segment, with unmapped blocks filling the gaps. See ``docs/simulator.md``.
        """
        if self._blocks:
            raise RuntimeError("load_initial_state must be called on a fresh allocator")
        by_key: dict[tuple[bool, int], list[InitialSegment]] = {}
        for seg in sorted(segments, key=lambda s: s.address):
            if seg.is_expandable:
                by_key.setdefault((seg.is_large, seg.stream), []).append(seg)
            else:
                self._restore_plain(seg)
        for (is_large, stream), runs in by_key.items():
            self._restore_expandable(is_large, stream, runs)

    def _restore_block_state(self, blk: _Block, state: str, requested: int) -> None:
        pool = blk.pool
        assert pool is not None
        if state == "inactive":
            return
        blk.requested = requested
        self._bump("active", pool.is_small, blk.size)
        self._bump("requested", pool.is_small, requested)
        if state == "active_allocated":
            blk.allocated = True
            self._bump("allocated", pool.is_small, blk.size)
            self._live[self._next_handle] = blk
            self._next_handle += 1
        elif state == "active_pending_free":
            blk.pending = True
            self._live[self._next_handle] = blk
            self._next_handle += 1
        else:
            raise ValueError(f"unknown block state {state!r}")

    def _restore_plain(self, seg: InitialSegment) -> None:
        pool = self.large if seg.is_large else self.small
        counter = self._fresh_counter()
        prev: _Block | None = None
        addr = seg.address
        chain: list[tuple[_Block, str, int]] = []
        for ib in seg.blocks:
            blk = self._new_block(seg.stream, ib.size, pool, addr)
            blk.counter = counter
            blk.splice(prev, None)
            chain.append((blk, ib.state, ib.requested_size))
            prev = blk
            addr += ib.size
        total = sum(ib.size for ib in seg.blocks)
        if total != seg.total_size:
            raise ValueError("initial segment blocks do not sum to total_size")
        self.total_allocated += total
        self._bump("reserved", pool.is_small, total)
        self.num_segments += 1
        self._next_base = max(self._next_base, addr + 2 * 1024 * 1024)
        for blk, state, req in chain:
            if state == "inactive":
                pool.insert(blk)
            self._restore_block_state(blk, state, req)
        # inactive_split bytes of free blocks in multi-block segments
        if len(chain) > 1:
            for blk, state, _ in chain:
                if state == "inactive":
                    self._bump("inactive_split", pool.is_small, blk.size)

    def _restore_expandable(self, is_large: bool, stream: int, runs: list[InitialSegment]) -> None:
        pool = self.large if is_large else self.small
        page = self.conf.large_segment_size if is_large else K_SMALL_BUFFER
        base = runs[0].address
        seg = _Seg(base, page, self._va_reserve_pages(page))
        counter = self._fresh_counter()
        self._next_base = max(self._next_base, base + seg.size + 2 * 1024 * 1024)
        prev: _Block | None = None
        cursor = base
        chain: list[tuple[_Block, str, int]] = []

        def add_unmapped(upto: int) -> None:
            nonlocal prev, cursor
            if upto > cursor:
                u = self._new_block(stream, upto - cursor, pool, cursor)
                u.mapped = False
                u.seg = seg
                u.counter = counter
                u.splice(prev, None)
                pool.unmapped.add(u)
                prev = u
                cursor = upto

        for run in runs:
            add_unmapped(run.address)
            for ib in run.blocks:
                blk = self._new_block(stream, ib.size, pool, cursor)
                blk.seg = seg
                blk.counter = counter
                blk.splice(prev, None)
                chain.append((blk, ib.state, ib.requested_size))
                prev = blk
                cursor += ib.size
            seg.mapped_pages += sum(ib.size for ib in run.blocks) // page
            self.total_allocated += sum(ib.size for ib in run.blocks)
            self._bump("reserved", pool.is_small, sum(ib.size for ib in run.blocks))
        add_unmapped(base + seg.size)
        for blk, state, req in chain:
            if state == "inactive":
                pool.insert(blk)
            self._restore_block_state(blk, state, req)


register_policy("pytorch_native")(NativeAllocator)

__all__ = ["DEFAULT_LARGE_SEGMENT_SIZE", "NativeAllocator"]
