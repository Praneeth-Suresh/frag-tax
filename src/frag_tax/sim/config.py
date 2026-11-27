"""Allocator configuration: a typed object parsed from ``PYTORCH_CUDA_ALLOC_CONF``.

The grammar and defaults follow the pinned PyTorch commit (see ``refs/pytorch-v2.15.0/PIN.md``).
One deliberate difference: PyTorch's ``ConfigTokenizer::checkToken`` returns a bool that the
parser ignores, so malformed strings are silently mis-parsed. We raise :class:`AllocConfError`
instead (``strict=True``). Every string PyTorch accepts *and parses as intended* is accepted here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace

from frag_tax.units import MiB, UINT64_MAX

log = logging.getLogger(__name__)

# src: c10/core/AllocatorConfig.h:15-23 kSmallBuffer
K_SMALL_BUFFER = 2097152  # "small" allocations are packed in 2 MiB blocks
K_MIN_BLOCK_SIZE = 512  # all sizes are rounded to at least 512 bytes
K_SMALL_SIZE = 1048576  # largest "small" allocation is 1 MiB
K_MIN_LARGE_ALLOC = 10485760  # allocations between 1 and 10 MiB may use the large segment size
K_ROUND_LARGE = 2097152  # round up large allocations to 2 MiB
# src: c10/core/AllocatorConfig.cpp:12-17 kRoundUpPowerOfTwoIntervals
K_ROUNDUP_INTERVALS = 16
K_ROUNDUP_START = 1 * MiB
DEFAULT_LARGE_SEGMENT_SIZE = 20 * MiB  # src: c10/core/AllocatorConfig.h:338 large_segment_size_{20971520}

#: Keys that PyTorch's CUDA parser accepts but that do not change the simulated byte counts.
#: They are parsed and recorded in :attr:`AllocConf.ignored` so nothing is silently dropped.
_IGNORED_KEYS = frozenset(
    {
        "pinned_use_background_threads",
        "pinned_max_round_threshold_mb",
        "pinned_max_cached_size_mb",
        "release_lock_on_cudamalloc",
        "release_lock_on_hipmalloc",
        "pinned_use_cuda_host_register",
        "pinned_use_hip_host_register",
        "pinned_num_register_threads",
        "pinned_reserve_segment_size_mb",
        "graph_capture_record_stream_reuse",
        "pinned_free_catch_all",
        "throw_on_cudamalloc_oom",
        "expandable_segments_reserve",
        "expandable_segments_reserve_by_class",
    }
)


class AllocConfError(ValueError):
    """Raised for a malformed or unsupported allocator configuration string."""


class UnsupportedConfError(AllocConfError):
    """Raised for valid PyTorch settings that this simulator deliberately does not model."""


@dataclass(frozen=True)
class AllocConf:
    """Parsed allocator settings that influence block placement and reserved bytes.

    Attributes:
        max_split_size: Blocks of at least this size are never split (``max_split_size_mb``).
            ``UINT64_MAX`` means unlimited, the PyTorch default.
        max_non_split_rounding_size: An oversize block may serve a request that is at most this
            much smaller than the block (``max_non_split_rounding_mb``).
        garbage_collection_threshold: Fraction of the allowed memory above which cached blocks are
            garbage collected. 0 disables it. Only active when a memory fraction is set.
        roundup_power2_divisions: 16 per-interval division counts; entry ``i`` covers requests whose
            ``floor(log2(size))`` is ``20 + i`` (clamped), i.e. ``[2**i MiB, 2**(i+1) MiB)``.
        expandable_segments: Use one growing virtual segment per (pool, stream).
        large_segment_size: Segment size for 1-10 MiB requests and the page size of large-pool
            expandable segments (``large_segment_size_mb``).
        per_process_memory_fraction: Fraction of device memory the allocator may use, or ``None``.
        ignored: Parsed keys that were accepted but are not modelled.
        raw: The original string.
    """

    max_split_size: int = UINT64_MAX
    max_non_split_rounding_size: int = DEFAULT_LARGE_SEGMENT_SIZE
    garbage_collection_threshold: float = 0.0
    roundup_power2_divisions: tuple[int, ...] = (0,) * K_ROUNDUP_INTERVALS
    expandable_segments: bool = False
    large_segment_size: int = DEFAULT_LARGE_SEGMENT_SIZE
    per_process_memory_fraction: float | None = None
    ignored: tuple[str, ...] = field(default=(), compare=False)
    raw: str = field(default="", compare=False)

    def with_(self, **kw: object) -> AllocConf:
        """Return a copy with some fields replaced."""
        return replace(self, **kw)  # type: ignore[arg-type]

    def divisions_for(self, size: int) -> int:
        """Number of power-of-two divisions that apply to a request of ``size`` bytes."""
        # src: c10/core/AllocatorConfig.cpp:72-87 roundup_power2_divisions
        log_size = size.bit_length() - 1
        interval_start = K_ROUNDUP_START.bit_length() - 1
        index = log_size - interval_start if log_size > interval_start else 0
        index = min(index, K_ROUNDUP_INTERVALS - 1)
        return self.roundup_power2_divisions[index]

    def to_string(self) -> str:
        """Render a canonical ``PYTORCH_CUDA_ALLOC_CONF`` string for non-default settings."""
        parts: list[str] = []
        if self.large_segment_size != DEFAULT_LARGE_SEGMENT_SIZE:
            parts.append(f"large_segment_size_mb:{self.large_segment_size // MiB}")
        if self.max_split_size != UINT64_MAX:
            parts.append(f"max_split_size_mb:{self.max_split_size // MiB}")
        if self.max_non_split_rounding_size != self.large_segment_size:
            parts.append(f"max_non_split_rounding_mb:{self.max_non_split_rounding_size // MiB}")
        if self.garbage_collection_threshold:
            parts.append(f"garbage_collection_threshold:{self.garbage_collection_threshold}")
        if any(self.roundup_power2_divisions):
            vals = self.roundup_power2_divisions
            if len(set(vals)) == 1:
                parts.append(f"roundup_power2_divisions:{vals[0]}")
            else:
                items = ",".join(f"{2**i}:{v}" for i, v in enumerate(vals))
                parts.append(f"roundup_power2_divisions:[{items}]")
        if self.expandable_segments:
            parts.append("expandable_segments:True")
        if self.per_process_memory_fraction is not None:
            parts.append(f"per_process_memory_fraction:{self.per_process_memory_fraction}")
        return ",".join(parts)


def tokenize(env: str) -> list[str]:
    """Split a config string into keys, values and the separators ``: , [ ]``.

    Whitespace is dropped. Mirrors ``ConfigTokenizer``.
    """
    # src: c10/core/AllocatorConfig.h:36-52 ConfigTokenizer
    tokens: list[str] = []
    buf = ""
    for ch in env:
        if ch in ",:[]":
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        elif not ch.isspace():
            buf += ch
    if buf:
        tokens.append(buf)
    return tokens


class _Cursor:
    """Index-tracking reader over the token list, shaped like the C++ parser's usage."""

    def __init__(self, tokens: list[str], strict: bool) -> None:
        self.t = tokens
        self.strict = strict

    def at(self, i: int) -> str:
        if i >= len(self.t):
            raise AllocConfError("Index out of bounds in ConfigTokenizer (truncated config)")
        return self.t[i]

    def expect(self, i: int, token: str) -> None:
        # src: c10/core/AllocatorConfig.h:70-73 checkToken (returns bool; C++ ignores it)
        got = self.at(i)
        if self.strict and got != token:
            raise AllocConfError(f"expected {token!r} at token {i}, got {got!r}")

    def size_t(self, i: int) -> int:
        # src: c10/core/AllocatorConfig.h:75-78 toSizeT (std::stoull)
        m = re.match(r"\s*\+?(\d+)", self.at(i))
        if not m:
            raise AllocConfError(f"expected an integer at token {i}, got {self.at(i)!r}")
        return int(m.group(1))

    def double(self, i: int) -> float:
        # src: c10/core/AllocatorConfig.h:80-83 toDouble (std::stod)
        try:
            return float(self.at(i))
        except ValueError as e:
            raise AllocConfError(f"expected a number at token {i}, got {self.at(i)!r}") from e

    def boolean(self, i: int) -> bool:
        # src: c10/core/AllocatorConfig.h:85-98 toBool (only the exact strings True / False)
        tok = self.at(i)
        if tok == "True":
            return True
        if tok == "False":
            return False
        raise AllocConfError(f"Expected 'True' or 'False' at index {i} but got '{tok}'")

    def skip_key(self, i: int) -> int:
        # src: c10/core/AllocatorConfig.h:100-122 skipKey
        self.expect(i + 1, ":")
        i += 2
        self.at(i)
        if self.t[i] != "[":
            return i
        i += 1
        while i < len(self.t) and self.t[i] != "]":
            i += 1
        if i >= len(self.t):
            raise AllocConfError("Expected closing bracket ']' but reached end of config")
        return i


def _parse_roundup(cur: _Cursor, i: int) -> tuple[int, list[int]]:
    """Parse ``roundup_power2_divisions`` (list or legacy scalar form). Returns (index, values)."""
    # src: c10/core/AllocatorConfig.cpp:136-203 parseRoundUpPower2Divisions
    vals = [0] * K_ROUNDUP_INTERVALS
    cur.expect(i + 1, ":")
    i += 2
    if cur.at(i) == "[":
        first_value = True
        last_index = 0
        i += 1
        while i < len(cur.t) and cur.t[i] != "]":
            value_index = i
            cur.expect(i + 1, ":")
            i += 2
            value = cur.size_t(i)
            if value != 0 and value & (value - 1):
                raise AllocConfError(
                    "For roundups, the divisions has to be power of 2 or 0 to disable roundup"
                )
            if cur.t[value_index] == ">":
                for j in range(last_index + 1, K_ROUNDUP_INTERVALS):
                    vals[j] = value
            else:
                boundary = cur.size_t(value_index)
                if boundary & (boundary - 1) or boundary == 0:
                    raise AllocConfError("For roundups, the intervals have to be power of 2")
                index = min(max(boundary.bit_length() - 1, 0), K_ROUNDUP_INTERVALS - 1)
                if first_value:
                    for j in range(index):
                        vals[j] = value
                    first_value = False
                vals[index] = value
                last_index = index
            if i + 1 < len(cur.t) and cur.t[i + 1] != "]":
                i += 1
                cur.expect(i, ",")
            i += 1
        if i >= len(cur.t):
            raise AllocConfError("Expected closing bracket ']' but reached end of config")
    else:  # legacy scalar form
        value = cur.size_t(i)
        if value == 0 or value & (value - 1):
            raise AllocConfError("For roundups, the divisions has to be power of 2")
        vals = [value] * K_ROUNDUP_INTERVALS
    return i, vals


def parse_alloc_conf(env: str | None, *, strict: bool = True) -> AllocConf:
    """Parse a ``PYTORCH_CUDA_ALLOC_CONF`` string.

    Args:
        env: The string, e.g. ``"expandable_segments:True,max_split_size_mb:128"``. ``None`` or
            ``""`` give the defaults.
        strict: Raise on malformed separators instead of silently accepting them like PyTorch.

    Raises:
        AllocConfError: invalid value, unknown key, or malformed syntax.
        UnsupportedConfError: ``backend:cudaMallocAsync`` (a different allocator).
    """
    # src: c10/core/AllocatorConfig.cpp:253-326 parseArgs; c10/cuda/CUDAAllocatorConfig.cpp:88-157
    raw = env or ""
    toks = tokenize(raw)
    cur = _Cursor(toks, strict)
    large_seg = DEFAULT_LARGE_SEGMENT_SIZE
    # large_segment_size_mb must be read first (c10/core/AllocatorConfig.cpp:281-289)
    for i in range(len(toks)):
        if toks[i] == "large_segment_size_mb":
            cur.expect(i + 1, ":")
            mb = cur.size_t(i + 2)
            if not mb > K_MIN_LARGE_ALLOC // MiB:
                raise AllocConfError("large_segment_size_mb must be > 10 MB")
            large_seg = mb * MiB
    max_split = UINT64_MAX
    non_split = large_seg
    gc = 0.0
    vals: list[int] = [0] * K_ROUNDUP_INTERVALS
    expandable = False
    fraction: float | None = None
    ignored: list[str] = []
    i = 0
    while i < len(toks):
        key = toks[i]
        if key == "large_segment_size_mb":
            i = cur.skip_key(i)
        elif key == "max_split_size_mb":
            cur.expect(i + 1, ":")
            i += 2
            mb = cur.size_t(i)
            if mb < large_seg // MiB:
                raise AllocConfError(
                    f"max_split_size_mb too small, must be >= {large_seg // MiB}"
                )
            max_split = min(mb * MiB, UINT64_MAX)
        elif key == "max_non_split_rounding_mb":
            cur.expect(i + 1, ":")
            i += 2
            mb = cur.size_t(i)
            if mb < large_seg // MiB:
                raise AllocConfError(
                    f"max_non_split_rounding_mb too small, must be >= {large_seg // MiB}"
                )
            non_split = mb * MiB
        elif key == "garbage_collection_threshold":
            cur.expect(i + 1, ":")
            i += 2
            gc = cur.double(i)
            if not 0 < gc < 1.0:
                raise AllocConfError("garbage_collect_threshold is invalid, set it in (0.0, 1.0)")
        elif key == "roundup_power2_divisions":
            i, vals = _parse_roundup(cur, i)
        elif key == "expandable_segments":
            cur.expect(i + 1, ":")
            i += 2
            expandable = cur.boolean(i)
        elif key == "per_process_memory_fraction":
            cur.expect(i + 1, ":")
            i += 2
            fraction = cur.double(i)
            if not 0.0 <= fraction <= 1.0:
                raise AllocConfError("per_process_memory_fraction is invalid, set it in [0.0, 1.0]")
        elif key == "backend":
            cur.expect(i + 1, ":")
            i += 2
            if cur.at(i) == "native":
                pass
            elif cur.at(i) in ("cudaMallocAsync", "hipMallocAsync"):
                raise UnsupportedConfError("backend:cudaMallocAsync is a different allocator")
            else:
                raise AllocConfError("Unknown allocator backend, options are native and cudaMallocAsync")
        elif key in _IGNORED_KEYS:
            ignored.append(key)
            i = cur.skip_key(i)
        else:
            raise AllocConfError(f"Unrecognized key '{key}' in CUDA allocator config.")
        if i + 1 < len(toks):
            i += 1
            cur.expect(i, ",")
        i += 1
    if ignored:
        log.info("allocator config keys parsed but not modelled: %s", sorted(set(ignored)))
    return AllocConf(
        max_split_size=max_split,
        max_non_split_rounding_size=non_split,
        garbage_collection_threshold=gc,
        roundup_power2_divisions=tuple(vals),
        expandable_segments=expandable,
        large_segment_size=large_seg,
        per_process_memory_fraction=fraction,
        ignored=tuple(sorted(set(ignored))),
        raw=raw,
    )


@dataclass(frozen=True)
class DeviceModel:
    """The device the allocator runs on.

    Attributes:
        capacity_bytes: Physical memory available to ``cudaMalloc``/``cuMemCreate`` for this
            process, i.e. total device memory minus memory held outside the allocator. ``None``
            means unlimited (the simulator then never OOMs).
        non_allocator_bytes: Memory used outside the allocator (CUDA context, cuBLAS workspaces,
            NCCL buffers). Reported separately; never counted as fragmentation.
        total_memory_bytes: ``totalGlobalMem``; sets the expandable-segment address-space reserve
            and the base of ``per_process_memory_fraction``. Defaults to ``capacity_bytes``.
    """

    capacity_bytes: int | None = None
    non_allocator_bytes: int = 0
    total_memory_bytes: int | None = None

    @property
    def total(self) -> int | None:
        """``totalGlobalMem`` as the allocator sees it."""
        return self.total_memory_bytes if self.total_memory_bytes is not None else self.capacity_bytes

    @property
    def available(self) -> int | None:
        """Bytes the allocator can actually obtain from the driver."""
        if self.capacity_bytes is None:
            return None
        return max(self.capacity_bytes - self.non_allocator_bytes, 0)
