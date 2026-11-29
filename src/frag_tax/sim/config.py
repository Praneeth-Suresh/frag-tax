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

from frag_tax.sim.constants import (
    DEFAULT_LARGE_SEGMENT_SIZE,
    LARGE_SEGMENT_THRESHOLD,
    ROUNDUP_INTERVALS,
    ROUNDUP_START,
)
from frag_tax.units import UINT64_MAX, MiB

log = logging.getLogger(__name__)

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
        # per-class reserves apply only to streams tagged at runtime through an API the trace does
        # not record, so untagged streams (all of them, as far as a trace can tell) are unaffected
        "expandable_segments_reserve_by_class",
    }
)


_RESERVE_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class ReserveSpec:
    """``expandable_segments_reserve``: per-segment address-space reserve.

    Attributes:
        is_fraction: ``True`` for a fraction of ``totalGlobalMem`` (``0.5``), ``False`` for GiB (``40G``).
        value: The number as written.
    """

    is_fraction: bool
    value: float

    def resolve_bytes(self, total_memory: int) -> int:
        """Bytes this spec stands for on a device of ``total_memory`` bytes (saturating, truncated)."""
        # src: c10/cuda/CUDAAllocatorConfig.h:29-46 ExpandableSegmentReserveSpec resolveBytes
        nbytes = self.value * float(total_memory) if self.is_fraction else self.value * float(1 << 30)
        if nbytes >= float(UINT64_MAX):
            return UINT64_MAX
        return int(nbytes)

    def to_token(self) -> str:
        """The value as it appears in ``PYTORCH_CUDA_ALLOC_CONF``."""
        return repr(self.value) if self.is_fraction else f"{self.value!r}G"


def parse_reserve_spec(token: str) -> ReserveSpec | None:
    """Parse ``<fraction>`` or ``<n>G``; ``None`` (with a warning) for malformed or non-positive values.

    PyTorch also only warns and keeps its default in that case.
    """
    # src: c10/cuda/CUDAAllocatorConfig.cpp:229-255 parseReserveSpec
    is_gib = token[-1:] in ("G", "g")
    num = token[:-1] if is_gib else token
    value = float(num) if _RESERVE_NUMBER.fullmatch(num) else float("nan")
    if not (value > 0.0 and value != float("inf")):
        log.warning(
            "Ignoring invalid expandable-segment reserve value %r in PYTORCH_CUDA_ALLOC_CONF "
            "(expected a positive, finite fraction like 0.5 or an absolute size like 40G); using default.",
            token,
        )
        return None
    return ReserveSpec(is_fraction=not is_gib, value=value)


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
        expandable_segments_reserve: Address-space reserve of each expandable segment, or ``None``
            for the default of 9/8 of device memory.
        ignored: Parsed keys that were accepted but are not modelled.
        raw: The original string.
    """

    max_split_size: int = UINT64_MAX
    max_non_split_rounding_size: int = DEFAULT_LARGE_SEGMENT_SIZE
    garbage_collection_threshold: float = 0.0
    roundup_power2_divisions: tuple[int, ...] = (0,) * ROUNDUP_INTERVALS
    expandable_segments: bool = False
    large_segment_size: int = DEFAULT_LARGE_SEGMENT_SIZE
    per_process_memory_fraction: float | None = None
    expandable_segments_reserve: ReserveSpec | None = None
    ignored: tuple[str, ...] = field(default=(), compare=False)
    raw: str = field(default="", compare=False)

    def with_(self, **kw: object) -> AllocConf:
        """Return a copy with some fields replaced."""
        return replace(self, **kw)  # type: ignore[arg-type]

    def divisions_for(self, size: int) -> int:
        """Number of power-of-two divisions that apply to a request of ``size`` bytes."""
        # src: c10/core/AllocatorConfig.cpp:72-87 roundup_power2_divisions
        log_size = size.bit_length() - 1
        interval_start = ROUNDUP_START.bit_length() - 1
        index = log_size - interval_start if log_size > interval_start else 0
        index = min(index, ROUNDUP_INTERVALS - 1)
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
        if self.expandable_segments_reserve is not None:
            parts.append(f"expandable_segments_reserve:{self.expandable_segments_reserve.to_token()}")
        return ",".join(parts)


def tokenize(env: str) -> list[str]:
    """Split a config string into keys, values and the separators ``: , [ ]``.

    Whitespace is dropped. Mirrors ``ConfigTokenizer``.
    """
    # src: c10/core/AllocatorConfig.h:33-51 ConfigTokenizer (constructor)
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
        # src: c10/core/AllocatorConfig.h:63-66 checkToken (returns bool; C++ ignores it)
        got = self.at(i)
        if self.strict and got != token:
            raise AllocConfError(f"expected {token!r} at token {i}, got {got!r}")

    def size_t(self, i: int) -> int:
        # src: c10/core/AllocatorConfig.h:68-71 toSizeT (std::stoull)
        m = re.match(r"\s*\+?(\d+)", self.at(i))
        if not m:
            raise AllocConfError(f"expected an integer at token {i}, got {self.at(i)!r}")
        return int(m.group(1))

    def double(self, i: int) -> float:
        # src: c10/core/AllocatorConfig.h:73-76 toDouble (std::stod)
        try:
            return float(self.at(i))
        except ValueError as e:
            raise AllocConfError(f"expected a number at token {i}, got {self.at(i)!r}") from e

    def boolean(self, i: int) -> bool:
        # src: c10/core/AllocatorConfig.h:78-91 toBool (only the exact strings True / False)
        tok = self.at(i)
        if tok == "True":
            return True
        if tok == "False":
            return False
        raise AllocConfError(f"Expected 'True' or 'False' at index {i} but got '{tok}'")

    def skip_key(self, i: int) -> int:
        # src: c10/core/AllocatorConfig.h:98-119 skipKey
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
    # src: c10/core/AllocatorConfig.cpp:161-227 parseRoundUpPower2Divisions
    vals = [0] * ROUNDUP_INTERVALS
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
                for j in range(last_index + 1, ROUNDUP_INTERVALS):
                    vals[j] = value
            else:
                boundary = cur.size_t(value_index)
                if boundary & (boundary - 1) or boundary == 0:
                    raise AllocConfError("For roundups, the intervals have to be power of 2")
                index = min(max(boundary.bit_length() - 1, 0), ROUNDUP_INTERVALS - 1)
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
        vals = [value] * ROUNDUP_INTERVALS
    return i, vals


@dataclass
class _ParseState:
    """Values collected while walking the tokens; becomes an :class:`AllocConf`."""

    large_seg: int = DEFAULT_LARGE_SEGMENT_SIZE
    max_split: int = UINT64_MAX
    non_split: int = DEFAULT_LARGE_SEGMENT_SIZE
    gc: float = 0.0
    roundup: list[int] = field(default_factory=lambda: [0] * ROUNDUP_INTERVALS)
    expandable: bool = False
    fraction: float | None = None
    reserve: ReserveSpec | None = None
    ignored: list[str] = field(default_factory=list)


def _value_index(cur: _Cursor, i: int) -> int:
    """Check the ``:`` after the key at ``i`` and return the index of the value token."""
    cur.expect(i + 1, ":")
    return i + 2


def _megabytes_at_least(cur: _Cursor, i: int, minimum_mb: int, name: str) -> int:
    mb = cur.size_t(i)
    if mb < minimum_mb:
        raise AllocConfError(f"{name} too small, must be >= {minimum_mb}")
    return mb * MiB


def _key_max_split_size(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/core/AllocatorConfig.cpp:110-127 parseMaxSplitSize
    i = _value_index(cur, i)
    st.max_split = min(_megabytes_at_least(cur, i, st.large_seg // MiB, "max_split_size_mb"), UINT64_MAX)
    return i


def _key_max_non_split_rounding(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/core/AllocatorConfig.cpp:129-146 parseMaxNonSplitRoundingSize
    i = _value_index(cur, i)
    st.non_split = _megabytes_at_least(cur, i, st.large_seg // MiB, "max_non_split_rounding_mb")
    return i


def _key_garbage_collection(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/core/AllocatorConfig.cpp:148-159 parseGarbageCollectionThreshold
    i = _value_index(cur, i)
    st.gc = cur.double(i)
    if not 0 < st.gc < 1.0:
        raise AllocConfError("garbage_collect_threshold is invalid, set it in (0.0, 1.0)")
    return i


def _key_roundup(cur: _Cursor, i: int, st: _ParseState) -> int:
    i, st.roundup = _parse_roundup(cur, i)
    return i


def _key_expandable(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/core/AllocatorConfig.cpp:229-236 parseExpandableSegments
    i = _value_index(cur, i)
    st.expandable = cur.boolean(i)
    return i


def _key_memory_fraction(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/cuda/CUDAAllocatorConfig.cpp:166-176 parsePerProcessMemoryFraction
    i = _value_index(cur, i)
    st.fraction = cur.double(i)
    if not 0.0 <= st.fraction <= 1.0:
        raise AllocConfError("per_process_memory_fraction is invalid, set it in [0.0, 1.0]")
    return i


def _key_expandable_reserve(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/cuda/CUDAAllocatorConfig.cpp:257-270 parseExpandableSegmentsReserve
    i = _value_index(cur, i)
    spec = parse_reserve_spec(cur.at(i))
    if spec is not None:  # a bad value keeps whatever was set before (the default)
        st.reserve = spec
    return i


def _key_backend(cur: _Cursor, i: int, st: _ParseState) -> int:
    # src: c10/cuda/CUDAAllocatorConfig.cpp:30-73 parseAllocatorConfig
    i = _value_index(cur, i)
    if cur.at(i) in ("cudaMallocAsync", "hipMallocAsync"):
        raise UnsupportedConfError("backend:cudaMallocAsync is a different allocator")
    if cur.at(i) != "native":
        raise AllocConfError("Unknown allocator backend, options are native and cudaMallocAsync")
    return i


_KEY_PARSERS = {
    "max_split_size_mb": _key_max_split_size,
    "max_non_split_rounding_mb": _key_max_non_split_rounding,
    "garbage_collection_threshold": _key_garbage_collection,
    "roundup_power2_divisions": _key_roundup,
    "expandable_segments": _key_expandable,
    "per_process_memory_fraction": _key_memory_fraction,
    "expandable_segments_reserve": _key_expandable_reserve,
    "backend": _key_backend,
}


def _read_large_segment_size(cur: _Cursor) -> int:
    """``large_segment_size_mb`` must be read before every other key (they validate against it)."""
    # src: c10/core/AllocatorConfig.cpp:267-296 parseArgs (large_segment_size_mb first)
    size = DEFAULT_LARGE_SEGMENT_SIZE
    for i, tok in enumerate(cur.t):
        if tok == "large_segment_size_mb":
            mb = cur.size_t(_value_index(cur, i))
            if not mb > LARGE_SEGMENT_THRESHOLD // MiB:
                raise AllocConfError("large_segment_size_mb must be > 10 MB")
            size = mb * MiB
    return size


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
    # src: c10/core/AllocatorConfig.cpp:267-341 parseArgs
    raw = env or ""
    toks = tokenize(raw)
    cur = _Cursor(toks, strict)
    large_seg = _read_large_segment_size(cur)
    st = _ParseState(large_seg=large_seg, non_split=large_seg)
    i = 0
    while i < len(toks):
        key = toks[i]
        if key == "large_segment_size_mb":
            i = cur.skip_key(i)  # already read above
        elif key in _KEY_PARSERS:
            i = _KEY_PARSERS[key](cur, i, st)
        elif key in _IGNORED_KEYS:
            st.ignored.append(key)
            i = cur.skip_key(i)
        else:
            raise AllocConfError(f"Unrecognized key '{key}' in CUDA allocator config.")
        if i + 1 < len(toks):
            i += 1
            cur.expect(i, ",")
        i += 1
    ignored = tuple(sorted(set(st.ignored)))
    if ignored:
        log.info("allocator config keys parsed but not modelled: %s", list(ignored))
    return AllocConf(
        max_split_size=st.max_split,
        max_non_split_rounding_size=st.non_split,
        garbage_collection_threshold=st.gc,
        roundup_power2_divisions=tuple(st.roundup),
        expandable_segments=st.expandable,
        large_segment_size=large_seg,
        per_process_memory_fraction=st.fraction,
        expandable_segments_reserve=st.reserve,
        ignored=ignored,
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
