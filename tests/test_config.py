"""PYTORCH_CUDA_ALLOC_CONF parser, tested on its own (grammar from c10/core/AllocatorConfig.cpp)."""

from __future__ import annotations

import pytest

from frag_tax.sim.config import (
    AllocConf,
    AllocConfError,
    DeviceModel,
    UnsupportedConfError,
    parse_alloc_conf,
    tokenize,
)
from frag_tax.units import UINT64_MAX, MiB, fmt_bytes


def test_defaults() -> None:
    c = parse_alloc_conf("")
    assert c == AllocConf()
    assert c.max_split_size == UINT64_MAX and c.large_segment_size == 20 * MiB
    assert c.max_non_split_rounding_size == 20 * MiB and not c.expandable_segments
    assert parse_alloc_conf(None) == c


def test_tokenizer_drops_whitespace_and_splits_separators() -> None:
    assert tokenize("a : [1, 2] ,b:c") == ["a", ":", "[", "1", ",", "2", "]", ",", "b", ":", "c"]


@pytest.mark.parametrize(
    ("text", "field", "value"),
    [
        ("expandable_segments:True", "expandable_segments", True),
        ("expandable_segments:False", "expandable_segments", False),
        ("max_split_size_mb:128", "max_split_size", 128 * MiB),
        ("max_non_split_rounding_mb:64", "max_non_split_rounding_size", 64 * MiB),
        ("garbage_collection_threshold:0.8", "garbage_collection_threshold", 0.8),
        ("large_segment_size_mb:32", "large_segment_size", 32 * MiB),
        ("per_process_memory_fraction:0.5", "per_process_memory_fraction", 0.5),
        ("backend:native", "expandable_segments", False),
    ],
)
def test_single_keys(text: str, field: str, value: object) -> None:
    assert getattr(parse_alloc_conf(text), field) == value


def test_large_segment_size_is_read_first_and_sets_rounding_default() -> None:
    c = parse_alloc_conf("max_split_size_mb:64,large_segment_size_mb:32")
    assert c.large_segment_size == 32 * MiB and c.max_non_split_rounding_size == 32 * MiB
    assert c.max_split_size == 64 * MiB


def test_roundup_scalar_and_list_forms() -> None:
    assert parse_alloc_conf("roundup_power2_divisions:4").roundup_power2_divisions == (4,) * 16
    c = parse_alloc_conf("roundup_power2_divisions:[64:8,256:4,1024:4,>:1]")
    d = c.roundup_power2_divisions
    # first entry fills everything below its interval; later entries set only their own slot
    assert d[:7] == (8,) * 7 and d[8] == 4 and d[10] == 4 and d[7] == 0 and d[9] == 0
    assert d[11:] == (1,) * 5
    assert parse_alloc_conf("roundup_power2_divisions:[1:2,>:8]").roundup_power2_divisions == (2,) + (8,) * 15


def test_divisions_for_uses_log2_interval_of_the_size() -> None:
    c = parse_alloc_conf("roundup_power2_divisions:[1:2,>:8]")
    assert c.divisions_for(100) == 2 and c.divisions_for(MiB) == 2  # below/at 1 MiB: slot 0
    assert c.divisions_for(2 * MiB) == 8 and c.divisions_for(10**12) == 8  # clamps to the last slot


def test_ignored_keys_are_recorded_not_dropped() -> None:
    c = parse_alloc_conf(
        "pinned_use_background_threads:True,expandable_segments_reserve_by_class:[a:1],max_split_size_mb:50"
    )
    assert set(c.ignored) == {"pinned_use_background_threads", "expandable_segments_reserve_by_class"}
    assert c.max_split_size == 50 * MiB


@pytest.mark.parametrize(
    "text",
    [
        "expandable_segments:true",  # PyTorch only accepts True/False
        "expandable_segments:1",
        "max_split_size_mb:10",  # below large_segment_size
        "max_non_split_rounding_mb:5",
        "garbage_collection_threshold:1.0",
        "garbage_collection_threshold:0",
        "large_segment_size_mb:10",
        "roundup_power2_divisions:3",
        "roundup_power2_divisions:[3:4]",
        "roundup_power2_divisions:[64:3]",
        "roundup_power2_divisions:[64:4",
        "roundup_power2_divisions:0",
        "no_such_key:1",
        "max_split_size_mb",
        "max_split_size_mb:abc",
        "max_split_size_mb=100",
        "per_process_memory_fraction:2",
        "garbage_collection_threshold:x",
        "backend:foo",
        "expandable_segments_reserve_by_class:[a:1",
        "max_split_size_mb:50 max_split_size_mb:60",
    ],
)
def test_invalid_strings_raise(text: str) -> None:
    with pytest.raises(AllocConfError):
        parse_alloc_conf(text)


def test_async_backend_is_unsupported_not_invalid() -> None:
    with pytest.raises(UnsupportedConfError):
        parse_alloc_conf("backend:cudaMallocAsync")


def test_trailing_comma_is_accepted_like_pytorch() -> None:
    assert parse_alloc_conf("expandable_segments:True,").expandable_segments


@pytest.mark.parametrize(
    "text",
    [
        "",
        "expandable_segments:True",
        "max_split_size_mb:128,roundup_power2_divisions:4",
        "roundup_power2_divisions:[1:2,>:8]",
        "garbage_collection_threshold:0.5,per_process_memory_fraction:0.9",
        "large_segment_size_mb:32,max_non_split_rounding_mb:40",
    ],
)
def test_to_string_round_trips(text: str) -> None:
    c = parse_alloc_conf(text)
    again = parse_alloc_conf(c.to_string())
    assert (
        again.max_split_size,
        again.max_non_split_rounding_size,
        again.garbage_collection_threshold,
        again.roundup_power2_divisions,
        again.expandable_segments,
        again.large_segment_size,
        again.per_process_memory_fraction,
    ) == (
        c.max_split_size,
        c.max_non_split_rounding_size,
        c.garbage_collection_threshold,
        c.roundup_power2_divisions,
        c.expandable_segments,
        c.large_segment_size,
        c.per_process_memory_fraction,
    )


def test_with_replaces_fields() -> None:
    assert AllocConf().with_(expandable_segments=True).expandable_segments


def test_device_model() -> None:
    d = DeviceModel(capacity_bytes=100, non_allocator_bytes=30)
    assert d.available == 70 and d.total == 100
    assert DeviceModel().available is None
    assert DeviceModel(capacity_bytes=10, non_allocator_bytes=50).available == 0
    assert DeviceModel(capacity_bytes=10, total_memory_bytes=99).total == 99


def test_fmt_bytes() -> None:
    assert fmt_bytes(512) == "512 B" and fmt_bytes(3 * MiB) == "3.00 MiB"
    assert fmt_bytes(2**50).endswith("TiB")


@pytest.mark.parametrize(
    ("value", "is_fraction", "number"),
    [
        ("0.5", True, 0.5),
        ("40G", False, 40.0),
        ("40g", False, 40.0),
        ("1e-1", True, 0.1),
        ("+2G", False, 2.0),
    ],
)
def test_expandable_segments_reserve_is_parsed(value: str, is_fraction: bool, number: float) -> None:
    """``parseReserveSpec`` (CUDAAllocatorConfig.cpp:229-255): a trailing G is GiB, otherwise a fraction."""
    spec = parse_alloc_conf(f"expandable_segments_reserve:{value}").expandable_segments_reserve
    assert spec is not None and spec.is_fraction is is_fraction and spec.value == number
    assert parse_alloc_conf(parse_alloc_conf(f"expandable_segments_reserve:{value}").to_string()) == (
        parse_alloc_conf(f"expandable_segments_reserve:{value}")
    )


@pytest.mark.parametrize("value", ["0", "-0.5", "abc", "inf", "nan", "G", "1_0", "0.5GG", "0x10"])
def test_invalid_expandable_segments_reserve_keeps_the_default(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed or non-positive value is a warning, not an error, and leaves the reserve unset."""
    conf = parse_alloc_conf(f"expandable_segments_reserve:{value}")
    assert conf.expandable_segments_reserve is None
    assert "expandable-segment reserve" in caplog.text


def test_reserve_by_class_is_recorded_as_not_modelled() -> None:
    conf = parse_alloc_conf("expandable_segments_reserve_by_class:[decode:0.25,prefill:40G]")
    assert conf.expandable_segments_reserve is None and "expandable_segments_reserve_by_class" in conf.ignored


def test_unclosed_list_of_an_ignored_key_is_an_error() -> None:
    """``skipKey`` asserts on a missing ``]`` (AllocatorConfig.h:98-120)."""
    with pytest.raises(AllocConfError, match="closing bracket"):
        parse_alloc_conf("expandable_segments_reserve_by_class:[a:1")
