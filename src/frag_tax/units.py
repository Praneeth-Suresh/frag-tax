"""Byte-unit constants and formatting helpers shared by all packages."""

from __future__ import annotations

KiB = 1024
MiB = 1024 * KiB
GiB = 1024 * MiB

UINT64_MAX = 2**64 - 1
"""Stand-in for C++ ``std::numeric_limits<size_t>::max()`` ("unlimited")."""


def fmt_bytes(n: int | float) -> str:
    """Format a byte count with a binary unit, e.g. ``fmt_bytes(3 * MiB) == '3.00 MiB'``."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")  # pragma: no cover
