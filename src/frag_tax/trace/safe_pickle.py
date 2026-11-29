"""Restricted unpickling for PyTorch memory snapshots.

``torch.cuda.memory._dump_snapshot`` writes a pickle. A pickle can execute arbitrary code when
loaded, so ``pickle.load`` on a file that came from anywhere else is a remote-code-execution
hole. A snapshot only contains plain containers, strings and numbers, which pickle encodes with
dedicated opcodes and *no* global lookups. We therefore refuse every ``GLOBAL``/``STACK_GLOBAL``
lookup except a short allowlist of harmless container types.

``bytearray`` needs care: protocols 3 and 4 pickle a bytearray as ``bytearray(b"...")``, but the
same global called with an integer, ``bytearray(10**12)``, allocates that many bytes from a
34-byte file. The unpickler hands out a wrapper that accepts only the bytes form.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any

ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "bytearray"),
        ("collections", "OrderedDict"),
    }
)


class UnsafePickleError(pickle.UnpicklingError):
    """The pickle tried to import something outside :data:`ALLOWED_GLOBALS`."""


def _bytearray_from_bytes(*args: object) -> bytearray:
    """``bytearray`` restricted to the forms pickle itself writes: no argument, or a bytes value."""
    if not args:
        return bytearray()
    if len(args) == 1 and isinstance(args[0], bytes | bytearray):
        return bytearray(args[0])
    raise UnsafePickleError("refusing bytearray() with a non-bytes argument (memory amplification)")


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("builtins", "bytearray"):
            return _bytearray_from_bytes
        if (module, name) in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise UnsafePickleError(f"refusing to load global {module}.{name} from a snapshot")


def safe_loads(data: bytes) -> Any:
    """Unpickle ``data`` allowing only plain data. Raises :class:`UnsafePickleError` otherwise."""
    return _RestrictedUnpickler(io.BytesIO(data)).load()


def load_snapshot_pickle(path: str | Path) -> Any:
    """Load a ``_dump_snapshot`` file with the restricted unpickler."""
    return safe_loads(Path(path).read_bytes())
