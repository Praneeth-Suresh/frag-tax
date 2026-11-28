"""Allocator policies, the byte-exact PyTorch model and the replay engine.

Importing this package does not register the alternative policies; import
:mod:`frag_tax.sim.policies` for that (``analysis`` and the CLI do).
"""

from frag_tax.sim.config import AllocConf, DeviceModel, parse_alloc_conf
from frag_tax.sim.engine import ReplayOptions, ReplayResult, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import (
    AllocatorPolicy,
    OutOfMemory,
    available_policies,
    create_policy,
    register_policy,
)

__all__ = [
    "AllocConf",
    "AllocatorPolicy",
    "DeviceModel",
    "NativeAllocator",
    "OutOfMemory",
    "ReplayOptions",
    "ReplayResult",
    "available_policies",
    "create_policy",
    "parse_alloc_conf",
    "register_policy",
    "replay",
]
