"""Best fit with coalescing, without the small/large pool split and without per-stream pools.

**Online.** Same segment-size rules and the same best-fit/coalescing code as ``pytorch_native``,
but one pool serves every size and every stream, and any remainder of at least 512 bytes is split
(the small-pool rule). Comparing it with ``pytorch_native`` isolates how much overhead comes from
the pool and stream split. Stream safety is ignored on purpose: this is a what-if, not a drop-in.
"""

from __future__ import annotations

from frag_tax.sim.blocks import BlockPool
from frag_tax.sim.config import AllocConf, DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import Handle, register_policy


@register_policy("bestfit_global")
class BestFitGlobal(NativeAllocator):
    """Single-pool, single-stream best fit with coalescing."""

    online = True

    def __init__(self, conf: AllocConf | str | None = None, device: DeviceModel | None = None) -> None:
        super().__init__(conf, device)
        self.large = self.small  # one pool object for every size

    def _pool_for(self, rounded_size: int) -> BlockPool:
        return self.small

    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Serve the request ignoring the stream (all blocks live on stream 0)."""
        return super().malloc(size, 0, t)
