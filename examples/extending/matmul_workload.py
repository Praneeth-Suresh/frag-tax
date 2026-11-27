"""Worked example for docs/extending.md: a new workload (config + run function).

Real workloads are registered by (1) adding the config class to ``frag_tax.config.workloads`` and
the ``WORKLOADS`` tuple, (2) adding ``frag_tax/workloads/<name>.py`` with ``run(cfg, recorder)``,
(3) adding ``configs/<name>.yaml``. This file shows the shape of (1) and (2) without touching
the registry so it can be tested in isolation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from frag_tax.config.common import WorkloadBase
from frag_tax.workloads.base import NullRecorder, Recorder, RunSummary, seed_everything


class MatmulChurnConfig(WorkloadBase):
    """Allocate and drop matrices of random sizes: a deliberately fragmenting toy workload."""

    workload: Literal["matmul_churn"] = "matmul_churn"
    max_dim: int = Field(256, ge=2)
    keep: int = Field(4, ge=0, description="how many results stay alive across steps")


def run(cfg: MatmulChurnConfig, recorder: Recorder | None = None) -> RunSummary:
    """Multiply random matrices; keep every other result alive for a few steps."""
    import torch

    seed_everything(cfg.run.seed, cfg.run.deterministic)
    rec = recorder or NullRecorder()
    rec.start()
    gen = torch.Generator().manual_seed(cfg.run.seed)
    kept: list[torch.Tensor] = []
    for step in range(cfg.run.steps):
        n, k, m = (int(x) for x in torch.randint(2, cfg.max_dim, (3,), generator=gen))
        out = torch.randn(n, k, generator=gen) @ torch.randn(k, m, generator=gen)
        if step % 2 == 0:
            kept.append(out)
        if len(kept) > cfg.keep:
            kept.pop(0)
        rec.step(step)
    rec.stop()
    return RunSummary("matmul_churn", cfg.run.steps, extra={"kept": len(kept)})
