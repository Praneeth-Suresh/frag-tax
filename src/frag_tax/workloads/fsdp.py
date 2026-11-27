"""Workload 2: FSDP2 (``fully_shard``) training, one trace per rank.

Launch with ``torchrun`` (see the Slurm templates). In smoke mode a single CPU process with the
``gloo`` backend is used, which exercises the same sharding code path with world size 1.
"""

from __future__ import annotations

import logging
import os

from frag_tax.config.workloads import FSDPConfig
from frag_tax.workloads.base import (
    SMOKE_MODEL,
    Recorder,
    RunSummary,
    build_model,
    log_versions,
    make_recorder,
    seed_everything,
    trace_path,
)

log = logging.getLogger(__name__)


def _fully_shard() -> object:
    """Import ``fully_shard`` from wherever the installed torch exposes it."""
    try:
        from torch.distributed.fsdp import fully_shard
    except ImportError:  # pragma: no cover - older torch
        from torch.distributed._composable.fsdp import fully_shard
    return fully_shard


def run(cfg: FSDPConfig, recorder: Recorder | None = None) -> RunSummary:
    """Shard every decoder layer and the root with ``fully_shard`` and train for ``run.steps``."""
    import torch
    import torch.distributed as dist

    smoke = cfg.run.smoke
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if smoke:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29511")
        backend = "gloo"
    else:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        backend = "nccl"
    if not dist.is_initialized():
        dist.init_process_group(backend, rank=rank, world_size=world)
    seed_everything(cfg.run.seed + rank, cfg.run.deterministic)
    versions = log_versions()
    model = build_model(cfg.model_name, cfg.dtype, smoke)
    device = "cpu" if smoke else "cuda"
    fully_shard = _fully_shard()
    for layer in model.model.layers:
        fully_shard(layer, reshard_after_forward=cfg.reshard_after_forward)  # type: ignore[operator]
    fully_shard(model, reshard_after_forward=cfg.reshard_after_forward)  # type: ignore[operator]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    vocab = SMOKE_MODEL["vocab_size"] if smoke else model.config.vocab_size
    seq = min(cfg.seq_len, 32) if smoke else cfg.seq_len
    rec = recorder if recorder is not None else make_recorder(cfg, torch, rank)
    rec.start()
    losses: list[float] = []
    for step in range(cfg.run.steps):
        ids = torch.randint(0, vocab, (cfg.batch_size, seq), device=device)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        rec.step(step)
    trace = rec.stop()
    summary = RunSummary("fsdp", cfg.run.steps, losses, versions=versions)
    summary.extra.update({"rank": rank, "world_size": world})
    if trace is not None:
        summary.trace_dir = rec.save(trace_path(cfg, rank))
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return summary
