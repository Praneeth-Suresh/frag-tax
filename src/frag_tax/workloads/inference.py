"""Workload 3: ``generate`` with prompt lengths drawn from a configurable distribution."""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path

from frag_tax.config.workloads import InferenceConfig, LengthDist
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


def sample_lengths(dist: LengthDist, n: int, seed: int) -> list[int]:
    """Draw ``n`` prompt lengths, clipped to ``[min_len, max_len]``.

    ``uniform``: uniform integers. ``longtail``: log-normal with the given median and sigma (many
    short prompts, a few very long ones). ``replay``: cycle through the recorded lengths.
    """
    rng = random.Random(seed)
    lo, hi = dist.min_len, dist.max_len
    if dist.kind == "uniform":
        return [rng.randint(lo, hi) for _ in range(n)]
    if dist.kind == "longtail":
        mu = math.log(dist.median)
        return [min(hi, max(lo, int(rng.lognormvariate(mu, dist.sigma)))) for _ in range(n)]
    lengths = dist.replay_lengths
    if lengths is None:
        assert dist.replay_path is not None
        lengths = [int(x) for x in Path(dist.replay_path).read_text().split()]
        if not lengths:
            raise ValueError(f"{dist.replay_path} contains no lengths")
    return [min(hi, max(lo, lengths[i % len(lengths)])) for i in range(n)]


def run(cfg: InferenceConfig, recorder: Recorder | None = None) -> RunSummary:
    """Run ``cfg.run.steps`` batches; each batch is padded to its longest prompt."""
    import torch

    smoke = cfg.run.smoke
    seed_everything(cfg.run.seed, cfg.run.deterministic)
    versions = log_versions()
    model = build_model(cfg.model_name, cfg.dtype, smoke).eval()
    device = "cpu" if smoke else "cuda"
    vocab = SMOKE_MODEL["vocab_size"] if smoke else model.config.vocab_size
    dist = cfg.lengths
    if smoke:
        dist = dist.model_copy(update={"max_len": min(dist.max_len, 48), "min_len": min(dist.min_len, 8)})
    new_tokens = min(cfg.max_new_tokens, 4) if smoke else cfg.max_new_tokens
    lens = sample_lengths(dist, cfg.run.steps * cfg.batch_size, cfg.run.seed)
    rec = recorder if recorder is not None else make_recorder(cfg, torch)
    rec.start()
    produced = 0
    with torch.no_grad():
        for step in range(cfg.run.steps):
            batch = lens[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            width = max(batch)
            ids = torch.randint(1, vocab, (len(batch), width), device=device)
            mask = torch.zeros_like(ids)
            for i, n in enumerate(batch):  # left padding
                mask[i, width - n :] = 1
            out = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=0,
            )
            produced += int(out.shape[1] - width) * len(batch)
            rec.step(step)
    trace = rec.stop()
    summary = RunSummary("inference", cfg.run.steps, versions=versions)
    summary.extra.update({"generated_tokens": produced, "min_len": min(lens), "max_len": max(lens)})
    if trace is not None:
        summary.trace_dir = rec.save(trace_path(cfg))
    return summary
