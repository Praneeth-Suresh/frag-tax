"""Pieces shared by the workloads: seeding, model construction, the tracing hook, results."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frag_tax.capture.recorder import CaptureConfig, TraceRecorder
from frag_tax.config.common import WorkloadBase
from frag_tax.trace.schema import Trace

log = logging.getLogger(__name__)

SMOKE_MODEL = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "max_position_embeddings": 512,
}


class NullRecorder:
    """Stands in for :class:`TraceRecorder` when tracing is mocked out (CPU smoke runs)."""

    def __init__(self) -> None:
        self.steps_seen: list[int] = []
        self.trace: Trace | None = None

    def start(self) -> None:
        """No-op."""

    def step(self, step: int) -> None:
        """Remember that a step happened (so tests can check the hook is called)."""
        self.steps_seen.append(step)

    def stop(self) -> Trace:
        """Return an empty trace flagged as mocked."""
        self.trace = Trace(meta={"mock": True, "steps_seen": len(self.steps_seen)})
        return self.trace

    def save(self, path: str | Path) -> Path:
        """Write the empty mocked trace."""
        from frag_tax.trace.io import write_trace

        assert self.trace is not None
        return write_trace(self.trace, path)


Recorder = TraceRecorder | NullRecorder


@dataclass
class RunSummary:
    """What a workload run returns."""

    workload: str
    steps: int
    losses: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    trace_dir: Path | None = None
    versions: dict[str, str] = field(default_factory=dict)


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed Python, NumPy-free torch RNGs and set determinism flags where possible."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def log_versions() -> dict[str, str]:
    """Log and return the versions that matter for reproducing a trace."""
    import importlib.metadata as md

    out = {}
    for pkg in ("torch", "transformers", "peft", "accelerate", "frag-tax"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "missing"
    log.info("versions: %s", out)
    return out


def torch_dtype(name: str, smoke: bool) -> Any:
    """Map a dtype name to ``torch.dtype`` (float32 on CPU smoke runs)."""
    import torch

    return torch.float32 if smoke else getattr(torch, name)


def build_model(model_name: str, dtype_name: str, smoke: bool) -> Any:
    """Load the real model, or a tiny random-init Llama for smoke runs (no download)."""
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if smoke:
        return LlamaForCausalLM(LlamaConfig(**SMOKE_MODEL)).to(torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype(dtype_name, smoke))
    return model.to("cuda")


def make_recorder(cfg: WorkloadBase, torch_module: Any, rank: int = 0) -> Recorder:
    """A real :class:`TraceRecorder` on GPU runs, a :class:`NullRecorder` for smoke runs."""
    if cfg.run.smoke or not cfg.capture.enabled:
        return NullRecorder()
    cap: CaptureConfig = cfg.capture.model_copy(update={"device": torch_module.cuda.current_device()})
    return TraceRecorder(cap, torch_module, cfg.model_dump(mode="json"))


def trace_path(cfg: WorkloadBase, rank: int = 0) -> Path:
    """Where this rank's trace goes."""
    return Path(cfg.run.out_dir) / f"trace_rank{rank}.ftrace"


def synthetic_batch(batch: int, seq: int, vocab: int, device: str) -> dict[str, Any]:
    """Random token batch (labels = inputs) used by the training-style workloads."""
    import torch

    ids = torch.randint(0, vocab, (batch, seq), device=device)
    return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}
