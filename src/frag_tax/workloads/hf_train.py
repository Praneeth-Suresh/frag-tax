"""Workload 1: ``transformers.Trainer`` fine-tune of a small model on synthetic tokens."""

from __future__ import annotations

import logging
from typing import Any

from frag_tax.config.workloads import HFTrainConfig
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


def run(cfg: HFTrainConfig, recorder: Recorder | None = None) -> RunSummary:
    """Fine-tune with the HF ``Trainer`` for ``cfg.run.steps`` optimizer steps."""
    import torch
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    smoke = cfg.run.smoke
    seed_everything(cfg.run.seed, cfg.run.deterministic)
    versions = log_versions()
    model = build_model(cfg.model_name, cfg.dtype, smoke)
    vocab = SMOKE_MODEL["vocab_size"] if smoke else model.config.vocab_size
    seq = min(cfg.seq_len, 64) if smoke else cfg.seq_len
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    rec = recorder if recorder is not None else make_recorder(cfg, torch)
    gen = torch.Generator().manual_seed(cfg.run.seed)

    class Tokens(Dataset[dict[str, Any]]):  # type: ignore[misc]
        def __len__(self) -> int:
            return cfg.dataset_size

        def __getitem__(self, i: int) -> dict[str, Any]:
            ids = torch.randint(0, vocab, (seq,), generator=gen)
            return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}

    class Hook(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            rec.step(int(state.global_step))

    args = TrainingArguments(
        output_dir=str(cfg.run.out_dir / "hf"),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        max_steps=cfg.run.steps,
        learning_rate=cfg.learning_rate,
        bf16=(not smoke and cfg.dtype == "bfloat16"),
        fp16=(not smoke and cfg.dtype == "float16"),
        use_cpu=smoke,
        report_to=[],
        save_strategy="no",
        logging_steps=1,
        seed=cfg.run.seed,
        data_seed=cfg.run.seed,
        full_determinism=False,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=Tokens(), callbacks=[Hook()])
    rec.start()
    out = trainer.train()
    trace = rec.stop()
    summary = RunSummary("hf_train", cfg.run.steps, [float(out.training_loss)], versions=versions)
    summary.extra["log_history_len"] = len(trainer.state.log_history)
    if trace is not None:
        summary.trace_dir = rec.save(trace_path(cfg))
    return summary
