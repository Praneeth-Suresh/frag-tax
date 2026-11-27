"""Workload 4: PEFT LoRA adapters added, activated and deleted repeatedly (serving or training)."""

from __future__ import annotations

import logging

from frag_tax.config.workloads import LoraSwapConfig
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


def run(cfg: LoraSwapConfig, recorder: Recorder | None = None) -> RunSummary:
    """Each step cycles one adapter: add -> activate -> forward (and backward in train mode) -> delete.

    ``keep_resident`` adapters stay loaded for the whole run, so freed adapter memory interleaves
    with long-lived allocations (the pattern that fragments).
    """
    import torch
    from peft import LoraConfig, get_peft_model

    smoke = cfg.run.smoke
    seed_everything(cfg.run.seed, cfg.run.deterministic)
    versions = log_versions()
    base = build_model(cfg.model_name, cfg.dtype, smoke)
    device = "cpu" if smoke else "cuda"
    vocab = SMOKE_MODEL["vocab_size"] if smoke else base.config.vocab_size
    seq = min(cfg.seq_len, 32) if smoke else cfg.seq_len
    ranks = [cfg.ranks[i % len(cfg.ranks)] for i in range(cfg.n_adapters)]
    if smoke:
        ranks = [min(r, 4) for r in ranks]

    def lora(i: int) -> LoraConfig:
        return LoraConfig(
            r=ranks[i],
            lora_alpha=2 * ranks[i],
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
        )

    model = get_peft_model(base, lora(0), adapter_name="adapter0")
    loaded = ["adapter0"]
    for i in range(1, min(cfg.keep_resident, cfg.n_adapters)):
        model.add_adapter(f"adapter{i}", lora(i))
        loaded.append(f"adapter{i}")
    rec = recorder if recorder is not None else make_recorder(cfg, torch)
    rec.start()
    losses: list[float] = []
    swaps = 0
    for step in range(cfg.run.steps):
        i = step % cfg.n_adapters
        name = f"adapter{i}"
        transient = name not in loaded
        if transient:
            model.add_adapter(name, lora(i))
        model.set_adapter(name)
        ids = torch.randint(0, vocab, (cfg.batch_size, seq), device=device)
        if cfg.mode == "train":
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-4)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            del opt
        else:
            model.eval()
            with torch.no_grad():
                model(input_ids=ids)
        if transient:
            model.delete_adapter(name)
            swaps += 1
        rec.step(step)
    trace = rec.stop()
    summary = RunSummary("lora_swap", cfg.run.steps, losses, versions=versions)
    summary.extra.update({"adapter_swaps": swaps, "resident": loaded})
    if trace is not None:
        summary.trace_dir = rec.save(trace_path(cfg))
    return summary
