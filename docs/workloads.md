# Workloads

Four workloads, each a typed config (`config/workloads.py`, pydantic with `extra="forbid"`), each a
Slurm job, each with a CPU smoke mode. Example configs are in `configs/`.

| workload | config class | what runs | traces |
|---|---|---|---|
| `hf_train` | `HFTrainConfig` | `transformers.Trainer` fine-tune of a 0.5-1.5B model, bf16, synthetic tokens | one |
| `fsdp` | `FSDPConfig` | FSDP2 `fully_shard` on every decoder layer and the root, AdamW | one per rank |
| `inference` | `InferenceConfig` | `generate` over batches with prompt lengths from a distribution | one |
| `lora_swap` | `LoraSwapConfig` | PEFT adapters added, activated, used and deleted repeatedly (`serve` or `train`) | one |

## Common settings

```yaml
run:     {seed: 1234, deterministic: true, steps: 30, out_dir: results/hf_train, smoke: false}
capture: {max_entries: 20000000, stack_level: none, stacks: python, checkpoint_every: 10}
alloc:   {conf: "expandable_segments:True"}    # becomes PYTORCH_CUDA_ALLOC_CONF in the sbatch script
slurm:   {account: null, partition: null, time: "01:00:00", gpus_per_node: 1, gpu_type: null}
```

* **Seeds and determinism.** `seed_everything` seeds Python and torch, sets
  `CUBLAS_WORKSPACE_CONFIG` and `torch.use_deterministic_algorithms(True, warn_only=True)`.
* **Versions** of torch, transformers, peft, accelerate and this repository are logged and stored
  in the run summary; the trace metadata carries torch, CUDA, driver, GPU, allocator conf, rank
  and world size, the full workload config, repository SHA and timestamp.
* **Stack capture** is off by default (`stack_level: none`, the cheapest); raise it only for
  debugging.

## Inference length distributions

`lengths.kind` is `uniform` (integers in `[min_len, max_len]`), `longtail` (log-normal with `median`
and `sigma`, clipped), or `replay` (cycle through `replay_lengths` or the integers in `replay_path`).
Batches are left-padded to their longest prompt, which is what makes the allocation sizes vary.

## LoRA swapping

`n_adapters` adapters with ranks cycled from `ranks`; `keep_resident` of them stay loaded for the
whole run, the others are added, used and deleted each step, so freed adapter memory interleaves
with long-lived adapters (the fragmenting pattern).

## Smoke mode

`ftax capture <workload> --config configs/<workload>.yaml --smoke` (or `--smoke` on
`python -m frag_tax.workloads.run`) builds a tiny random-init Llama (2 layers, hidden size 64) on
CPU, shortens sequences and runs a few steps with a `NullRecorder` instead of CUDA tracing. FSDP uses
the `gloo` backend with world size 1, which exercises the same `fully_shard` code path. The smoke
tests (`tests/test_workloads.py`) run all four end to end in seconds. Install the extras with
`uv sync --extra gpu` (CPU-only PyTorch is enough for smoke mode: `uv pip install torch --index-url
https://download.pytorch.org/whl/cpu`).

Traces for demos and CI that look like these workloads without any torch come from
`frag_tax.trace.synthetic` (`ftax synth training|inference|lora|fsdp`).
