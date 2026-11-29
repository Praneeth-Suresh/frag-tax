"""Typed configs for the four workloads, and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import Field, TypeAdapter, model_validator

from frag_tax.config.common import Strict, WorkloadBase


class HFTrainConfig(WorkloadBase):
    """Hugging Face ``Trainer`` fine-tune of a small model."""

    workload: Literal["hf_train"] = "hf_train"
    model_name: str = "Qwen/Qwen2.5-0.5B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    batch_size: int = Field(4, ge=1)
    seq_len: int = Field(1024, ge=8)
    grad_accum: int = Field(1, ge=1)
    learning_rate: float = 2e-5
    gradient_checkpointing: bool = False
    dataset_size: int = Field(512, ge=1, description="number of synthetic samples")


class FSDPConfig(WorkloadBase):
    """FSDP2 (``fully_shard``) training; one trace per rank."""

    workload: Literal["fsdp"] = "fsdp"
    model_name: str = "Qwen/Qwen2.5-1.5B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    batch_size: int = Field(2, ge=1)
    seq_len: int = Field(1024, ge=8)
    reshard_after_forward: bool = True
    learning_rate: float = 1e-5


class LengthDist(Strict):
    """Distribution of prompt lengths for the inference workload."""

    kind: Literal["uniform", "longtail", "replay"] = "uniform"
    min_len: int = Field(16, ge=1)
    max_len: int = Field(512, ge=1)
    sigma: float = Field(1.0, gt=0, description="log-normal sigma for 'longtail'")
    median: int = Field(64, ge=1, description="log-normal median for 'longtail'")
    replay_lengths: list[int] | None = None
    replay_path: Path | None = Field(None, description="text file with one length per line")

    @model_validator(mode="after")
    def _check(self) -> LengthDist:
        if self.min_len > self.max_len:
            raise ValueError("min_len must be <= max_len")
        if self.kind == "replay" and not (self.replay_lengths or self.replay_path):
            raise ValueError("kind='replay' needs a non-empty replay_lengths or a replay_path")
        return self


class InferenceConfig(WorkloadBase):
    """``generate`` with variable prompt lengths."""

    workload: Literal["inference"] = "inference"
    model_name: str = "Qwen/Qwen2.5-0.5B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    batch_size: int = Field(8, ge=1)
    max_new_tokens: int = Field(64, ge=1)
    lengths: LengthDist = Field(default_factory=LengthDist)


class LoraSwapConfig(WorkloadBase):
    """PEFT adapters loaded, switched and unloaded repeatedly."""

    workload: Literal["lora_swap"] = "lora_swap"
    model_name: str = "Qwen/Qwen2.5-0.5B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    mode: Literal["serve", "train"] = "serve"
    n_adapters: int = Field(4, ge=1)
    ranks: list[int] = Field(default_factory=lambda: [8, 16, 32, 64])
    batch_size: int = Field(4, ge=1)
    seq_len: int = Field(256, ge=8)
    keep_resident: int = Field(
        2, ge=1, description="adapters kept loaded while others cycle (PEFT needs at least one)"
    )


WorkloadConfig = Annotated[
    HFTrainConfig | FSDPConfig | InferenceConfig | LoraSwapConfig, Field(discriminator="workload")
]
_ADAPTER: TypeAdapter[Any] = TypeAdapter(WorkloadConfig)
WORKLOADS = ("hf_train", "fsdp", "inference", "lora_swap")


def parse_config(
    data: dict[str, Any],
) -> HFTrainConfig | FSDPConfig | InferenceConfig | LoraSwapConfig:
    """Validate a dict into the right config class (by its ``workload`` key)."""
    return _ADAPTER.validate_python(data)  # type: ignore[no-any-return]


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings into ``{"dotted.key": value}``.

    ``VALUE`` is read as JSON when it is valid JSON (numbers, booleans, lists, and *quoted strings*,
    whose quotes are removed) and as a plain string otherwise; one pair of matching single quotes is
    removed too. ``--set run.out_dir=results/x``, ``--set 'run.out_dir="results/x"'`` and
    ``--set "run.out_dir='results/x'"`` therefore all give ``results/x``. Quote characters that remain
    in a path setting are rejected by the config schema (``check_path_text``).
    """
    import json

    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not KEY=VALUE")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            # single quotes are not JSON; unwrap one matching pair like the double-quoted form
            out[key] = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] == "'" else raw
    return out


def load_config(
    path: str | Path, overrides: dict[str, Any] | None = None, workload: str | None = None
) -> HFTrainConfig | FSDPConfig | InferenceConfig | LoraSwapConfig:
    """Load a YAML config. ``workload`` fills the key if the file omits it; ``overrides`` are
    dotted keys such as ``{"run.steps": 5}``."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if workload and "workload" not in data:
        data["workload"] = workload
    for key, val in (overrides or {}).items():
        node = data
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = val
    return parse_config(data)
