"""All four workloads end to end in CPU smoke mode (tiny random-init Llama, tracing mocked)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from frag_tax.config.workloads import (
    FSDPConfig,
    HFTrainConfig,
    InferenceConfig,
    LengthDist,
    LoraSwapConfig,
    parse_config,
)
from frag_tax.trace.io import read_trace
from frag_tax.workloads.base import NullRecorder, make_recorder
from frag_tax.workloads.inference import sample_lengths

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_example_configs_validate_and_use_no_extra_keys() -> None:
    kinds = {
        "hf_train": HFTrainConfig,
        "fsdp": FSDPConfig,
        "inference": InferenceConfig,
        "lora_swap": LoraSwapConfig,
    }
    for name, cls in kinds.items():
        cfg = parse_config(yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()))
        assert isinstance(cfg, cls)


def test_length_distributions() -> None:
    uni = sample_lengths(LengthDist(kind="uniform", min_len=10, max_len=20), 500, 1)
    assert min(uni) >= 10 and max(uni) <= 20 and len(set(uni)) > 5
    tail = sample_lengths(LengthDist(kind="longtail", min_len=4, max_len=4096, median=64, sigma=1.2), 2000, 1)
    s = sorted(tail)
    assert 40 <= s[len(s) // 2] <= 100 and s[-20] > 4 * s[len(s) // 2]  # long tail
    rep = sample_lengths(LengthDist(kind="replay", min_len=1, max_len=100, replay_lengths=[5, 500, 7]), 6, 0)
    assert rep == [5, 100, 7, 5, 100, 7]
    assert sample_lengths(LengthDist(kind="uniform"), 10, 3) == sample_lengths(
        LengthDist(kind="uniform"), 10, 3
    )


def test_replay_from_file(tmp_path: Path) -> None:
    f = tmp_path / "lens.txt"
    f.write_text("10\n20\n30\n")
    d = LengthDist(kind="replay", min_len=1, max_len=100, replay_path=f)
    assert sample_lengths(d, 4, 0) == [10, 20, 30, 10]


def test_length_dist_validation() -> None:
    with pytest.raises(ValidationError):
        LengthDist(kind="replay")
    with pytest.raises(ValidationError):
        LengthDist(min_len=10, max_len=5)


def test_recorder_selection() -> None:
    cfg = parse_config({"workload": "inference", "run": {"smoke": True}})
    assert isinstance(make_recorder(cfg, None), NullRecorder)
    off = parse_config({"workload": "inference", "capture": {"enabled": False}})
    assert isinstance(make_recorder(off, None), NullRecorder)


def test_null_recorder_roundtrip(tmp_path: Path) -> None:
    r = NullRecorder()
    r.start()
    r.step(3)
    tr = r.stop()
    assert tr.meta["mock"] and r.steps_seen == [3]
    assert read_trace(r.save(tmp_path / "t.ftrace")).meta["mock"] is True


torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from frag_tax.workloads import fsdp, hf_train, inference, lora_swap  # noqa: E402
from frag_tax.workloads.run import main, run_workload  # noqa: E402


def smoke_cfg(workload: str, tmp_path: Path, **over: Any) -> Any:
    data = yaml.safe_load((CONFIGS / f"{workload}.yaml").read_text())
    data["run"] = {"smoke": True, "steps": 3, "out_dir": str(tmp_path / workload), "seed": 7}
    data["capture"] = {"checkpoint_every": 1}
    data.update(over)
    return parse_config(data)


def test_hf_train_smoke(tmp_path: Path) -> None:
    rec = NullRecorder()
    summary = hf_train.run(smoke_cfg("hf_train", tmp_path, batch_size=2, dataset_size=16), rec)
    assert summary.workload == "hf_train" and len(summary.losses) == 1 and summary.losses[0] > 0
    assert rec.steps_seen == [1, 2, 3] and summary.versions["torch"].startswith("2.")


def test_hf_train_is_deterministic(tmp_path: Path) -> None:
    a = hf_train.run(smoke_cfg("hf_train", tmp_path / "a", batch_size=2, dataset_size=16), NullRecorder())
    b = hf_train.run(smoke_cfg("hf_train", tmp_path / "b", batch_size=2, dataset_size=16), NullRecorder())
    assert a.losses == b.losses


def test_hf_train_gradient_checkpointing_option(tmp_path: Path) -> None:
    cfg = smoke_cfg("hf_train", tmp_path, batch_size=2, dataset_size=8, gradient_checkpointing=True)
    assert hf_train.run(cfg, NullRecorder()).steps == 3


def test_inference_smoke_all_distributions(tmp_path: Path) -> None:
    for kind in ("uniform", "longtail"):
        cfg = smoke_cfg(
            "inference",
            tmp_path / kind,
            lengths={"kind": kind, "min_len": 8, "max_len": 48},
            batch_size=2,
        )
        rec = NullRecorder()
        s = inference.run(cfg, rec)
        assert s.extra["generated_tokens"] > 0 and rec.steps_seen == [0, 1, 2]
    cfg = smoke_cfg(
        "inference",
        tmp_path / "rep",
        lengths={"kind": "replay", "replay_lengths": [9, 30, 11], "min_len": 8, "max_len": 48},
        batch_size=2,
    )
    assert inference.run(cfg, NullRecorder()).extra["min_len"] >= 8


@pytest.mark.parametrize("mode", ["serve", "train"])
def test_lora_swap_smoke(tmp_path: Path, mode: str) -> None:
    cfg = smoke_cfg("lora_swap", tmp_path / mode, mode=mode, n_adapters=3, keep_resident=1, batch_size=2)
    s = lora_swap.run(cfg, NullRecorder())
    assert s.extra["adapter_swaps"] >= 1 and (len(s.losses) == 3 if mode == "train" else not s.losses)


def test_fsdp_smoke_world_size_one(tmp_path: Path) -> None:
    s = fsdp.run(smoke_cfg("fsdp", tmp_path, batch_size=2), NullRecorder())
    assert s.extra["world_size"] == 1 and len(s.losses) == 3 and all(x > 0 for x in s.losses)
    assert s.trace_dir is not None and s.trace_dir.name == "trace_rank0.ftrace"


def test_entry_point_and_dispatch(tmp_path: Path) -> None:
    out = tmp_path / "ep"
    rc = main(
        [
            "--config",
            str(CONFIGS / "inference.yaml"),
            "--smoke",
            "--set",
            "run.steps=2",
            "--set",
            f"run.out_dir={out}",
            "--set",
            "batch_size=2",
            "--set",
            "lengths.max_len=40",
        ]
    )
    assert rc == 0 and (out / "trace_rank0.ftrace" / "events.parquet").exists()
    cfg = smoke_cfg("lora_swap", tmp_path, n_adapters=2)
    assert run_workload(cfg).workload == "lora_swap"


def test_keep_resident_zero_is_rejected_and_empty_replay_is_an_error(tmp_path: Path) -> None:
    """Regression: keep_resident=0 was accepted but one adapter always stayed; empty replay divided by 0."""
    with pytest.raises(ValidationError):
        parse_config({"workload": "lora_swap", "keep_resident": 0})
    with pytest.raises(ValidationError):
        LengthDist(kind="replay", replay_lengths=[])
    f = tmp_path / "empty.txt"
    f.write_text("\n")
    with pytest.raises(ValueError, match="no lengths"):
        sample_lengths(LengthDist(kind="replay", replay_path=f), 3, 0)
