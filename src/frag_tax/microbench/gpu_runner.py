"""Run the micro-benchmarks on a real GPU and compare with the committed predictions.

Each case needs a fresh process because ``PYTORCH_CUDA_ALLOC_CONF`` is read once at start, so the
driver re-executes this module per case with the case's conf in the environment::

    python -m frag_tax.microbench.gpu_runner --predictions predictions/ --out microbench-result.json

Exit status 0 only if every op of every case matches byte for byte.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from frag_tax.microbench.cases import by_name


def run_case_on_gpu(name: str) -> list[dict[str, int]]:
    """Execute one case in this process and return observed (reserved, allocated, active) per op."""
    import torch

    case = by_name(name)
    dev = torch.device("cuda:0")
    streams = {
        0: torch.cuda.current_stream(dev),
        1: torch.cuda.Stream(dev),
        2: torch.cuda.Stream(dev),
    }
    tensors: dict[str, Any] = {}
    rows = []
    for op in case.ops:
        kind = op["op"]
        if kind == "alloc":
            with torch.cuda.stream(streams[op.get("stream", 0)]):
                tensors[op["id"]] = torch.empty(op["size"], dtype=torch.uint8, device=dev)
        elif kind == "record_stream":
            tensors[op["id"]].record_stream(streams[op["stream"]])
        elif kind == "free":
            del tensors[op["id"]]
        elif kind == "sync":
            torch.cuda.synchronize()
        elif kind == "empty_cache":
            torch.cuda.empty_cache()
        st = torch.cuda.memory_stats(dev)
        rows.append(
            {
                "reserved": st["reserved_bytes.all.current"],
                "allocated": st["allocated_bytes.all.current"],
                "active": st["active_bytes.all.current"],
            }
        )
    return rows


def compare(pred: dict[str, Any], observed: list[dict[str, int]]) -> list[str]:
    """Return human-readable differences (empty list = PASS)."""
    diffs = []
    for i, (p, o) in enumerate(zip(pred["rows"], observed, strict=True)):
        for key in ("reserved", "allocated", "active"):
            if p[key] != o[key]:
                diffs.append(
                    f"case {pred['name']} op #{i} {p['op']}: {key} predicted {p[key]} observed {o[key]}"
                )
    return diffs


def main(argv: list[str] | None = None) -> int:
    """Driver (spawns one child per case) or child (``--child NAME``)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="predictions")
    ap.add_argument("--out", default="microbench-result.json")
    ap.add_argument("--child", default=None)
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(run_case_on_gpu(args.child)))  # noqa: T201 - child protocol
        return 0
    results: dict[str, Any] = {}
    failed = 0
    for pfile in sorted(Path(args.predictions).glob("*.json")):
        if pfile.name == "index.json":
            continue
        pred = json.loads(pfile.read_text())
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        }
        if pred["conf"]:
            env["PYTORCH_CUDA_ALLOC_CONF"] = pred["conf"]
        proc = subprocess.run(
            [sys.executable, "-m", "frag_tax.microbench.gpu_runner", "--child", pred["name"]],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            results[pred["name"]] = {"status": "ERROR", "stderr": proc.stderr[-2000:]}
            failed += 1
            continue
        diffs = compare(pred, json.loads(proc.stdout.strip().splitlines()[-1]))
        results[pred["name"]] = {"status": "PASS" if not diffs else "FAIL", "diffs": diffs[:20]}
        failed += bool(diffs)
        print(f"{'PASS' if not diffs else 'FAIL'}  {pred['name']}")  # noqa: T201
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"{len(results) - failed}/{len(results)} cases pass")  # noqa: T201
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
