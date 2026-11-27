"""Entry point used by Slurm jobs: ``python -m frag_tax.workloads.run --config cfg.yaml``."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
from typing import Any

from frag_tax.config.workloads import load_config, parse_config

log = logging.getLogger(__name__)


def run_workload(cfg: Any) -> Any:
    """Dispatch to the module named by ``cfg.workload``."""
    mod = importlib.import_module(f"frag_tax.workloads.{cfg.workload}")
    return mod.run(cfg)


def main(argv: list[str] | None = None) -> int:
    """CLI: load a config, optionally force smoke mode, run, print a JSON summary."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--workload", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU model, tracing mocked")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    overrides: dict[str, Any] = {}
    for item in args.set:
        k, _, v = item.partition("=")
        try:
            overrides[k] = json.loads(v)
        except json.JSONDecodeError:
            overrides[k] = v
    if args.smoke:
        overrides["run.smoke"] = True
    cfg = load_config(args.config, overrides, args.workload)
    summary = run_workload(cfg)
    log.info("summary: %s", json.dumps(summary.__dict__, default=str))
    return 0


_ = parse_config

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
