#!/usr/bin/env bash
# Regenerate the four synthetic traces and the sample report (not committed; ~1 MB).
# Usage: uv run bash scripts/make_sample_report.sh [output-dir]   (needs `ftax` on PATH; default: examples/sample-report)
set -euo pipefail
out="${1:-examples/sample-report}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
for kind in training fsdp inference lora; do
  ftax synth "$kind" --out "$work/synthetic_$kind.ftrace"
done
ftax report "$work"/synthetic_*.ftrace --out "$out"
