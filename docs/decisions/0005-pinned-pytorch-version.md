# ADR-0005: Pinned PyTorch version

**Status:** accepted.

## Choice
PyTorch **v2.15.0**, commit **`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`** (`git ls-remote --tags`;
the tag is lightweight so the tag SHA is the commit SHA). It was the newest release tag when this repository was set up, and its allocator code contains the
features the June 2026 devlog describes (expandable segments, 2 MiB and 20 MiB pages via
`large_segment_size_mb`). The files used are vendored verbatim under `refs/pytorch-v2.15.0/` with a copy of
the BSD-3 license, so citations are verifiable offline.

## How to move to a new version
Follow the checklist in [bumping the pinned PyTorch version](../bumping-pytorch.md):
`scripts/check_pin.py --diff` reports which cited rules moved or changed; changed functions are
re-read; the pin in `src/frag_tax/pin.py` moves; the rule table and predictions are regenerated; the
cluster micro-benchmarks are re-run. `ftax check-env` tells a cluster node's PyTorch from the pin.

## Consequences
Traces recorded with another version are replayed with this version's rules; the metadata stores
the recording version and `ftax validate` is the check.
