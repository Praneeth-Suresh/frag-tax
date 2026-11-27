# Changelog

All notable changes are listed here. The format follows Keep a Changelog; versions follow SemVer.
Trace schema changes also bump `SCHEMA_VERSION` and are noted here.

## [Unreleased]

### Added
- Byte-exact simulator of PyTorch v2.15.0's native CUDA caching allocator (`frag_tax.sim`), with a
  citation to the source for every rule, devlog golden tests and 20 hand-derived known-answer traces.
- Versioned trace format (schema 1), PyTorch snapshot converter with a restricted unpickler, ring
  buffer overflow detection, `TraceRecorder`.
- Lower bounds (LB0, granule, MIP window), offline packers, exact OPT for tests.
- Policies: size classes, buddy, best fit without pool/stream split, learned plan, offline packer.
- Workloads (HF Trainer, FSDP2, variable-length inference, LoRA swapping) with CPU smoke modes.
- Slurm sbatch rendering, sweeps with manifests, `ftax` CLI.
- Pre-registered GPU micro-benchmark predictions and the cluster validation plan.
- Documentation site (MkDocs Material) and ADRs.
