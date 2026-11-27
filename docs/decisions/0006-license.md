# ADR-0006: License

**Status:** accepted.

The simulator re-implements logic from PyTorch (BSD-3-Clause, copyright Facebook/Meta and
contributors) and vendors parts of its source for reference. To avoid a license mismatch the whole
repository is **BSD-3-Clause**. `LICENSE` carries our copyright; `NOTICE` and
`refs/pytorch-v2.15.0/LICENSE-PYTORCH` keep the required PyTorch copyright and conditions. Other
projects are cited, not copied (xMem is MIT, VeritasEst is described only). Revisit if a dependency
with an incompatible license is ever vendored.
