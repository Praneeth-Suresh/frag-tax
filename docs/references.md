# References

**PyTorch.** Allocator source: `c10/cuda/CUDACachingAllocator.cpp`, `c10/core/AllocatorConfig.{h,cpp}`,
`c10/cuda/CUDAAllocatorConfig.{h,cpp}`, `torch/cuda/memory.py`, `torch/csrc/cuda/Module.cpp` at tag
v2.15.0, commit 31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457 (vendored under `refs/`).
E. Yang, "When does fragmentation occur in the CUDA caching allocator?", PyTorch DevLog, 2026-06-01,
<https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/>.
PyTorch CUDA semantics, "Memory management" (`PYTORCH_CUDA_ALLOC_CONF`),
<https://docs.pytorch.org/docs/stable/notes/cuda.html>.

**Memory estimators.**
J. Shi, Y. Elkhatib, "Accurate GPU Memory Prediction for Deep Learning Jobs through Dynamic
Analysis" (VeritasEst), arXiv:2504.03887, 2025.
J. Shi, D. Pezaros, Y. Elkhatib, "xMem: A CPU-Based Approach for Accurate Estimation of GPU Memory in
Deep Learning Training Workloads", Middleware 2025, <https://github.com/Stone-ResearchLife/xMem>.

**Schedules and certificates.**
I. Fomin, I. Koryabkin, B. Sheludko, "Peak-Memory Schedules You Can Trust: Exact Realization,
Certified Optimality, and the Limits of Recomputation for Inference", arXiv:2610.23328, 2026
(Section 5.6 and Appendix D).

**Dynamic storage allocation.**
M. R. Garey, D. S. Johnson, *Computers and Intractability*, 1979 (problem SR2, storage allocation).
J. M. Robson, "An estimate of the store size necessary for dynamic storage allocation", J. ACM 18(3),
1971; and "Bounds for some functions concerning dynamic storage allocation", J. ACM 21(3), 1974.
M. Luby, J. Naor, A. Orda, "Tight bounds for dynamic storage allocation", SODA 1994.
J. Gergov, "Algorithms for compile-time memory optimization", SODA 1999.
A. L. Buchsbaum, H. Karloff, C. Kenyon, N. Reingold, M. Thorup, "OPT versus LOAD in dynamic storage
allocation", STOC 2003 (SIAM J. Comput. 2004).
M. Maas et al., "TelaMalloc: Efficient on-chip memory allocation for production machine learning
accelerators", ASPLOS 2023.
B. Steiner et al., "MODeL: Memory optimizations for deep learning", ICML 2023.

**Allocator designs.**
J. Evans, "A scalable concurrent malloc(3) implementation for FreeBSD" (jemalloc), BSDCan 2006.
S. Ghemawat, P. Menage, "TCMalloc: Thread-caching malloc". K. C. Knowlton, "A fast storage
allocator" (buddy system), CACM 8(10), 1965.

**Solver.** Q. Huangfu, J. A. J. Hall, "Parallelizing the dual revised simplex method" (HiGHS), Math.
Prog. Comp. 2018, used through `scipy.optimize.milp`.

References outside the PyTorch source and the three papers fetched for this project were cited from
memory; verify bibliographic details before citing them in a paper.
