# ADR-0007: Differential testing against the real allocator code

**Status:** accepted; differential test **not built**. Remaining risk stated below.

## What was tried (time-boxed)
Compile the pinned `c10/cuda/CUDACachingAllocator.cpp` on the CPU against a stubbed CUDA runtime
(fake `cudaMalloc`, `cuMemCreate`, events) and run the same random traces through it and the
simulator. `scripts/probe_diff_stub.sh` reproduces the probe. Findings, in the order they appeared:

1. The CPU torch wheel ships the `c10/` and `c10/cuda/` **headers** but not the `.cpp` files or
   the `c10_cuda` library; the `.cpp` is available from the pinned tag (vendored in `refs/`).
2. `c10/cuda/impl/cuda_cmake_macros.h` is generated at PyTorch build time and absent: a 2-line
   stub fixes it.
3. CUDA runtime headers can be taken from the `nvidia-cuda-runtime` / `triton` wheels, but
   `nvml.h` (included by `c10/cuda/driver_api.h`) ships in no wheel; a stub header has to
   declare the NVML types and ~7 functions (the probe's first real compile errors).
4. Beyond headers, linking needs *implementations* normally in `libc10_cuda`: `CUDAStream`,
   `CUDAGuard`, `getCurrentCUDAStream`, `DriverAPI::get()` (function pointers loaded from
   `libcuda`), `CUDAGraphMemory::CaptureTracker`, `PeerToPeerAccess`, `GetDevice/SetDevice`, plus
   the event pool and `cudaGetDeviceProperties`. A faithful fake must also hand out addresses from
   a host arena and emulate `cuMemMap` address ranges.

Estimated effort: several days, mostly stub fidelity, with the risk that the stub itself encodes the
same misunderstandings as the simulator.

## Remaining risk
The simulator's equivalence to the C++ is argued by (a) rule-by-rule citations checked against the
vendored source, (b) hand-derived known-answer traces and the devlog goldens, (c) property tests
of internal consistency, and (d) pre-registered GPU predictions that make the first cluster run a
test. What can still be wrong: interactions between rules that no hand-derived trace exercises
(for example expandable segments after several `empty_cache` calls with multiple streams), and the
registration-counter order when restoring a real initial state. Mitigation: `ftax validate` on every
real trace, and any mismatch becomes a new known-answer test.

## Revisit when
Someone has time to build the stub (the probe script is the starting point), or PyTorch exposes the
allocator as a CPU-testable library.
