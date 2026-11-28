# ADR-0008: Where documentation and the pinned source disagree

The pinned source wins over the PyTorch devlog and any other description. Differences found while reading `refs/pytorch-v2.15.0`:

| statement (devlog or other documentation) | pinned source | what we did |
|---|---|---|
| `expandable_segments_page_size:<bytes>` configures the page size (devlog) | no such key. The large-pool page and the 1-10 MiB segment size come from `large_segment_size_mb` (`c10/core/AllocatorConfig.cpp`); small pool is fixed at 2 MiB | parser implements `large_segment_size_mb`; the other key is an error |
| `expandable_segments:true` | `toBool` accepts only the exact strings `True` / `False` | strict like PyTorch |
| `PYTORCH_CUDA_ALLOC_CONF` is the setting | `PYTORCH_ALLOC_CONF` has higher priority; the CUDA one remains for compatibility | metadata records both |
| `garbage_collection_threshold` triggers GC | only active when a memory fraction (`allowed_memory_maximum`) is set | modelled that way; `per_process_memory_fraction` is parsed |
| malformed config strings | `checkToken` returns a bool that the parser ignores, so malformed strings are silently mis-parsed | we raise `AllocConfError` instead (strict superset of correct inputs) |
| the devlog's examples use `MemPool` | `use_mem_pool` sends allocations to a private pool, but expandable segments stay active unless the pool has a custom allocator, and the numbers equal those of the default pool | examples reproduced on the default pool |
| large blocks split when remainder > 1 MiB | confirmed; the small pool splits at >= 512 B and **expandable** segments split at >= 512 B in both pools | modelled |
| free-block ties broken by address | the comparator is (stream, size, **registration counter**, address) | modelled; counter by segment creation order |
