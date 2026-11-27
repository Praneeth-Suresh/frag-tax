# frag-tax

**How much GPU memory does PyTorch's CUDA caching allocator lose to fragmentation, and how much
would a better allocator save?**

This project measures it. A CPU-only, byte-exact re-implementation of the allocator replays
recorded allocation traces, a set of provable lower bounds says what *any* allocator needs for the
same allocation/free sequence, and alternative allocator policies show what is recoverable.
Everything runs on a laptop; only trace capture needs a GPU.

Start with the [README](https://github.com/Praneeth-Suresh/frag-tax#readme) quickstart, then read
[the caching allocator](background/caching-allocator.md) and the [architecture](architecture.md).
The numbers in the headline table come from GPU runs that have not happened yet; see
[validation on the cluster](validation-on-cluster.md) for the plan and the pass/fail criteria.
