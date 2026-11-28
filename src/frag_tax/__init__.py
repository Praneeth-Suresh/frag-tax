"""frag-tax: measure how much GPU memory PyTorch's CUDA caching allocator loses to fragmentation.

Packages (dependencies point down this list; nothing imports ``workloads``):

* :mod:`frag_tax.trace` - trace schema, Parquet IO, validation, safe unpickling
* :mod:`frag_tax.bounds` - lower bounds and offline packers on a trace's lifetimes
* :mod:`frag_tax.sim` - the allocator policies, the byte-exact PyTorch model, the replay engine
* :mod:`frag_tax.analysis` - result tables, plots, report
* :mod:`frag_tax.capture`, :mod:`frag_tax.config`, :mod:`frag_tax.workloads`, :mod:`frag_tax.slurm` - GPU side
"""

__version__ = "0.1.0"
