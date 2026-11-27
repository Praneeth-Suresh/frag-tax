"""Alternative allocator policies. Importing this package registers all of them."""

from frag_tax.sim.policies import (  # noqa: F401
    bestfit_global,
    buddy,
    learned,
    offline_packer,
    size_classes,
)
