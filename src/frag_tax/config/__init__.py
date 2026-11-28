"""Typed workload configs shared by the workloads and the Slurm renderer."""

from frag_tax.config.common import SlurmSettings
from frag_tax.config.workloads import WORKLOADS, load_config, parse_config

__all__ = ["WORKLOADS", "SlurmSettings", "load_config", "parse_config"]
