"""Pytest configuration: Hypothesis profiles and automatic GPU skipping."""

from __future__ import annotations

import os

import pytest
from hypothesis import HealthCheck, settings

# every NativeAllocator created by a test re-checks its invariants after each operation
os.environ.setdefault("FTAX_SIM_DEBUG", "1")

settings.register_profile(
    "default", max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "slow", max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


@pytest.fixture(autouse=True, scope="session")
def _isolated_cluster_profile(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Tests must not pick up a developer's ``cluster/profile.local.yaml``: use an empty profile."""
    path = tmp_path_factory.mktemp("profile") / "generic.yaml"
    path.write_text("profile_version: 1\n")
    os.environ["FTAX_CLUSTER_PROFILE"] = str(path)


def _has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _has_gpu():
        return
    skip = pytest.mark.skip(reason="no CUDA GPU present")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
