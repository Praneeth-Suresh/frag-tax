"""Models (and datasets) the workload configs need, whether they are cached, and how to fetch them.

Compute nodes often have no internet, so everything a job loads must already be in the Hugging Face
cache (``paths.cache_dir`` of the cluster profile) when it starts. ``ftax preflight`` checks that,
``ftax prefetch`` fills the cache from the login node.

Today the four workloads read ``model_name`` from their config and build their batches synthetically,
so the asset list holds models only; :class:`Asset` carries a ``kind`` so datasets fit when a workload
starts to name one. The Hub is reached through :class:`HubClient`, which tests replace; the real one
imports ``huggingface_hub`` lazily.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import yaml

AssetKind = Literal["model", "dataset"]
WEIGHT_PATTERNS = ("*.safetensors",)
FALLBACK_WEIGHT_PATTERNS = ("*.bin", "*.pt")
SMALL_FILE_PATTERNS = (
    "*.json",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.py",
    "merges.txt",
    "vocab*",
    "tokenizer*",
)
SKIP_DIRS = ("onnx/", "original/", "flax/", "tf/", "gguf/")


class AssetError(RuntimeError):
    """The Hub cannot be reached or a repository does not exist; the message says what to do."""


@dataclass(frozen=True)
class Asset:
    """One Hugging Face repository a job needs."""

    repo_id: str
    kind: AssetKind = "model"
    needed_by: tuple[str, ...] = ()

    @property
    def cache_folder(self) -> str:
        """Folder name inside ``<cache>/hub`` (``models--org--name``)."""
        return f"{self.kind}s--{self.repo_id.replace('/', '--')}"


@dataclass(frozen=True)
class RemoteFile:
    """A file of a repository and its size in bytes."""

    name: str
    size: int


class HubClient(Protocol):
    """What prefetch needs from the Hub."""

    def list_files(self, asset: Asset) -> list[RemoteFile]:
        """All files of the repository with sizes."""
        ...

    def download(self, asset: Asset, files: Sequence[str], hub_cache: Path) -> None:
        """Download ``files`` of the repository into ``hub_cache``."""
        ...


def assets_from_configs(paths: Sequence[Path]) -> list[Asset]:
    """The distinct models named by workload config files, in first-seen order.

    Raises:
        AssetError: a file is unreadable or not a YAML mapping.
    """
    seen: dict[str, list[str]] = {}
    for p in paths:
        try:
            data = yaml.safe_load(p.read_text())
        except (OSError, yaml.YAMLError) as e:
            raise AssetError(f"cannot read workload config {p}: {e}") from e
        if not isinstance(data, dict):
            raise AssetError(f"{p} is not a YAML mapping")
        name = data.get("model_name")
        if isinstance(name, str) and name:
            seen.setdefault(name, []).append(p.name)
    return [Asset(repo, "model", tuple(by)) for repo, by in seen.items()]


def hub_cache_of(cache_dir: str | Path) -> Path:
    """``$HF_HOME/hub``: where ``huggingface_hub`` keeps repositories."""
    return Path(cache_dir) / "hub"


def is_cached(asset: Asset, cache_dir: str | Path) -> bool:
    """Whether a complete-looking snapshot of the repository is in the cache.

    A model needs ``config.json`` in some snapshot (the download itself checks the weights); a
    dataset needs any file in a snapshot.
    """
    snaps = hub_cache_of(cache_dir) / asset.cache_folder / "snapshots"
    if not snaps.is_dir():
        return False
    for snap in snaps.iterdir():
        if asset.kind == "model" and (snap / "config.json").exists():
            return True
        if asset.kind == "dataset" and snap.is_dir() and any(snap.iterdir()):
            return True
    return False


def select_files(files: Sequence[RemoteFile]) -> list[RemoteFile]:
    """The files worth downloading: weights (safetensors, else ``.bin``/``.pt``) plus configs and tokenizers.

    Skips duplicates in other formats (TensorFlow, Flax, ONNX, GGUF) that a PyTorch job never reads.
    """
    has_safetensors = any(fnmatch.fnmatch(f.name, "*.safetensors") for f in files)
    weights = WEIGHT_PATTERNS if has_safetensors else FALLBACK_WEIGHT_PATTERNS
    wanted = (*weights, *SMALL_FILE_PATTERNS)
    return [
        f
        for f in files
        if not f.name.startswith(SKIP_DIRS)
        and any(fnmatch.fnmatch(f.name.rsplit("/", 1)[-1], pat) for pat in wanted)
    ]


@dataclass(frozen=True)
class FetchPlan:
    """What ``prefetch`` would do for one asset."""

    asset: Asset
    cached: bool
    files: tuple[RemoteFile, ...]

    @property
    def size(self) -> int:
        """Bytes to download (0 when already cached)."""
        return 0 if self.cached else sum(f.size for f in self.files)


def plan_fetch(assets: Sequence[Asset], cache_dir: str | Path, client: HubClient) -> list[FetchPlan]:
    """List what is missing and how large it is, without downloading anything."""
    out = []
    for a in assets:
        cached = is_cached(a, cache_dir)
        files = () if cached else tuple(select_files(client.list_files(a)))
        out.append(FetchPlan(a, cached, files))
    return out


def execute_fetch(plans: Sequence[FetchPlan], cache_dir: str | Path, client: HubClient) -> list[Asset]:
    """Download every asset that is not cached; returns the assets that were downloaded."""
    done = []
    hub = hub_cache_of(cache_dir)
    hub.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        if plan.cached:
            continue
        client.download(plan.asset, [f.name for f in plan.files], hub)
        done.append(plan.asset)
    return done


def human_size(n: int) -> str:
    """``123 B``, ``4.50 MiB``, ``1.23 GiB``."""
    if n < 1024:
        return f"{n} B"
    size = float(n)
    for unit in ("KiB", "MiB", "GiB"):
        size /= 1024
        if size < 1024 or unit == "GiB":
            return f"{size:.2f} {unit}"
    raise AssertionError("unreachable")  # pragma: no cover


class HuggingFaceHub:
    """The real :class:`HubClient`; ``huggingface_hub`` is imported on first use."""

    def __init__(self) -> None:
        try:
            import huggingface_hub
        except ImportError as e:
            raise AssetError("huggingface_hub is not installed: run 'uv sync --extra gpu' first") from e
        self._hub = huggingface_hub

    def list_files(self, asset: Asset) -> list[RemoteFile]:
        """Ask the Hub for the file list (needs network access)."""
        try:
            info = self._hub.HfApi().repo_info(asset.repo_id, repo_type=asset.kind, files_metadata=True)
        except Exception as e:
            raise AssetError(f"cannot list {asset.kind} {asset.repo_id!r} on the Hub: {e}") from e
        return [RemoteFile(s.rfilename, int(s.size or 0)) for s in (info.siblings or [])]

    def download(self, asset: Asset, files: Sequence[str], hub_cache: Path) -> None:
        """Download the given files into the hub cache."""
        try:
            self._hub.snapshot_download(
                asset.repo_id, repo_type=asset.kind, cache_dir=str(hub_cache), allow_patterns=list(files)
            )
        except Exception as e:
            raise AssetError(f"download of {asset.repo_id!r} failed: {e}") from e
