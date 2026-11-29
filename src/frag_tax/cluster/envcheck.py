"""Is the PyTorch on this node the one the simulator was checked against?

The simulator re-implements the allocator of one PyTorch release (``frag_tax.pin``). Numbers
from a node with another release are only as good as the allocator source is unchanged, so the first
thing a cluster session does is compare. This module has two layers:

* **Pure logic** (:func:`parse_version`, :func:`compare_torch`, :func:`check_expected`,
  :func:`render_report`): strings in, verdict out. Unit-tested with made-up version strings.
* **A thin collection layer** (:func:`collect_facts`) that asks ``torch``, ``nvidia-smi`` and the
  environment. ``torch`` is imported inside the function (never at module level) and can be replaced
  by a fake in tests.

Verdicts: ``MATCH``; ``MINOR MISMATCH`` (same major.minor but another patch release, commit or a
development build: diff the allocator source before trusting results); ``MISMATCH`` (another minor or
major version, no torch, or a version string that cannot be read: do not trust simulator results
until the simulator has been re-checked against that version, see ``docs/bumping-pytorch.md``).
"""

from __future__ import annotations

import enum
import importlib
import importlib.metadata as md
import os
import platform
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from frag_tax.cluster.profile import ExpectedVersions
from frag_tax.pin import PINNED_COMMIT, PINNED_VERSION

MIN_COMMIT_CHARS = 7
"""A commit given as a prefix must have at least this many characters to count as a match."""


class Verdict(enum.Enum):
    """Outcome of comparing the node's PyTorch with the pin."""

    MATCH = "MATCH"
    MINOR_MISMATCH = "MINOR MISMATCH"
    MISMATCH = "MISMATCH"


@dataclass(frozen=True)
class ParsedVersion:
    """A PyTorch version string split into its parts."""

    major: int
    minor: int
    patch: int
    pre: str | None  #: ``a0``, ``rc1``, ``dev20260101``... ``None`` for a release
    local: str | None  #: the part after ``+`` (``cu124``, ``git31a77fc``...)

    @property
    def release(self) -> tuple[int, int, int]:
        """``(major, minor, patch)``."""
        return self.major, self.minor, self.patch


_VERSION = re.compile(
    r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?(?:\.?((?:a|b|rc|alpha|beta|dev|post)\d*(?:\.?dev\d+)?))?(?:\+([\w.]+))?\s*$"
)


def parse_version(text: str | None) -> ParsedVersion | None:
    """Parse ``2.15.0``, ``2.15.0+cu124``, ``2.16.0.dev20260101+cu126``, ``2.15.0a0+git31a77fc``.

    Returns ``None`` for anything that is not a PyTorch-style version.
    """
    if not text:
        return None
    m = _VERSION.match(text)
    if not m:
        return None
    major, minor, patch, pre, local = m.groups()
    if pre and pre.startswith("post"):
        pre = None  # a post-release is the release itself for source purposes
    return ParsedVersion(int(major), int(minor), int(patch or 0), pre or None, local)


def commits_agree(a: str | None, b: str | None) -> bool | None:
    """Whether two commit ids name the same commit (prefixes of 7+ characters); ``None`` if unknown."""
    if not a or not b or a.lower() in ("unknown", "none") or b.lower() in ("unknown", "none"):
        return None
    x, y = a.strip().lower(), b.strip().lower()
    n = min(len(x), len(y))
    if n < MIN_COMMIT_CHARS:
        return None
    return x[:n] == y[:n]


@dataclass(frozen=True)
class PinComparison:
    """Result of :func:`compare_torch`."""

    verdict: Verdict
    torch_version: str | None
    torch_commit: str | None
    pinned_version: str
    pinned_commit: str
    reasons: tuple[str, ...]
    action: str

    @property
    def ok(self) -> bool:
        """Whether simulator results may be trusted without re-checking the allocator source."""
        return self.verdict is not Verdict.MISMATCH


ACTION = {
    Verdict.MATCH: "The allocator source is the one the simulator was checked against.",
    Verdict.MINOR_MISMATCH: (
        "Same minor version but not the pinned build: diff the allocator source "
        "(python scripts/check_pin.py PYTORCH_CHECKOUT --diff) before trusting results; "
        "see docs/bumping-pytorch.md."
    ),
    Verdict.MISMATCH: (
        "Do not trust simulator results from this node until the simulator has been re-checked "
        "against this PyTorch version: follow docs/bumping-pytorch.md."
    ),
}


def compare_torch(
    version: str | None,
    commit: str | None,
    *,
    pinned_version: str = PINNED_VERSION,
    pinned_commit: str = PINNED_COMMIT,
) -> PinComparison:
    """Compare a node's ``torch.__version__`` and ``torch.version.git_version`` with the pin.

    The commit is the strongest evidence: a build of exactly the pinned commit is a ``MATCH`` whatever
    its version string says (a source build reports ``2.15.0a0+git31a77fc``). Otherwise the version
    decides: another major or minor is ``MISMATCH``; the pinned minor with another patch, another
    commit, or a pre-release / development build is ``MINOR MISMATCH``.
    """

    def result(v: Verdict, *reasons: str) -> PinComparison:
        return PinComparison(v, version, commit, pinned_version, pinned_commit, tuple(reasons), ACTION[v])

    if version is None:
        return result(Verdict.MISMATCH, "torch is not installed or cannot be imported")
    parsed = parse_version(version)
    pinned = parse_version(pinned_version)
    assert pinned is not None, f"bad pinned version {pinned_version!r}"
    if parsed is None:
        return result(Verdict.MISMATCH, f"cannot read the torch version string {version!r}")
    commit_agrees = commits_agree(commit, pinned_commit)
    if commit_agrees is None and parsed.local:  # source builds put the commit in the local label
        label = re.search(r"git([0-9a-f]{7,40})", parsed.local)
        commit_agrees = commits_agree(label.group(1), pinned_commit) if label else None
    if commit_agrees:
        return result(Verdict.MATCH, f"commit {pinned_commit[:12]} is the pinned commit")
    if parsed.release[:2] != pinned.release[:2]:
        kind = "major" if parsed.major != pinned.major else "minor"
        return result(
            Verdict.MISMATCH, f"torch {version} has another {kind} version than the pinned {pinned_version}"
        )
    reasons: list[str] = []
    if commit_agrees is False:
        reasons.append(f"commit {commit} differs from the pinned {pinned_commit[:12]}")
    if parsed.pre:
        reasons.append(f"{version} is a pre-release / development build, not the {pinned_version} release")
    if parsed.patch != pinned.patch:
        reasons.append(f"patch release {parsed.patch} differs from the pinned {pinned.patch}")
    if reasons:
        return result(Verdict.MINOR_MISMATCH, *reasons)
    if commit_agrees is None:
        return result(
            Verdict.MATCH, f"version {pinned_version}; the commit was not reported, so it is unverified"
        )
    return result(Verdict.MATCH, f"version {pinned_version} and commit {pinned_commit[:12]}")


# -- the facts about a node ---------------------------------------------------------------------
@dataclass
class EnvFacts:
    """What was found on the node. ``None`` means "could not be determined"."""

    torch_version: str | None = None
    torch_commit: str | None = None
    cuda_runtime: str | None = None
    cuda_available: bool | None = None
    driver_version: str | None = None
    gpu_name: str | None = None
    gpu_memory_bytes: int | None = None
    gpu_count: int | None = None
    python_version: str = ""
    packages: dict[str, str | None] = field(default_factory=dict)
    alloc_conf: str | None = None
    frag_tax_version: str | None = None
    frag_tax_sha: str | None = None


@dataclass(frozen=True)
class ExpectedCheck:
    """One fact the profile states, compared with what the node reports."""

    name: str
    expected: str | None
    actual: str | None
    status: str  #: ``ok`` | ``differs`` | ``unknown`` (the profile or the node does not say)


def _prefix_equal(expected: str, actual: str) -> bool:
    """``12.4`` matches ``12.4.1``; ``550.54`` matches ``550.54.15``; ``2.15.0`` does not match ``2.15.1``."""
    e = expected.split("+")[0].split(".")
    a = actual.split("+")[0].split(".")
    return a[: len(e)] == e


def check_expected(facts: EnvFacts, expected: ExpectedVersions) -> list[ExpectedCheck]:
    """Compare the versions the cluster profile says are installed with what the node reports."""
    python = ".".join(facts.python_version.split(".")[:3]) if facts.python_version else None
    rows = [
        ("torch", expected.torch, facts.torch_version),
        ("cuda", expected.cuda, facts.cuda_runtime),
        ("driver", expected.driver, facts.driver_version),
        ("python", expected.python, python),
    ]
    out = []
    for name, want, got in rows:
        if want is None or got is None:
            out.append(ExpectedCheck(name, want, got, "unknown"))
        else:
            out.append(ExpectedCheck(name, want, got, "ok" if _prefix_equal(want, got) else "differs"))
    return out


def _gib(n: int | None) -> str:
    return "unknown" if n is None else f"{n / 2**30:.1f} GiB"


def render_report(facts: EnvFacts, cmp: PinComparison, expected: list[ExpectedCheck] | None = None) -> str:
    """The text ``frag-tax check-env`` prints."""
    cuda = "yes" if facts.cuda_available else "no" if facts.cuda_available is not None else "unknown"
    rows = [
        ("torch", facts.torch_version or "NOT INSTALLED"),
        ("torch git commit", facts.torch_commit or "unknown"),
        ("CUDA runtime (torch)", facts.cuda_runtime or "unknown"),
        ("CUDA usable", cuda),
        ("NVIDIA driver", facts.driver_version or "unknown"),
        ("GPU", f"{facts.gpu_name or 'unknown'} x{facts.gpu_count if facts.gpu_count is not None else '?'}"),
        ("GPU memory", _gib(facts.gpu_memory_bytes)),
        ("Python", facts.python_version or "unknown"),
        *[(name, ver or "not installed") for name, ver in facts.packages.items()],
        ("PYTORCH_CUDA_ALLOC_CONF", facts.alloc_conf if facts.alloc_conf else "(unset)"),
        ("frag-tax", f"{facts.frag_tax_version or 'unknown'} @ {facts.frag_tax_sha or 'no git SHA'}"),
    ]
    width = max(len(k) for k, _ in rows)
    lines = [f"{k.ljust(width)}  {v}" for k, v in rows]
    lines.append("")
    lines.append(f"pinned for the simulator: torch {cmp.pinned_version} (commit {cmp.pinned_commit})")
    for r in cmp.reasons:
        lines.append(f"  - {r}")
    for c in expected or []:
        if c.status == "differs":
            lines.append(f"  - cluster profile says {c.name} {c.expected}, the node has {c.actual}")
        elif c.status == "unknown" and c.expected is None:
            lines.append(f"  - profile does not state expected.{c.name} (unknown)")
    lines.append(f"RESULT: {cmp.verdict.value}")
    lines.append(cmp.action)
    return "\n".join(lines)


def to_dict(
    facts: EnvFacts, cmp: PinComparison, expected: list[ExpectedCheck] | None = None
) -> dict[str, Any]:
    """JSON-serialisable form written by ``check-env --json``."""
    return {
        "verdict": cmp.verdict.value,
        "ok": cmp.ok,
        "reasons": list(cmp.reasons),
        "action": cmp.action,
        "pinned": {"version": cmp.pinned_version, "commit": cmp.pinned_commit},
        "facts": asdict(facts),
        "expected_checks": [asdict(c) for c in expected or []],
    }


# -- collection (the only part that touches torch, nvidia-smi and git) ---------------------------------
TRACKED_PACKAGES = ("transformers", "peft", "accelerate")
Runner = Callable[[list[str]], str | None]


def _run(cmd: list[str]) -> str | None:
    """Run a command and return its stdout, or ``None`` when it is missing or fails."""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except Exception:  # a broken install can raise more than ImportError
        return None


def package_version(name: str) -> str | None:
    """Installed version of a distribution, or ``None``."""
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def frag_tax_sha(run: Runner | None = None, root: Path | None = None) -> str | None:
    """Git SHA of the checkout frag-tax runs from (``FTAX_GIT_SHA`` overrides), or ``None``."""
    if os.environ.get("FTAX_GIT_SHA"):
        return os.environ["FTAX_GIT_SHA"]
    here = root or Path(__file__).resolve().parents[3]
    return (run or _run)(["git", "-C", str(here), "rev-parse", "HEAD"])


def collect_facts(
    torch: Any = None,
    *,
    run: Runner | None = None,
    environ: Mapping[str, str] | None = None,
    use_torch: bool = True,
) -> EnvFacts:
    """Gather the facts about this node.

    Args:
        torch: A torch-like module (tests pass ``tests.fake_torch.FakeTorch``); ``None`` imports the real one.
        run: Runs a command and returns its stdout (``nvidia-smi``, ``git``); replaceable in tests.
        environ: The environment (default ``os.environ``).
        use_torch: ``False`` skips torch entirely (reports it as not installed).
    """
    env = os.environ if environ is None else environ
    run = run or _run
    smi = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    mod = (torch if torch is not None else _import_torch()) if use_torch else None
    facts = EnvFacts(
        python_version=platform.python_version(),
        packages={n: package_version(n) for n in TRACKED_PACKAGES},
        alloc_conf=env.get("PYTORCH_CUDA_ALLOC_CONF") or env.get("PYTORCH_ALLOC_CONF"),
        frag_tax_version=package_version("frag-tax"),
        frag_tax_sha=frag_tax_sha(run),
        driver_version=smi.splitlines()[0].strip() if smi else None,
    )
    if mod is None:
        return facts
    facts.torch_version = str(getattr(mod, "__version__", "")) or None
    ver = getattr(mod, "version", None)
    facts.torch_commit = getattr(ver, "git_version", None)
    facts.cuda_runtime = getattr(ver, "cuda", None)
    cuda: Any = getattr(mod, "cuda", None)
    if cuda is None:
        return facts
    try:
        facts.cuda_available = bool(cuda.is_available())
        if facts.cuda_available:
            props = cuda.get_device_properties(0)
            facts.gpu_name = getattr(props, "name", None)
            facts.gpu_memory_bytes = getattr(props, "total_memory", None)
            count = getattr(cuda, "device_count", None)
            facts.gpu_count = int(count()) if callable(count) else 1
    except Exception as e:  # a driver/runtime failure must be reported, not crash the check
        facts.cuda_available = False
        facts.gpu_name = f"error: {type(e).__name__}: {e}"
    return facts


def run_check(
    expected: ExpectedVersions | None = None, torch: Any = None, **kw: Any
) -> tuple[EnvFacts, PinComparison, list[ExpectedCheck]]:
    """Collect the facts, compare with the pin and with the profile's expectations."""
    facts = collect_facts(torch, **kw)
    cmp = compare_torch(facts.torch_version, facts.torch_commit)
    return facts, cmp, check_expected(facts, expected or ExpectedVersions())
