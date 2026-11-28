"""Golden-results guard: simulator, policy, bound and analysis outputs must not change in a refactor.

If you changed behaviour on purpose (a bug fix), regenerate with ``FTAX_UPDATE_GOLDEN=1`` and explain
every changed value in the commit message with a source citation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tests.golden import compute

GOLDEN = Path(__file__).parent / "data" / "golden_results.json"


def test_outputs_are_unchanged() -> None:
    got = compute()
    if os.environ.get("FTAX_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(GOLDEN.read_text())
    assert got.keys() == want.keys()
    for section in want:
        bad = sorted(k for k in want[section] if got[section].get(k) != want[section][k])
        assert not bad and got[section].keys() == want[section].keys(), f"{section} changed: {bad[:5]}"
