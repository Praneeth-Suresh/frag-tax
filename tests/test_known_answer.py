"""Hand-derived known-answer traces. Every expected number was worked out from the pinned source."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.helpers import run_script

DATA = Path(__file__).parent / "data" / "known_answer"
FILES = sorted(DATA.glob("*.json"))


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_known_answer(path: Path) -> None:
    from tests.helpers import parse_size

    doc = json.loads(path.read_text())
    run_script(doc["conf"], parse_size(doc["capacity"]), doc["ops"])


def test_there_are_known_answer_files() -> None:
    assert len(FILES) >= 18
