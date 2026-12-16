"""The benchmark's lock pairs torchaudio with the torch release it was built against."""

import re
from pathlib import Path

import pytest

LOCK = Path(__file__).resolve().parents[1] / "requirements.txt"


def _pin(name: str) -> str:
    match = re.search(rf"^{name}==([^\s;]+)", LOCK.read_text(), flags=re.MULTILINE)
    assert match, f"{name} is not pinned in {LOCK.name}"
    return match.group(1)


@pytest.mark.logic
def test_torchaudio_is_the_release_paired_with_torch() -> None:
    """The torchaudio pin is the version of the torch pin (2.11.1 shipped with torch 2.15 and needs its symbols)."""
    assert _pin("torchaudio") == _pin("torch")
