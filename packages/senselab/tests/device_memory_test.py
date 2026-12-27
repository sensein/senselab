"""`device_memory`: the GPU memory a packaged file states for a backend."""

from pathlib import Path

import pytest
from senselab.device_memory import stated_bytes


@pytest.mark.logic
def test_a_file_gives_its_bytes(tmp_path: Path) -> None:
    """The figure is read as a whole number of bytes."""
    file = tmp_path / "card.yaml"
    file.write_text("format: device-memory@1.0\ndevice_memory_bytes: 11500000000\n")
    assert stated_bytes(file) == 11_500_000_000


@pytest.mark.logic
@pytest.mark.parametrize(
    "text",
    [
        "format: other@1.0\ndevice_memory_bytes: 1\n",
        "device_memory_bytes: 1\n",
        "format: device-memory@1.0\n",
        "format: device-memory@1.0\ndevice_memory_bytes: 0\n",
        "format: device-memory@1.0\ndevice_memory_bytes: 1.5\n",
        "format: device-memory@1.0\ndevice_memory_bytes: true\n",
        "format: device-memory@1.0\ndevice_memory_bytes: many\n",
    ],
    ids=["other-format", "no-format", "no-figure", "zero", "fraction", "flag", "word"],
)
def test_a_file_that_is_no_device_memory_is_refused(tmp_path: Path, text: str) -> None:
    """The refusal names the file."""
    file = tmp_path / "bad.yaml"
    file.write_text(text)
    with pytest.raises(ValueError, match="bad.yaml"):
        stated_bytes(file)
