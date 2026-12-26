"""Reading the packaged device memory of a backend."""

from importlib import resources

import pytest
from senselab.device_memory import device_memory_bytes


@pytest.mark.logic
def test_a_file_of_another_format_is_refused() -> None:
    """The message names the file, its tag and the one read."""
    with pytest.raises(ValueError, match=r"catalogue.yaml is tagged 'catalogue@.*device-memory@1.0"):
        device_memory_bytes(resources.files("senselab").joinpath("data/catalogue.yaml"))
