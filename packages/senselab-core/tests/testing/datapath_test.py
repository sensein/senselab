"""`testing.datapath`: the bytes a store's reads open and the bytes a pool's codec encodes."""

from typing import Any

import pytest
from senselab_core.testing.datapath import PayloadMeter, opened_bytes

pytestmark = pytest.mark.logic

DOC = {
    "outputs": {
        "port_a": {"$npy": "a.npy", "shape": [3]},
        "scalar_b": True,
        "port_c": [{"$npy": "c0.npy"}, {"$npy": "c1.npy"}],
    },
    "members": {
        "context.json": {"size": 100, "sha256": "0" * 64},
        "a.npy": {"size": 1000, "sha256": "1" * 64},
        "c0.npy": {"size": 20, "sha256": "2" * 64},
        "c1.npy": {"size": 30, "sha256": "3" * 64},
    },
}
ENTRY_JSON = 500


def test_a_whole_read_opens_every_member() -> None:
    """With no outputs named, entry.json and every member are opened."""
    assert opened_bytes(DOC, None, ENTRY_JSON) == ENTRY_JSON + 100 + 1000 + 20 + 30


def test_a_context_read_opens_entry_and_context_alone() -> None:
    """`outputs=()` opens entry.json and context.json alone."""
    assert opened_bytes(DOC, (), ENTRY_JSON) == ENTRY_JSON + 100


def test_a_partial_read_opens_the_members_its_outputs_name() -> None:
    """A scalar names no member; a port names the members its encoding refers to."""
    assert opened_bytes(DOC, ("scalar_b",), ENTRY_JSON) == ENTRY_JSON + 100
    assert opened_bytes(DOC, ("port_c",), ENTRY_JSON) == ENTRY_JSON + 100 + 20 + 30


class _Codec:
    name = "inner@1"

    def encode(self, job: Any) -> tuple[bytes, str]:  # noqa: ANN401 - any job
        return bytes(job), "application/octet-stream"

    def decode(self, data: bytes, store: Any) -> Any:  # noqa: ANN401 - any store
        return (data, store)


def test_the_payload_meter_counts_what_it_encodes_and_decodes_as_its_codec() -> None:
    """Each encode adds its bytes and one job; decode is the wrapped codec's, under its name."""
    meter = PayloadMeter(_Codec())
    meter.encode(7)
    meter.encode(3)
    assert (meter.name, meter.bytes, meter.jobs) == ("inner@1", 10, 2)
    assert meter.decode(b"x", "s") == (b"x", "s")
