"""Samples of a dataset's inputs, records and manifest, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.dataset import (
    FileInput,
    HeldInput,
    InputManifest,
    ManifestRow,
    Record,
    StoredInput,
    ValueInput,
)
from senselab_core.kernel.signals import PlainText

Register = Callable[..., None]


def register_dataset_samples(register: Register) -> None:
    """Register samples of a dataset's inputs, records and manifest with `register` (`values.register_samples`)."""
    identity = "content:" + "ab" * 32
    rows = (
        ManifestRow(id="a", entities={"sub": "01"}, inputs={"audio": identity}),
        ManifestRow(id="b", entities={}, inputs={"audio": "gather:" + "cd" * 32}),
    )
    register(
        FileInput,
        lambda: [FileInput(path="sub-01/audio/a.wav"), FileInput(path="b.wav")],
        invalid_updates=[{"path": ""}],
    )
    register(
        ValueInput,
        lambda: [ValueInput(value=1), ValueInput(value={"k": [1, "x"]})],
        invalid_updates=[{"value": {1, 2}}],
    )
    register(HeldInput, lambda: [HeldInput(value=(PlainText(content="a"),))], invalid_updates=[{"value": 1}])
    stored = StoredInput(
        checksum="python-" + "ab" * 32, fingerprint="78" * 32, outputs="output:" + "ef" * 32, port="audio"
    )
    register(
        StoredInput,
        lambda: [stored, stored.model_copy(update={"item": 1})],
        invalid_updates=[{"checksum": ""}, {"outputs": identity}, {"port": ""}, {"item": -1}],
    )
    register(
        Record,
        lambda: [
            Record(id="a", entities={"sub": "01"}, inputs={"audio": FileInput(path="a.wav")}, sidecar={"age": "3"}),
            Record(id="b", inputs={"n": ValueInput(value=2)}),
        ],
        invalid_updates=[{"id": ""}, {"entities": {"sub": 1}}],
    )
    register(ManifestRow, lambda: list(rows), invalid_updates=[{"id": ""}, {"inputs": {"audio": "content:zz"}}])
    register(
        InputManifest,
        lambda: [InputManifest(rows=rows), InputManifest()],
        invalid_updates=[{"format": "input-manifest@2.0"}, {"rows": tuple(reversed(rows))}],
    )
