"""Samples of the parts of the catalogue, its evidence, input limits and input targets, for the value contracts."""

from collections.abc import Callable

from senselab_core.runtime.catalogue import (
    BatchEvidence,
    ConfigSource,
    InputTarget,
    MaxInput,
    ModelInput,
    ModelPrecision,
    MoreAccurate,
    WhyDefault,
)
from senselab_core.runtime.training_data import Reading, RestrictedData, TrainingData

Register = Callable[..., None]
"""`values.register_samples`."""


def batch_evidence(**changed: object) -> BatchEvidence:
    """Return a passing run of backend `b` on `cuda`, with `changed` fields replaced."""
    fields: dict[str, object] = {
        "backend": "b",
        "backend_version": "1",
        "model": "0" * 40,
        "env_lock": "a" * 64,
        "device": "cuda",
        "backend_params": "b" * 64,
        "sha": "0" * 40,
        "job": "1",
        "verdict": "pass",
    }
    return BatchEvidence.model_validate(fields | changed)


def input_target(value: int | float | tuple[int, int] | str, key: str = "k") -> InputTarget:
    """Return a target of `value` read from `key` of a processor config."""
    return InputTarget(value=value, source=ConfigSource(file="preprocessor_config.json", key=key))


def register_catalogue_part_samples(register: Register) -> None:
    """Register the samples of the parts of the catalogue through `register`."""
    better = MoreAccurate(model="org/better", measured="0.9 against 0.8", source="https://example.org/table")
    register(
        MoreAccurate,
        lambda: [better, MoreAccurate(model="org/n", measured="3 of 4", source="https://example.org/other")],
        invalid_updates=[{"model": ""}, {"measured": ""}, {"source": "a table"}],
    )
    read = Reading(date="2027-01-02", how="read")
    register(
        Reading,
        lambda: [read, Reading(date="2026-12-31", how="read")],
        invalid_updates=[{"date": "today"}, {"how": "from-memory"}],
    )
    limited = RestrictedData(name="Faces", terms="non-commercial research only", link="https://example.org/faces")
    register(
        RestrictedData,
        lambda: [limited, RestrictedData(name="Voices", terms="CC BY-NC 4.0", link="http://example.org/voices")],
        invalid_updates=[{"name": ""}, {"terms": ""}, {"link": "a page"}],
    )
    register(
        TrainingData,
        lambda: [
            TrainingData(known="unknown", source="https://example.org/card", verified=read),
            TrainingData(
                known="restricted",
                datasets=("Faces",),
                restricted=(limited,),
                source="https://example.org",
                verified=read,
            ),
        ],
        invalid_updates=[{"known": "open"}, {"known": "partly"}, {"source": "the card"}, {"restricted": ("x",)}],
    )
    register(
        WhyDefault,
        lambda: [WhyDefault(why="It runs on a CPU."), WhyDefault(why="It needs no sign-up.", more_accurate=better)],
        invalid_updates=[{"why": ""}],
    )
    register(
        MaxInput,
        lambda: [MaxInput(samples=164080, sampling_rate=16000), MaxInput(samples=1, sampling_rate=8000)],
        invalid_updates=[{"samples": 0}, {"sampling_rate": 0}],
    )
    register(
        BatchEvidence,
        lambda: [batch_evidence(), batch_evidence(model=None, device="cpu")],
        invalid_updates=[{"sha": "main"}, {"job": ""}, {"verdict": "fail"}, {"env_lock": ""}],
    )
    register(
        ConfigSource,
        lambda: [
            ConfigSource(file="preprocessor_config.json", key="sampling_rate"),
            ConfigSource(file="a.json", key="b"),
        ],
        invalid_updates=[{"file": ""}, {"key": ""}],
    )
    register(
        ModelPrecision,
        lambda: [
            ModelPrecision(value="w4a16", source=(ConfigSource(file="config.json", key="quantization_config"),)),
            ModelPrecision(value="w8a8", source=(ConfigSource(file="config.json", key="dtype"),)),
        ],
        invalid_updates=[{"value": "auto"}, {"source": ()}],
    )
    register(
        InputTarget,
        lambda: [input_target(16000), input_target((224, 224)), input_target("crop")],
        invalid_updates=[{"source": {"file": "", "key": "k"}}],
    )
    register(
        ModelInput,
        lambda: [
            ModelInput(audio_rate=input_target(16000)),
            ModelInput(fps=input_target(4.0), resolution=input_target(448)),
        ],
        invalid_updates=[{"audio_rate": input_target(1.5)}, {"fps": input_target("fast")}],
    )
