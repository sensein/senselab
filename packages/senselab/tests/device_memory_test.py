"""`device_memory`: the GPU memory a packaged file states for a backend."""

from pathlib import Path

import pytest
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.device_memory import stated_bytes
from senselab.video.tasks.describe_scene.transformers_backend import TransformersParams
from senselab_core.kernel.declare import BackendParams, BackendSpec
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution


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


def _device(task: str, card_bytes: int, *, deterministic: bool) -> str:
    """Return where `task` runs on a host with one card of `card_bytes`, `deterministic` given to `describe_scene`."""
    registry = PACKAGED.registry
    profile = ExecutionProfile.load("laptop", {"stack_preferences": {"video.describe_scene": ["transformers"]}})
    card = GpuInfo(name="GPU", memory_bytes=card_bytes, driver="1")
    host = HardwareInfo(cpu_count=1, memory_bytes=2**34, gpus=(card,), apple_silicon=False, platform="linux-x86_64")

    def params_of(backend: BackendSpec) -> BackendParams:
        return (
            TransformersParams(deterministic=deterministic)
            if backend.params is TransformersParams
            else backend.params()
        )

    spec = registry.spec(task)
    return resolve_execution(spec, CATALOGUE.default(task), profile, host, registry, CATALOGUE, params_of).device


@pytest.mark.logic
def test_a_figure_that_follows_a_param_and_a_fixed_one_are_each_held_on_the_same_card() -> None:
    """`describe_scene` needs less when it is not deterministic; `facial_affect` needs its own figure either way."""
    affect, scene = "video.facial_affect", "video.describe_scene"
    [pyfeat] = [b for b in PACKAGED.registry.backends(affect) if b.name == "pyfeat"]
    [exact] = [b for b in PACKAGED.registry.backends(scene) if b.name == "transformers"]
    fixed, most = pyfeat.device_memory_bytes, exact.device_memory_bytes
    less = TransformersParams(deterministic=False).needed_device_memory(most)
    assert fixed is not None and most is not None and less is not None and fixed < less < most
    for on, need in ((True, most), (False, less)):
        assert pyfeat.params().needed_device_memory(fixed) == fixed
        assert [_device(scene, size, deterministic=on) for size in (need, need - 1)] == ["cuda", "cpu"]
        assert [_device(affect, size, deterministic=on) for size in (need - 1, fixed, fixed - 1)] == [
            "cuda",
            "cuda",
            "cpu",
        ]
