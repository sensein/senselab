"""The `clearvoice` backend of `audio.separate`: MossFormer2_SS_16K, its two channels, faults and worker contract."""

from typing import Any

import numpy
import pytest
from senselab.audio.tasks import clearvoice as shared
from senselab.audio.tasks.separation import clearvoice as sep_cv
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

RATE = 16_000


def _audio(samples: int, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = (0.3 * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _sep_run(
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    **params: Any,  # noqa: ANN401 - task params
) -> list[dict[str, Any]]:
    state = sep_cv.load({"stub": True, "device": "cpu"})
    return sep_cv.handle(state, items, {**params, **({FAULT_KEY: faults} if faults else {})})


def _separated(result: dict[str, Any]) -> Audio:
    out = from_wire_form(result["outputs"]["separated"])
    assert isinstance(out, Audio)
    return out


@pytest.mark.contract
def test_separate_gives_one_multichannel_audio() -> None:
    """`audio.separate` reads one mono `Audio` and gives one `separated` `Audio`, two channels."""
    spec = REGISTRY.spec("audio.separate")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"separated": "Audio"}


@pytest.mark.contract
def test_separate_backend_serves_the_mossformer_model_in_the_clearvoice_env() -> None:
    """One isolated backend `clearvoice` over the MossFormer2_SS_16K model, in the `clearvoice` env."""
    (spec,) = [b for b in REGISTRY.backends("audio.separate") if b.name == "clearvoice"]
    assert spec.models == (sep_cv.MODEL_ID,) and spec.env.kind == "isolated" and spec.env.name == "clearvoice"
    assert spec.worker in spec.worker_sources and spec.devices == ("cuda", "cpu")
    assert spec.precision == {"cuda": "float32", "cpu": "float32"} and spec.version == "1"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY)
        if name.startswith(("audio.separate/clearvoice::",))
    ],
)
def test_separate_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The clearvoice backend of `audio.separate` satisfies the generated contract on its load stub."""
    case()


@pytest.mark.logic
def test_separated_is_one_audio_of_two_channels_on_the_inputs_clock() -> None:
    """The stub gives the input and its reversal as two channels of one `Audio`, same rate and clock."""
    audio = _audio(5_001, seed=2)
    out = _separated(_sep_run([_item("a", audio)])[0])
    assert out.sampling_rate == audio.sampling_rate and out.frames == audio.frames
    assert out.anchor == audio.anchor and [c.name for c in out.channels] == ["ch0", "ch1"]
    samples = out.read()
    assert numpy.array_equal(samples[0], audio.read()[0])
    assert numpy.array_equal(samples[1], audio.read()[0][::-1])


@pytest.mark.logic
def test_a_separated_audio_does_not_depend_on_its_batch_mates() -> None:
    """Items alone or together give the same channels."""
    short, long = _item("s", _audio(900, seed=1)), _item("l", _audio(35_000, seed=2))
    together = _sep_run([short, long])
    assert numpy.array_equal(_separated(together[0]).read(), _separated(_sep_run([short])[0]).read())
    assert numpy.array_equal(_separated(together[1]).read(), _separated(_sep_run([long])[0]).read())


@pytest.mark.logic
@pytest.mark.parametrize("audio", [_audio(2_000, channels=2), _audio(2_000, rate=8_000)], ids=["stereo", "rate"])
def test_separate_unsupported_audio_is_a_content_fault(audio: Audio) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _sep_run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault)


@pytest.mark.logic
def test_separate_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(1_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _sep_run(items)
    faulted = _sep_run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_separated(faulted[2]).read(), _separated(clean[2]).read())


@pytest.mark.logic
def test_separate_unknown_backend_param_is_refused() -> None:
    """A backend param the backend does not declare is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _sep_run([_item("a", _audio(1_000))], backend_params={"bogus": 1})


class SepOneSource:
    """A model that returns a single source."""

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return one source."""
        return samples[None, :]


@pytest.mark.logic
def test_a_single_separated_source_is_a_fault_not_an_unseparated_mixture() -> None:
    """One source has not separated anything: the item fails rather than returning the mixture as a voice."""
    [result] = sep_cv.handle(shared.State(SepOneSource()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ValueError) and "not the two" in str(result["error"])


class SepThreeSources:
    """A model that returns three sources."""

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return three sources."""
        return numpy.stack([samples, samples, samples])


@pytest.mark.logic
def test_more_than_two_separated_sources_is_a_fault() -> None:
    """The checkpoint was trained on two voices; three sources are not a third voice to keep."""
    [result] = sep_cv.handle(shared.State(SepThreeSources()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ValueError) and "3 sources" in str(result["error"])


@pytest.mark.logic
def test_separate_load_refuses_a_ref_and_a_wrong_model_name() -> None:
    """A model loads by commit only, and only the separation checkpoint through this backend."""
    with pytest.raises(ValueError):
        sep_cv.load({"model": {"source": "hf", "id": sep_cv.MODEL_ID, "identity": "main"}})
    with pytest.raises(ValueError, match="MossFormer2_SS_16K"):
        sep_cv.load(
            {
                "model": {"source": "hf", "id": "alibabasglab/FRCRN_SE_16K", "identity": "a" * 40},
                "device": "cpu",
                "dtype": "float32",
            }
        )
