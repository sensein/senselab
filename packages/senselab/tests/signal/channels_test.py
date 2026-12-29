"""`signal.channels`: the four channel operations, on audio and accelerometry, against known answers and 1.x."""

import base64
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import channels as ch
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Accelerometry, Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "preprocessing_1x.json").read_text())
RATE = 1024.0
FLOAT32_STEPS = 4 * 2.0**-23
"""The 1.x float32 mean and the float64 mean rounded once differ by at most a few float32 steps of the input's scale."""
SLOW = settings(max_examples=25)


def _golden(key: str, shape: tuple[int, ...]) -> numpy.ndarray:
    return numpy.frombuffer(base64.b64decode(GOLDEN[key]), dtype="<f4").reshape(shape)


def _noise(channels: int, frames: int, seed: int) -> numpy.ndarray:
    return (numpy.random.default_rng(seed).standard_normal((channels, frames)) * 0.2).astype(numpy.float32)


def _accel(data: numpy.ndarray, units: str = "g") -> Accelerometry:
    names = ("x", "y", "z")[: data.shape[0]]
    channels = tuple(ChannelInfo(name=n, type="accel", units=units) for n in names)
    return Accelerometry.from_group(
        RegularGroup(channels=channels, sampling_rate=50.0, data=data.astype(numpy.float32))
    )


def _call(run: Run, op: str, channels: tuple[str, ...], series: Any) -> Any:  # noqa: ANN401
    return run(ch, {"op": op, "channels": list(channels)}, series=series)["channels"]


@pytest.mark.logic
def test_vector_magnitude_is_the_euclidean_norm(run: Run) -> None:
    """A 3-4-0 triple has magnitude 5, in the units of its axes, as one channel named `magnitude`."""
    out = _call(run, "vector_magnitude", (), _accel(numpy.array([[3.0, 0.0], [4.0, 0.0], [0.0, 0.0]])))
    assert isinstance(out, Accelerometry) and out.sampling_rate == 50.0
    assert [(c.name, c.type, c.units) for c in out.channels] == [("magnitude", "accel", "g")]
    numpy.testing.assert_array_equal(out.read(), [[5.0, 0.0]])
    assert out.read().dtype == numpy.float32


@pytest.mark.logic
def test_the_magnitude_of_sound_is_refused(refused: Refused) -> None:
    """It would be an envelope, not a sound; the error names the task that gives one."""
    stereo = Audio.from_array(numpy.full((2, 8), 0.9, dtype=numpy.float32), 16_000.0)
    error = refused(ch, {"op": "vector_magnitude", "channels": []}, series=stereo)
    assert isinstance(error, UnsupportedInput) and "signal.envelope" in str(error)


@pytest.mark.logic
def test_vector_magnitude_over_named_channels_leaves_the_others_out() -> None:
    """`channels` names the axes the magnitude is over."""
    series = _accel(numpy.array([[3.0], [4.0], [12.0]]))
    out = ch.combine("vector_magnitude", series.channels, series.read().astype(numpy.float64), ("x", "y"))
    numpy.testing.assert_array_equal(out[1], [[5.0]])


def _mean_of_file(path: Path, data: numpy.ndarray, subtype: str) -> numpy.ndarray:
    soundfile.write(path, data.T, 16_000, subtype=subtype)
    samples, _ = soundfile.read(path, dtype="float32", always_2d=True)
    named = tuple(ChannelInfo(name=f"ch{i}", type="audio", units="FS") for i in range(len(data)))
    return ch.combine("mean", named, samples.T.astype(numpy.float64), ())[1]


@pytest.mark.logic
@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
def test_channels_that_cancel_are_refused_and_silent_ones_are_not(tmp_path: Path, subtype: str) -> None:
    """A tone beside the same with its sign turned, loud or quiet; silence, dither and one channel of many pass."""
    tone = numpy.sin(numpy.arange(1600) / 5)
    for level in (1.0, 0.01):
        with pytest.raises(ContentFault, match="cancel each other"):
            _mean_of_file(tmp_path / "a.wav", level * numpy.stack([tone, -tone]), subtype)
    noise = numpy.random.default_rng(0).uniform(-0.5, 0.5, (2, 2, 1600)).sum(axis=0) / 2**15
    alone = numpy.zeros((16, 1600))
    alone[3] = 0.003 * tone
    for data in (numpy.zeros((2, 1600)), noise, numpy.stack([noise[0], -noise[0]]), alone):
        _mean_of_file(tmp_path / "b.wav", data, subtype)


@pytest.mark.logic
def test_other_channels_cancel_only_at_exactly_zero() -> None:
    """A step of 16 bits says nothing of a series in another unit."""
    named = _accel(numpy.zeros((3, 1))).channels[:2]
    tone = _noise(1, 64, 0).astype(numpy.float64)
    with pytest.raises(ContentFault, match="cancel each other"):
        ch.combine("mean", named, numpy.concatenate([tone, -tone]), ())
    assert ch.combine("mean", named, numpy.concatenate([tone, 1e-6 - tone]), ())[1].any()


@pytest.mark.logic
def test_mean_averages_the_channels_named_and_all_when_none_are() -> None:
    """The mean of the named channels, or of every channel."""
    series = _accel(numpy.array([[1.0], [2.0], [6.0]]))
    samples = series.read().astype(numpy.float64)
    numpy.testing.assert_array_equal(ch.combine("mean", series.channels, samples, ())[1], [[3.0]])
    numpy.testing.assert_array_equal(ch.combine("mean", series.channels, samples, ("x", "z"))[1], [[3.5]])


@pytest.mark.logic
def test_select_keeps_the_named_channels_in_the_order_given(run: Run) -> None:
    """Channels come out in the order named, each as it was."""
    series = Audio.from_array(_noise(3, 16, 5), RATE)
    out = _call(run, "select", ("ch2", "ch0"), series)
    assert [c.name for c in out.channels] == ["ch2", "ch0"]
    numpy.testing.assert_array_equal(out.read(), series.read()[[2, 0]])


@pytest.mark.logic
def test_rereference_subtracts_the_mean_of_the_reference_channels(run: Run) -> None:
    """Every channel loses the mean of the reference set; the reference is recorded on each channel."""
    series = _accel(numpy.array([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]]))
    out = _call(run, "rereference", ("x", "y"), series)
    numpy.testing.assert_allclose(out.read(), series.read() - series.read()[:2].mean(axis=0), atol=1e-7)
    assert {c.reference for c in out.channels} == {"mean(x,y)"} and [c.name for c in out.channels] == ["x", "y", "z"]


@pytest.mark.logic
def test_a_series_keeps_its_class_and_anchor_start(run: Run) -> None:
    """Audio stays Audio and accelerometry stays accelerometry; a bare group stays a bare group."""
    audio = Audio.from_array(_noise(2, 64, 1), RATE)
    assert isinstance(_call(run, "mean", (), audio), Audio)
    assert isinstance(_call(run, "select", ("ch1",), audio), Audio)
    group = RegularGroup(channels=audio.channels, sampling_rate=RATE, data=_noise(2, 64, 1))
    assert type(_call(run, "mean", (), group)) is RegularGroup


@pytest.mark.logic
def test_an_output_the_class_does_not_hold_is_a_content_fault(refused: Refused) -> None:
    """Two accelerometry channels are not accelerometry: the item fails, as a content fault."""
    error = refused(ch, {"op": "select", "channels": ["x", "y"]}, series=_accel(numpy.zeros((3, 4))))
    assert isinstance(error, ContentFault) and "accelerometry" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("op", "channels", "message"),
    [
        ("select", ("w",), "w"),
        ("select", ("x", "x"), "twice"),
        ("select", (), "names no channel"),
        ("mean", ("w",), "w"),
        ("rereference", ("w",), "w"),
    ],
)
def test_a_bad_channel_list_is_a_content_fault(
    refused: Refused, op: str, channels: tuple[str, ...], message: str
) -> None:
    """An unknown or repeated channel name, or a selection of none, fails the item and names the fault."""
    error = refused(ch, {"op": op, "channels": list(channels)}, series=_accel(numpy.zeros((3, 4))))
    assert isinstance(error, ContentFault) and message in str(error)


@pytest.mark.logic
def test_combining_channels_of_different_units_or_types_is_refused(refused: Refused) -> None:
    """A mean or magnitude over channels that differ in units or type has no units: refused."""
    mixed = RegularGroup(
        channels=(
            ChannelInfo(name="a", type="accel", units="g"),
            ChannelInfo(name="b", type="accel", units="m/s^2"),
        ),
        sampling_rate=50.0,
        data=numpy.zeros((2, 4), dtype=numpy.float32),
    )
    for op in ("mean", "vector_magnitude", "rereference"):
        assert isinstance(refused(ch, {"op": op, "channels": []}, series=mixed), ContentFault)


@pytest.mark.logic
def test_rereference_refuses_channels_of_other_units_than_the_reference(refused: Refused) -> None:
    """The reference's mean is subtracted from every channel, so every channel must share its type and units."""
    group = RegularGroup(
        channels=(ChannelInfo(name="ecg", type="ecg", units="mV"), ChannelInfo(name="eda", type="eda", units="uS")),
        sampling_rate=50.0,
        data=numpy.ones((2, 4), dtype=numpy.float32),
    )
    error = refused(ch, {"op": "rereference", "channels": ["ecg"]}, series=group)
    assert isinstance(error, ContentFault) and "ecg" in str(error)


@pytest.mark.logic
@SLOW
@given(seed=st.integers(0, 2**16), perm=st.permutations([0, 1, 2]), gain=st.floats(0.1, 10.0))
def test_mean_and_magnitude_ignore_channel_order_and_scale_with_gain(seed: int, perm: list[int], gain: float) -> None:
    """Both operations are symmetric in their channels; the magnitude is the norm and scales with the input."""
    series = _accel(numpy.random.default_rng(seed).standard_normal((3, 40)))
    x = series.read().astype(numpy.float64)
    for op in ("mean", "vector_magnitude"):
        _, base = ch.combine(op, series.channels, x, ())
        _, permuted = ch.combine(op, series.channels, x[perm], ())
        numpy.testing.assert_allclose(permuted, base, rtol=1e-12, atol=1e-12)
        _, scaled = ch.combine(op, series.channels, gain * x, ())
        numpy.testing.assert_allclose(scaled, gain * base, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_allclose(
        ch.combine("vector_magnitude", series.channels, x, ())[1][0], numpy.linalg.norm(x, axis=0)
    )
    assert numpy.all(ch.combine("vector_magnitude", series.channels, x, ())[1] >= numpy.abs(x).max(axis=0) - 1e-12)


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_member_downmix_audios_to_mono_parity(run: Run) -> None:
    """C-13's `downmix_audios_to_mono` is `op=mean` over every channel, as 1.x at the mark averaged them."""
    member = _member("downmix_audios_to_mono")
    assert (member.task, member.params, member.status) == ("signal.channels", {"op": "mean"}, "ported")
    assert member.former_defaults == {}
    for key, channels, seed in (("downmix", 2, 1), ("downmix3", 3, 2)):
        data = _noise(channels, 64, seed)
        out = _call(run, member.params["op"], (), Audio.from_array(data, RATE))
        assert out.channels[0].type == "audio" and out.sampling_rate == RATE
        numpy.testing.assert_allclose(
            out.read(), _golden(key, (1, 64)), rtol=0, atol=FLOAT32_STEPS * numpy.abs(data).max()
        )


@pytest.mark.logic
def test_member_select_channel_from_audios_parity(run: Run, refused: Refused) -> None:
    """C-13's `select_channel_from_audios` is `op=select` over one channel name; an index past the end is refused."""
    member = _member("select_channel_from_audios")
    assert (member.task, member.params, member.status) == ("signal.channels", {"op": "select"}, "ported")
    audio = Audio.from_array(_noise(3, 64, 2), RATE)
    out = _call(run, member.params["op"], ("ch1",), audio)
    numpy.testing.assert_array_equal(out.read(), _golden("select", (1, 64)))
    assert GOLDEN["select_out_of_range"] is not None
    assert isinstance(refused(ch, {"op": "select", "channels": ["ch3"]}, series=audio), ContentFault)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each member's params are values of the task's declared params, and the task's defaults add nothing to them."""
    for name in ("downmix_audios_to_mono", "select_channel_from_audios"):
        member = _member(name)
        params = ch.ChannelsParams.model_validate(member.params)
        assert params.channels == () and params.op == member.params["op"]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.channels::", "signal.channels/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
