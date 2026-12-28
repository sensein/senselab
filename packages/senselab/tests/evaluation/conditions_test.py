"""The generated recordings of a robustness check have the property they are named for."""

from pathlib import Path

import numpy
import pytest
import soundfile
from pydantic import ValidationError
from senselab.evaluation.conditions import SETTINGS, Condition, conditions, recordings_of
from senselab_core.kernel.dataset import FileInput
from senselab_core.testing.synth_video import sound_form

pytestmark = pytest.mark.logic

SHORT = {name: {"duration_s": 2} for name in SETTINGS["audio"]["conditions"] if name != "very_short"}


Sounds = dict[str, tuple[numpy.ndarray, soundfile._SoundFileInfo]]
"""The samples, by channel, and the header of each generated sound file."""


@pytest.fixture(scope="module")
def sounds(tmp_path_factory: pytest.TempPathFactory) -> Sounds:
    """Return the samples, by channel, and the header of each generated sound file, at most 2 s long."""
    made = {c.name: c.make(tmp_path_factory.mktemp(c.name)) for c in conditions("audio", SHORT)}
    return {n: (soundfile.read(p, always_2d=True)[0].T, soundfile.info(p)) for n, p in made.items()}


def _db(x: numpy.ndarray) -> float:
    return float(20 * numpy.log10(numpy.sqrt(numpy.mean(x**2))))


def test_each_sound_file_has_the_rate_channels_and_format_it_is_named_for(sounds: Sounds) -> None:
    """The header of each file is as its recipe says."""
    headers = {name: (i.samplerate, i.channels, i.format, i.subtype) for name, (_, i) in sounds.items()}
    assert headers["clean"] == (16000, 1, "WAV", "PCM_16")
    assert [headers[f"rate_{r}"][0] for r in (8000, 44100, 48000)] == [8000, 44100, 48000]
    assert (headers["stereo"][1], headers["six_channels"][1]) == (2, 6)
    assert [headers[n][2:] for n in ("wav_24_bit", "wav_float", "flac", "ogg", "mp3")] == [
        ("WAV", "PCM_24"),
        ("WAV", "FLOAT"),
        ("FLAC", "PCM_16"),
        ("OGG", "VORBIS"),
        ("MP3", "MPEG_LAYER_III"),
    ]


def test_each_sound_is_as_loud_noisy_and_long_as_it_is_named_for(sounds: Sounds) -> None:
    """Silence is zeros, clipping holds full scale, a low level is low, and noise fills the pauses of the clean one."""
    held = {name: x[0] for name, (x, _) in sounds.items()}
    assert not held["silence"].any() and held["silence"].size == 32000
    assert numpy.mean(numpy.abs(held["clipping"]) > 0.99) > 0.05 and numpy.abs(held["clean"]).max() < 0.51
    assert numpy.abs(held["low_level"]).max() == pytest.approx(0.001, rel=0.05)
    pause = slice(int(7.1 / 4 * 16000), int(7.9 / 4 * 16000))
    assert _db(held["noise"][pause]) > _db(held["clean"][pause]) + 20
    assert held["very_short"].size == 320
    assert _db(held["echo"][pause]) > _db(held["clean"][pause]) + 20
    assert _db(held["distant"][pause]) > _db(held["clean"][pause]) + 10


def test_a_long_sound_repeats_a_stretch_and_the_files_are_the_same_each_time(tmp_path: Path) -> None:
    """Only `stretch_s` is made, and making a file again gives its bytes."""
    [long] = [c for c in conditions("audio", {"long": {"duration_s": 25, "snr_db": None}}) if c.name == "long"]
    x, rate = soundfile.read(long.make(tmp_path))
    assert x.size == 25 * rate and numpy.array_equal(x[: 5 * rate], x[20 * rate :])
    first = (tmp_path / "long.wav").read_bytes()
    assert long.make(tmp_path).read_bytes() == first


def test_every_sound_file_has_the_same_bytes_whenever_it_is_made(tmp_path: Path) -> None:
    """Whatever the format writes beside the sound, a time or a number for the stream; it is still read as before."""
    for made in (
        c for c in conditions("audio", SHORT) if c.name in ("clean", "wav_24_bit", "wav_float", "flac", "mp3", "ogg")
    ):
        first = made.make(tmp_path)
        held, sound = first.read_bytes(), soundfile.read(first)[0]
        again = made.make(tmp_path)
        assert again.read_bytes() == held, made.name
        assert sound.size == 32000 or made.name in ("mp3", "ogg")


@pytest.mark.parametrize("name", ["wav_float", "ogg"])
def test_what_changes_with_time_is_taken_out_of_a_file_without_touching_its_sound(tmp_path: Path, name: str) -> None:
    """The time a float WAV was written and the serial number of an Ogg stream are 0."""
    [made] = [c for c in conditions("audio", SHORT) if c.name == name]
    data = made.make(tmp_path).read_bytes()
    if name == "ogg":
        pages = [i for i in range(len(data)) if data.startswith(b"OggS\0", i)]
        assert len(pages) > 2 and all(data[i + 14 : i + 18] == bytes(4) for i in pages)
    else:
        assert data[data.index(b"PEAK") + 12 :][:4] == bytes(4)
    assert numpy.abs(soundfile.read(tmp_path / f"{name}.{'ogg' if name == 'ogg' else 'wav'}")[0]).max() > 0.4


def test_two_speakers_take_turns_and_overlap(tmp_path: Path) -> None:
    """The second voice is silent until just before the first one's turn ends."""
    changes = {"two_speakers": {"snr_db": None, "turn_s": 1, "overlap_s": 0.5, "duration_s": 2}}
    [two] = [c for c in conditions("audio", changes) if c.name == "two_speakers"]
    [one] = [c for c in conditions("audio", {"clean": {"snr_db": None, "duration_s": 2}}) if c.name == "clean"]
    (x, _), (alone, _) = soundfile.read(two.make(tmp_path)), soundfile.read(one.make(tmp_path))
    ratio = numpy.abs(x).max() / numpy.abs(alone).max()
    early, late = slice(0, 7900), slice(8000, 15000)

    def alike(part: slice) -> float:
        return float(numpy.corrcoef(x[part], alone[part])[0, 1])

    assert ratio == pytest.approx(1, abs=0.01) and alike(early) > 0.999 > alike(late)


def test_every_video_condition_is_written_with_its_length(tmp_path: Path) -> None:
    """Each is an AVI, the silent one has no audio stream, and the length counts the frames left out."""
    made = {c.name: (c, c.make(tmp_path).read_bytes()) for c in conditions("video")}
    assert all(data[:4] == b"RIFF" for _, data in made.values())
    assert [name for name, (_, data) in made.items() if b"auds" not in data] == ["no_sound"]
    assert (made["uneven_rate"][0].duration_s, made["one_frame"][0].duration_s) == (3, 0.1)


def test_the_sound_of_the_videos_is_what_speech_models_take_but_for_two(tmp_path: Path) -> None:
    """One has a lower rate; one is as phones record. One lasts as many frames as a model of clips reads."""
    made = {c.name: c.make(tmp_path) for c in conditions("video")}
    forms = {name: sound_form(path) for name, path in made.items()}
    assert {name: form for name, form in forms.items() if form != (16000, 1)} == {
        "no_sound": None,
        "low_rate_sound": (8000, 1),
        "phone": (48000, 2),
    }
    assert SETTINGS["video"]["conditions"]["clip"]["frames"] == 64


def test_no_two_videos_have_the_same_sound(tmp_path: Path) -> None:
    """A run refuses equal sound of two videos, as each has a clock of its own; lengths are made equal to see it."""
    held = [name for name, own in SETTINGS["video"]["conditions"].items() if own.get("sound", True)]
    form = {"frames": 2, "fps": 5, "width": 4, "height": 4, "sound_rate": 16000, "sound_channels": 1, "dropped": []}
    files = [c.make(tmp_path).read_bytes() for c in conditions("video", dict.fromkeys(held, form)) if c.name in held]
    assert len(files) == len(held) > 1 and len(set(files)) == len(files)


def test_a_wrong_change_is_refused() -> None:
    """An unknown kind, condition or setting and a value out of range each say so."""
    with pytest.raises(ValueError, match="'audio' or 'video'"):
        conditions("text")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no audio condition 'windy'"):
        conditions("audio", {"windy": {}})
    for change in ({"loudness": 3}, {"duration_s": 0}):
        with pytest.raises(ValidationError):
            conditions("audio", {"noise": change})


def test_conditions_of_your_own_become_records(tmp_path: Path) -> None:
    """A condition's file is the record's input under its kind; names are unique and kinds are not mixed."""
    file = tmp_path / "mine.wav"
    file.write_bytes(b"")
    mine = Condition("mine", "my microphone", "audio", lambda _: file)
    made, failed = recordings_of([mine, Condition("lost", "no file", "audio", lambda d: d / "lost.wav")], tmp_path)
    [record] = made.records()
    assert failed.keys() == {"lost"} and failed["lost"].type == "FileNotFoundError"
    assert not mine.generated and all(c.generated for c in conditions("audio") + conditions("video"))
    assert record.id == "mine" and record.inputs["audio"] == FileInput(path=str(file)) and dict(record.sidecar) == {}
    film = Condition("film", "my camera", "video", lambda _: file, 2.0)
    for given in ([], [mine, mine], [mine, film]):
        with pytest.raises(ValueError, match="conditions"):
            recordings_of(given, tmp_path)
