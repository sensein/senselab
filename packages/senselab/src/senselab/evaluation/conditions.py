"""The recordings of a robustness check: conditions a tool meets, generated or your own, each written when needed."""

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy
import soundfile
from pydantic import Field
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.dataset import Dataset
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.testing.synth import noise
from senselab_core.testing.synth_video import write_avi

from senselab.evaluation.scoring import guarded

SETTINGS: dict[str, Any] = load_yaml(
    resources.files("senselab").joinpath("evaluation/data/robustness.yaml"), "robustness.yaml"
)
"""The packaged settings, `evaluation/data/robustness.yaml`."""

Kind = Literal["audio", "video"]
"""What a condition's file holds, and the name of the record input it is given as."""

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(ge=1)]


@dataclass(frozen=True)
class Condition:
    """A recording a tool is tried on.

    Attributes:
        name: The name it has in the result.
        about: What is particular about it.
        kind: `audio` or `video`.
        make: Called with a directory; writes or fetches the file there, or anywhere else, and returns its path.
        duration_s: Its length in seconds. Without it, times in an output are checked for a sound file only.
    """

    name: str
    about: str
    kind: Kind
    make: Callable[[Path], Path]
    duration_s: float | None = None

    @property
    def generated(self) -> bool:
        """Whether senselab makes the file from a recipe, so that nothing said about it is private."""
        written = getattr(self.make, "func", None)
        return isinstance(getattr(written, "__self__", None), SoundRecipe | PictureRecipe)


class Voice(Frozen):
    """How the speech-like sound is made: `voice` of `robustness.yaml`, which says what each value is."""

    syllables_per_s: Positive
    syllables_per_phrase: Count
    vowels: tuple[tuple[Positive, Positive, Positive], ...]
    formant_width_hz: Positive
    top_hz: Positive
    pitch_movement: Annotated[float, Field(ge=0, lt=1)]
    pitch_cycles_per_s: Positive
    stretch_s: Positive
    seed: Annotated[int, Field(ge=0)]

    def stretch(self, pitch_hz: float, samples: int, rate: int) -> numpy.ndarray:
        """Return `samples` of one voice at `pitch_hz`: syllables of random vowels in phrases, with pauses between."""
        rng = numpy.random.default_rng([self.seed, round(pitch_hz)])
        t = numpy.arange(samples) / rate
        place = t * self.syllables_per_s
        syllable = place.astype(int)
        spoken = numpy.arange(syllable[-1] + 1) % (self.syllables_per_phrase + 1) < self.syllables_per_phrase
        vowels = numpy.asarray(self.vowels)[rng.integers(len(self.vowels), size=spoken.size)]
        pitch = pitch_hz * (1 + self.pitch_movement * numpy.sin(2 * numpy.pi * self.pitch_cycles_per_s * t))
        phase = 2 * numpy.pi * numpy.cumsum(pitch) / rate
        highest = min(self.top_hz, rate / 2) / (pitch_hz * (1 + self.pitch_movement))
        wave = numpy.zeros(samples)
        for harmonic in range(1, int(highest) + 1):
            apart = (harmonic * pitch_hz - vowels) / self.formant_width_hz
            gain = (numpy.exp(-(apart**2) / 2).sum(axis=1) + 1 / harmonic) / harmonic
            wave += (gain * spoken)[syllable] * numpy.sin(harmonic * phase)
        spoken_wave: numpy.ndarray = wave * numpy.sin(numpy.pi * (place - syllable)) ** 2
        return spoken_wave


class SoundRecipe(Frozen):
    """What a generated sound file holds; `audio` of `robustness.yaml` has the values.

    Attributes:
        about: What is particular about it.
        duration_s: Its length in seconds.
        sampling_rate: Samples per second.
        channels: How many channels hold the same sound.
        pitches_hz: The pitch of each voice. Several voices take turns.
        turn_s: The length of a turn.
        overlap_s: How long the next voice starts before a turn ends.
        echo_s: How much later each sound comes back once, None for no echo.
        echo_gain: How loud it comes back.
        reverb_s: The time a room's sound takes to fall by 60 dB, None for no room.
        direct_db: The level of the direct sound over the room's.
        snr_db: The level of the voices over added noise, None for no noise.
        peak_dbfs: The highest level, which is cut off above 0; None for digital silence.
        format: The file's format, as soundfile names it.
        subtype: The file's encoding, as soundfile names it.
    """

    about: str
    duration_s: Positive
    sampling_rate: Count
    channels: Count
    pitches_hz: tuple[Positive, ...] = Field(min_length=1)
    turn_s: Positive
    overlap_s: Annotated[float, Field(ge=0)]
    echo_s: Positive | None
    echo_gain: float
    reverb_s: Positive | None
    direct_db: float
    snr_db: float | None
    peak_dbfs: float | None
    format: str
    subtype: str

    def samples(self) -> numpy.ndarray:
        """Return its samples, `(samples,)`, from -1 to 1."""
        count = max(1, round(self.duration_s * self.sampling_rate))
        if self.peak_dbfs is None:
            return numpy.zeros(count)
        voice = Voice.model_validate(SETTINGS["voice"])
        made = min(count, round(voice.stretch_s * self.sampling_rate))
        wave = self._voices(voice, made)
        if self.echo_s is not None:
            wave = wave + self.echo_gain * _later(wave, round(self.echo_s * self.sampling_rate))
        if self.reverb_s is not None:
            wave = self._in_room(wave, self.reverb_s, voice.seed)
        wave = numpy.resize(wave, count)
        if self.snr_db is not None:
            hiss = noise(duration_s=self.duration_s, sampling_rate=self.sampling_rate, seed=voice.seed).read()[0]
            wave = wave + numpy.resize(hiss, count) * _gain(-self.snr_db) * _level(wave) / _level(hiss)
        full: numpy.ndarray = numpy.clip(wave * _gain(self.peak_dbfs) / numpy.abs(wave).max(), -1, 1)
        return full

    def _voices(self, voice: Voice, count: int) -> numpy.ndarray:
        """Return the voices together, each in its turns when there are several."""
        voices = [voice.stretch(pitch, count, self.sampling_rate) for pitch in self.pitches_hz]
        if len(voices) == 1:
            return voices[0]
        t = numpy.arange(count) / self.sampling_rate
        within = [(t + self.overlap_s - i * self.turn_s) % (len(voices) * self.turn_s) for i in range(len(voices))]
        wave: numpy.ndarray = sum(
            (v * (w < self.turn_s + self.overlap_s) for v, w in zip(voices, within, strict=True)), numpy.zeros(count)
        )
        return wave

    def _in_room(self, wave: numpy.ndarray, reverb_s: float, seed: int) -> numpy.ndarray:
        """Return `wave` with the sound of a room: its convolution with noise that falls by 60 dB in `reverb_s`."""
        tail = numpy.random.default_rng(seed).standard_normal(max(1, round(reverb_s * self.sampling_rate)))
        tail *= numpy.power(10.0, -3 * numpy.arange(tail.size) / tail.size)
        size = wave.size + tail.size
        room = numpy.fft.irfft(numpy.fft.rfft(wave, size) * numpy.fft.rfft(tail, size), size)[: wave.size]
        return wave * _gain(self.direct_db) / _level(wave) + room / _level(room)

    def write(self, name: str, directory: Path) -> Path:
        """Write the file as `<name>.<format>` in `directory` and return its path."""
        path = directory / f"{name}.{self.format.lower()}"
        wave = numpy.tile(self.samples()[:, None], (1, self.channels)).astype(numpy.float32)
        soundfile.write(path, wave, self.sampling_rate, format=self.format, subtype=self.subtype)
        path.write_bytes(_timeless(path.read_bytes()))
        return path


def _timeless(data: bytes) -> bytes:
    """Return a sound file with 0 for what differs each time it is written: when, or the serial number of its stream."""
    if data.startswith(b"RIFF") and 0 < (peak := data.find(b"PEAK")) < data.find(b"data"):
        stamp = peak + 12  # after the name, the size and the version of the chunk
        return data[:stamp] + bytes(4) + data[stamp + 4 :]
    if not data.startswith(b"OggS"):
        return data
    pages, start = [], 0
    while start < len(data):
        segments = data[start + 26]
        end = start + 27 + segments + sum(data[start + 27 : start + 27 + segments])
        page = bytearray(data[start:end])
        page[14:18] = page[22:26] = bytes(4)  # the serial number, and the checksum, which is taken with 0 in its place
        page[22:26] = _ogg_checksum(page).to_bytes(4, "little")
        pages.append(bytes(page))
        start = end
    return b"".join(pages)


def _ogg_checksum(page: bytes | bytearray) -> int:
    """Return the CRC-32 of an Ogg page: polynomial 04c11db7, highest bit first, from 0 (RFC 3533)."""
    crc = 0
    for byte in page:
        crc = (crc << 8 & 0xFFFFFFFF) ^ _OGG_CRC[crc >> 24 ^ byte]
    return crc


def _crc_of(byte: int) -> int:
    crc = byte << 24
    for _ in range(8):
        crc = (crc << 1 ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xFFFFFFFF
    return crc


_OGG_CRC = tuple(map(_crc_of, range(256)))


def _gain(db: float) -> float:
    return float(10 ** (db / 20))


def _level(wave: numpy.ndarray) -> float:
    """Return the root mean square of `wave`, 1 for silence."""
    return float(numpy.sqrt(numpy.mean(wave**2))) or 1.0


def _later(wave: numpy.ndarray, by: int) -> numpy.ndarray:
    return numpy.concatenate([numpy.zeros(by), wave])[: wave.size]


class PictureRecipe(Frozen):
    """What a generated video file holds; `video` of `robustness.yaml` has the values.

    Attributes:
        about: What is particular about it.
        frames: How many frames it lasts.
        fps: Frames per second, a divisor of `sound_rate`.
        width: Pixels across, a multiple of 4.
        height: Pixels down.
        sound: Whether it has a tone; without it there is no audio stream.
        sound_rate: Sampling rate of the tone in Hz.
        sound_channels: How many channels hold the same tone.
        tone_hz: Frequency of the tone.
        dropped: The frames left out, by number from 0. Those after them keep their times.
    """

    about: str
    frames: Count
    fps: Count
    width: Annotated[int, Field(ge=4, multiple_of=4)]
    height: Count
    sound: bool
    sound_rate: Count
    sound_channels: Count
    tone_hz: Annotated[float, Field(gt=0)]
    dropped: tuple[int, ...]

    @property
    def duration_s(self) -> float:
        """Its length in seconds."""
        return self.frames / self.fps

    def write(self, name: str, directory: Path) -> Path:
        """Write the file as `<name>.avi` in `directory` and return its path."""
        return write_avi(
            directory / f"{name}.avi",
            frames=self.frames,
            side=self.width,
            height=self.height,
            fps=self.fps,
            sound=self.sound,
            audio_rate=self.sound_rate,
            audio_channels=self.sound_channels,
            tone_hz=self.tone_hz,
            dropped=self.dropped,
        )


_RECIPES: Mapping[Kind, type[SoundRecipe] | type[PictureRecipe]] = {"audio": SoundRecipe, "video": PictureRecipe}


def conditions(kind: Kind, changes: Mapping[str, Mapping[str, object]] | None = None) -> tuple[Condition, ...]:
    """Return the generated conditions of `kind`, `audio` or `video`.

    The sound is speech-like, not speech, and no video shows a person.

    Args:
        kind: What the recordings are.
        changes: Other settings by the name of a condition, as in `{"noise": {"snr_db": -5}}`; `SoundRecipe` and
            `PictureRecipe` list them.

    Raises:
        ValueError: `kind` is neither, `changes` names no condition or setting, or a setting is out of range.
    """
    if kind not in _RECIPES:
        raise ValueError(f"the generated conditions are {' or '.join(map(repr, _RECIPES))}, not {kind!r}")
    changes, held = changes or {}, SETTINGS[kind]["conditions"]
    if unknown := sorted(changes.keys() - held.keys()):
        raise ValueError(f"no {kind} condition {unknown[0]!r}; they are {', '.join(held)}")
    recipes = {
        name: _RECIPES[kind].model_validate({**SETTINGS[kind]["defaults"], **own, **changes.get(name, {})})
        for name, own in held.items()
    }
    return tuple(
        Condition(name, recipe.about, kind, functools.partial(recipe.write, name), recipe.duration_s)
        for name, recipe in recipes.items()
    )


def recordings_of(given: Sequence[Condition], directory: Path) -> tuple[Dataset, dict[str, FaultRecord]]:
    """Write the files of `given` in `directory` and return them as records, each with its kind as its input.

    A condition whose file cannot be made is left out; its error is in the second value by its name.

    Raises:
        ValueError: there is none, two have one name, they are not all of one kind, or no file could be made.
    """
    names = [c.name for c in given]
    if not given or len(set(names)) < len(names):
        raise ValueError(f"conditions are at least one, each with its own name, not {names}")
    if len({c.kind for c in given}) > 1:
        raise ValueError("conditions of one check are all audio or all video; check each kind on its own")
    paths = {c.name: guarded(functools.partial(_made, c, directory)) for c in given}
    failed = {name: path for name, path in paths.items() if isinstance(path, FaultRecord)}
    if len(failed) == len(given):
        [first, *_] = failed.values()
        raise ValueError(f"no condition could be made; the first gave {first.type}: {first.message}")
    made = from_records(
        {
            "id": c.name,
            "inputs": {c.kind: paths[c.name]},
            "sidecar": {} if c.duration_s is None else {"duration_s": c.duration_s},
        }
        for c in given
        if c.name not in failed
    )
    return made, failed


def _made(condition: Condition, directory: Path) -> Path:
    """Return the path of the condition's file, made now.

    Raises:
        FileNotFoundError: `make` returned the path of no file.
    """
    path = Path(condition.make(directory))
    if not path.is_file():
        raise FileNotFoundError(f"no file at {path}")
    return path
