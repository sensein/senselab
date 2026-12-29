"""Sound written to a file: `write_audio`, which writes FLAC, and WAV only for what FLAC cannot hold."""

import functools
import importlib.metadata
import io
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple, get_args

import numpy
import soundfile

from senselab_core.kernel.formats import readable
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form
from senselab_core.runtime import pcm
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.pcm import OutOfRange
from senselab_core.runtime.storage import caller_name, path_component, publish, write_atomically

FLAC, WAV = "FLAC", "WAV"
SUFFIXES = {".flac": FLAC, ".wav": WAV}
"""The format each file name suffix asks for."""
WAV_BYTES: Final = 2**32 - 2**10  # invariant: a WAV states its size in 32 bits; the rest is room for its header
"""The most bytes of samples a WAV file holds."""
_FLOAT = "FLOAT"
_AUDIO = next(tag for tag, kind in WIRE_FORMATS.items() if kind is Audio)
_INT32_BITS = _FLOAT_BITS = 32
MAX_RATE: Final = 2**31 - 1  # invariant: libsndfile takes a rate as a signed 32-bit number


class AudioWriteReport(NamedTuple):
    """What `write_audio` did.

    `subtype` is `PCM_16`, `PCM_24` or, in a WAV file, `FLOAT`. `peak` is the highest sample of the sound, sign aside,
    and `out_of_range_fraction` the share of samples above full scale, 1. The sound was multiplied by `gain`; divide by
    it to have the original loudness. `moved` is the most a sample then moved by rounding, or by being cut off: 0 when
    the file reads back equal.
    """

    path: str
    format: str
    subtype: str
    peak: float
    out_of_range_fraction: float
    gain: float
    moved: float


@dataclass(frozen=True)
class Writing:
    """A file that can be written: where, in which format and encoding, and what its sound was found to be."""

    path: Path
    format: str
    subtype: str
    bits: pcm.Bits
    measured: pcm.Measured
    gain: float
    replace: bool


def is_sound(value: object) -> bool:
    """Whether `value` is an `Audio`, or the JSON form a run's results hold one in."""
    return isinstance(value, Audio) or (isinstance(value, Mapping) and readable(_AUDIO, value.get("format")))


def sound_of(value: object) -> Audio:
    """Return the sound `value` is, an `Audio` or its JSON form.

    Raises:
        TypeError: it is something else.
    """
    held = from_wire_form(value) if isinstance(value, Mapping) and is_sound(value) else value
    if not isinstance(held, Audio):
        found = value.get("format") if isinstance(value, Mapping) else None
        raise TypeError(f"not one sound, an `Audio`, but {found or type(value).__name__}; an envelope is no sound")
    return held


@functools.cache
def flac_holds(rate: int, channels: int) -> bool:
    """Whether the libsndfile in use writes FLAC of `channels` at `rate` Hz, by writing one frame of it."""
    try:
        with soundfile.SoundFile(io.BytesIO(), "w", rate, channels, "PCM_16", format=FLAC) as f:
            f.write(numpy.zeros((1, channels), dtype=numpy.int32))
    except soundfile.LibsndfileError:
        return False
    return True


def _require_place(target: Path, *, replace: bool) -> None:
    """Refuse a `target` that cannot be written: by its name, or by what is there already."""
    caller_name(target.name)
    for folder in target.parents:
        if os.path.lexists(folder):
            if not folder.is_dir():
                raise NotADirectoryError(f"{str(folder)!r} is no folder to write {target.name!r} in")
            break
        path_component(folder.name.replace("\\", "_"))  # a folder may have a backslash in its name
    if target.is_dir():
        raise IsADirectoryError(f"{str(target)!r} is a folder; no sound is written over it")
    if not replace and os.path.lexists(target):
        raise FileExistsError(f"{str(target)!r} is there already; pass replace=True to write over it")


def prepared(
    audio: Audio,
    path: str | os.PathLike[str],
    *,
    out_of_range: OutOfRange = "raise",
    replace: bool = False,
    bits: pcm.Bits | None = None,
) -> Writing:
    """Return how `audio` is to be written at `path`, with every check `write_audio` makes; nothing is written.

    The folder of `path` may be missing.

    Raises:
        OSError, ValueError: as `write_audio`.
    """
    pcm.require_policy(out_of_range)
    if bits is not None and bits not in get_args(pcm.Bits):
        raise ValueError(f"bits is 16, 24 or None, got {bits!r}")
    target = Path(path)
    form = SUFFIXES.get(target.suffix.lower())
    if form is None:
        raise ValueError(f"{target.name!r}: sound is written as FLAC; give a name that ends in .flac")
    _require_place(target, replace=replace)
    rate, channels = audio.sampling_rate, len(audio.channels)
    if rate > MAX_RATE:
        raise ValueError(f"{target.name!r}: no sound file states a rate of {rate:.10g} Hz")
    if rate != int(rate):
        raise ValueError(f"{target.name!r}: a sound file has a whole rate, not {rate} Hz; use `signal.resample` first")
    if audio.frames == 0:
        raise ValueError(f"{target.name!r}: the sound has no samples")
    fits = flac_holds(int(rate), channels)
    if form == FLAC and not fits:
        raise ValueError(
            f"{target.name!r}: FLAC cannot hold {channels} channels at {int(rate)} Hz; ask for a WAV file, with a "
            "name that ends in .wav"
        )
    if form == WAV and fits:
        raise ValueError(f"{target.name!r}: FLAC can hold this sound; give a name that ends in .flac")
    measured = pcm.measure(audio.read(reader=READER))
    depth = bits or measured.bits
    if form == WAV and bits is None and depth != pcm.SHORT:
        subtype, gain = _FLOAT, 1.0
    else:
        subtype, gain = f"PCM_{depth}", pcm.fitted_gain(measured, out_of_range, repr(target.name))
    if form == WAV and not wav_holds(audio.frames * channels, subtype):
        raise ValueError(f"{target.name!r}: a WAV file holds 4 GB, and this sound is larger; write it in parts")
    return Writing(target, form, subtype, depth, measured, gain, replace)


def wav_holds(samples: int, subtype: str) -> bool:
    """Whether a WAV file can state the size of `samples` samples, of all channels, in `subtype`."""
    bits = _FLOAT_BITS if subtype == _FLOAT else int(subtype.removeprefix("PCM_"))
    return samples * bits // 8 <= WAV_BYTES  # 8 bits a byte


def written(audio: Audio, writing: Writing) -> AudioWriteReport:
    """Write `audio` as `writing` says; the file is there whole or not at all.

    Raises:
        FileExistsError: another file took the name, and `writing` does not replace.
        IsADirectoryError: a folder took the name.
        OSError: the file cannot be written.
    """
    samples, moved, encoded = audio.read(reader=READER), 0.0, io.BytesIO()
    rate, channels = int(audio.sampling_rate), len(audio.channels)
    with soundfile.SoundFile(encoded, "w", rate, channels, writing.subtype, format=writing.format) as f:
        f.software = f"senselab {importlib.metadata.version('senselab-core')}"
        f.comment = audio.identity
        for block in pcm.blocks(samples):
            if writing.subtype == _FLOAT:
                f.write(block.T)
                continue
            whole, by = pcm.rounded(block, writing.bits, writing.gain)
            moved = max(moved, by)
            f.write(whole.T << (_INT32_BITS - writing.bits))
    _require_place(writing.path, replace=writing.replace)
    if writing.replace:
        write_atomically(writing.path, encoded.getvalue())
    else:
        publish(writing.path, encoded.getvalue(), on_exists="raise")
    peak, outside, _ = writing.measured
    return AudioWriteReport(str(writing.path), writing.format, writing.subtype, peak, outside, writing.gain, moved)


def write_audio(
    audio: Audio | Mapping[str, object],
    path: str | os.PathLike[str],
    *,
    out_of_range: OutOfRange = "raise",
    replace: bool = False,
    bits: pcm.Bits | None = None,
) -> AudioWriteReport:
    """Write one sound to `path`, a name that ends in `.flac`, and return what was done to its samples.

    `audio` is an `Audio`, as a call gives it, or an output of a run (`results.outputs("audio")["visit1"]`). Samples
    that are 16-bit numbers, as those of a 16-bit file, are written as such and read back equal; all others are rounded
    to 24 bits. `bits` asks for 16 or 24 whatever the samples are. Sound above full scale is refused, or with
    `out_of_range` `"warn"` cut off there and with `"normalize"` multiplied by the reciprocal of its peak. A name that
    ends in `.wav` is taken only for sound FLAC cannot hold, such as more than 8 channels; without `bits` it holds
    decimals as they are, above full scale too.

    The file says in its tags which senselab wrote it (`software`) and the identity of the sound (`comment`).

    Raises:
        FileExistsError: `path` is there already and `replace` is False.
        FileNotFoundError: the folder of `path` is not there.
        IsADirectoryError: `path` is a folder, which `replace` does not replace.
        TypeError: `audio` is not sound.
        ValueError: the name or the format cannot hold the sound, or it is above full scale under `"raise"`.
        StaleSource: the file the sound is read from has changed.
    """
    sound = sound_of(audio)
    if not Path(path).parent.is_dir():
        raise FileNotFoundError(f"there is no folder {str(Path(path).parent)!r} to write {Path(path).name!r} in")
    return written(sound, prepared(sound, path, out_of_range=out_of_range, replace=replace, bits=bits))
