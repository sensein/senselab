"""Sound files on disk: the sound codec, decoding, and `open_audio`.

`open_audio` is the entry point for audio from a file, `source_group` for any regular group read from a
sound file, and `READER` the `SourceReader` that decodes their samples. Stamps are taken and checked by `stamping`.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Final

import numpy
import soundfile
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE

from senselab_core.kernel._base import value_digest
from senselab_core.kernel.signals import (
    Audio,
    ChannelInfo,
    RegularGroup,
    SourceStamp,
    UndecodableSource,
    audio_channels,
)
from senselab_core.runtime import stamping
from senselab_core.runtime.stamping import Probe

DECODER = f"soundfile {soundfile.__version__}, libsndfile {soundfile.__libsndfile_version__}"
"""The decoder `open_audio` reads with, as an execution context records it."""


_SYSTEM_ERROR: Final = 2  # invariant: libsndfile's SF_ERR_SYSTEM, a failure of the system, not of the file's data
"""The libsndfile code of a system error; every other code is a file that cannot be decoded."""


def _header(f: soundfile.SoundFile) -> str:
    fields = {"frames": f.frames, "channels": f.channels, "samplerate": f.samplerate, "format": f.format}
    return value_digest("soundfile.info", {**fields, "subtype": f.subtype})


class SoundCodec:
    """The `stamping.Codec` of sound files, opened by soundfile."""

    @contextmanager
    def open(self, file: BinaryIO) -> Iterator[soundfile.SoundFile]:
        """Open `file` as sound.

        Raises:
            UndecodableSource: if libsndfile cannot decode it, truncated or not a sound file.
            OSError: if libsndfile reports a system error.
        """
        try:
            sound = soundfile.SoundFile(file)
        except soundfile.LibsndfileError as exc:
            if exc.code == _SYSTEM_ERROR:
                raise OSError(f"the file cannot be opened: {exc}") from exc
            raise UndecodableSource(f"not a sound file: {exc}") from exc
        with sound as f:
            yield f

    def probe(self, opened: soundfile.SoundFile) -> Probe:
        """Return the sound file's frames, rate, channel count and header digest."""
        return Probe(opened.frames, opened.samplerate, opened.channels, _header(opened))

    def default_channels(self, count: int) -> tuple[ChannelInfo, ...]:
        """Return `count` audio channels."""
        return audio_channels(count)


SOUND = SoundCodec()
"""The process's sound codec."""


def stamp(
    path: str | os.PathLike[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    channels: tuple[ChannelInfo, ...] | None = None,
) -> SourceStamp:
    """Return the stamp of the sound file at `path`, as `stamping.stamp`; `channels` default to audio channels."""
    return stamping.stamp(path, SOUND, chunk_size=chunk_size, channels=channels)


def check(recorded: SourceStamp, path: str | os.PathLike[str]) -> None:
    """Check that the sound file at `path` still has the stamp `recorded`, as `stamping.check`."""
    stamping.check(recorded, path, SOUND)


class SoundFileReader:
    """The `SourceReader` over soundfile: a decode verifies only the content chunks it reads."""

    def decode(self, source: Path, stamp: SourceStamp, first: int, count: int) -> numpy.ndarray:
        """Return `(channels, count)` float32 samples from frame `first`, after checking the file still has `stamp`.

        Only the chunks the decoder reads are hashed (`stamping.verified`).

        Raises:
            StaleSource: as `stamping.verified`.
        """
        with stamping.verified(source, stamp, SOUND) as (f, _):
            f.seek(first)
            samples = f.read(count, dtype="float32", always_2d=True)
        decoded: numpy.ndarray = samples.T
        return decoded


READER = SoundFileReader()
"""The process's sound-file reader; pass it to `RegularGroup.read` for a source group."""


def source_group(
    channels: tuple[ChannelInfo, ...],
    sampling_rate: float,
    path: str | os.PathLike[str],
    recorded: SourceStamp | None = None,
) -> RegularGroup:
    """Return a regular group read from the sound file at `path`, stamping it, or checking `recorded` against it.

    Raises:
        StaleSource: if `recorded` is given and the file differs from it.
        ValueError: if the file's header does not match `channels` and `sampling_rate`.
    """
    if recorded is None:
        recorded = stamp(path, channels=channels)
    else:
        check(recorded, path)
    return RegularGroup(channels=channels, sampling_rate=sampling_rate, source=Path(path), source_stamp=recorded)


def open_audio(path: str | os.PathLike[str]) -> Audio:
    """Open a sound file lazily: its bytes are hashed once and its header read; no sample is decoded.

    Its identity is its content identity, and the recording's clock is named by its identity. Its
    samples are read by `group.read(..., reader=READER)`.

    Raises:
        StaleSource: if the file changed while it was read.
        UndecodableSource: if the file is not a sound file.
    """
    taken = stamp(path)
    return Audio.from_group(source_group(taken.channels, taken.sampling_rate, path, taken))
