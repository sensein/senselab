"""Readers of the laryngograph-referenced pitch corpora, straight from their archives.

`items(name, root)` yields one `Item` per recording: speaker, sex, the microphone audio, the laryngograph audio and the
reference track at its nominal frame times.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy
import soundfile

PTDB_ARCHIVE = "SPEECH_DATA_ZIPPED.zip"
KEELE_ARCHIVE = "KEELE.zip"
REF_HOP_S = 0.01
"""Both references are sampled every 10 ms (PTDB-TUG report section 6; Keele README)."""


@dataclass(frozen=True)
class Item:
    """One recording and its reference."""

    key: str
    speaker: str
    sex: str
    read_audio: Callable[[], tuple[numpy.ndarray, int]]
    read_lx: Callable[[], tuple[numpy.ndarray, int]]
    ref_f0: numpy.ndarray
    """Hz; 0 is unvoiced, NaN is excluded from every metric."""

    @property
    def ref_times(self) -> numpy.ndarray:
        """Nominal reference frame times in seconds."""
        return numpy.arange(self.ref_f0.size) * REF_HOP_S


def _wav(archive: Path, member: str) -> Callable[[], tuple[numpy.ndarray, int]]:
    def read() -> tuple[numpy.ndarray, int]:
        with zipfile.ZipFile(archive) as z:
            data, rate = soundfile.read(io.BytesIO(z.read(member)), dtype="float32", always_2d=True)
        return data[:, 0], int(rate)

    return read


def ptdb(root: Path) -> Iterator[Item]:
    """PTDB-TUG: microphone, laryngograph and RAPT reference (column 1 of `.f0`) per utterance."""
    archive = root / PTDB_ARCHIVE
    pattern = re.compile(r"(?:^|/)(MIC|LAR|REF)/([FM]\d\d)/(?:mic|lar|ref)_([FM]\d\d)_(\w+)\.(wav|f0)$")
    found: dict[tuple[str, str], dict[str, str]] = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            m = pattern.search(name)
            if m:
                found.setdefault((m.group(3), m.group(4)), {})[m.group(1)] = name
        for (speaker, utt), members in sorted(found.items()):
            if set(members) != {"MIC", "LAR", "REF"}:
                continue
            table = numpy.loadtxt(io.StringIO(z.read(members["REF"]).decode()), ndmin=2)
            yield Item(
                key=f"{speaker}_{utt}",
                speaker=speaker,
                sex=speaker[0],
                read_audio=_wav(archive, members["MIC"]),
                read_lx=_wav(archive, members["LAR"]),
                ref_f0=numpy.where(table[:, 0] > 0, table[:, 0], 0.0),
            )


def keele(root: Path) -> Iterator[Item]:
    """Keele, as packaged on Zenodo record 3920591: `signal.wav`, `laryngograph.wav` and `pitch.npy` per speaker.

    Negative reference values (corrupted laryngograph, or laryngograph without speech) are excluded.
    """
    archive = root / KEELE_ARCHIVE
    with zipfile.ZipFile(archive) as z:
        speakers = sorted({m.group(1) for n in z.namelist() if (m := re.search(r"KEELE/([fm]\dnw\d+)/pitch\.npy$", n))})
        for speaker in speakers:
            table = numpy.load(io.BytesIO(z.read(f"KEELE/{speaker}/pitch.npy")))
            f0 = numpy.asarray(table["pitch"], dtype=numpy.float64)
            yield Item(
                key=speaker,
                speaker=speaker[:2].upper(),
                sex=speaker[0].upper(),
                read_audio=_wav(archive, f"KEELE/{speaker}/signal.wav"),
                read_lx=_wav(archive, f"KEELE/{speaker}/laryngograph.wav"),
                ref_f0=numpy.where(f0 < 0, numpy.nan, f0),
            )


READERS: dict[str, Callable[[Path], Iterator[Item]]] = {"ptdb": ptdb, "keele": keele}


def items(name: str, root: Path) -> list[Item]:
    """Return every recording of dataset `name` under `root`."""
    return list(READERS[name](root))
