"""The files dataset: the sound or video files of a folder, a pattern or a list, one record each."""

import glob
import logging
import os
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final, Literal

from senselab_core.kernel.dataset import CONTAINER_SOUND, Dataset, FileInput, IgnoredReason, Record
from senselab_core.kernel.signals import UndecodableSource
from senselab_core.runtime.audio_io import SOUND
from senselab_core.runtime.datasets import NoRecordings, RecordSet

logger = logging.getLogger("senselab")

Kind = Literal["audio", "video"]
"""What to take, and the name of each record's one input."""

SUFFIXES: Final[dict[Kind, frozenset[str]]] = {
    "audio": frozenset(".aac .aif .aifc .aiff .amr .au .caf .flac .m4a .mp3 .oga .ogg .opus .wav .wma".split()),
    "video": frozenset(".3gp .avi .flv .m2ts .m4v .mkv .mov .mp4 .mpeg .mpg .mts .webm .wmv".split()),
}
"""The suffixes, by kind, that make a file whose content is not of that kind `unreadable` rather than `other-kind`."""

_HEAD: Final = 400  # invariant: two packets of an MPEG transport stream, of 188 or 192 bytes
_IMAGES: Final = (b"avif", b"avis", b"heic", b"heix", b"hevc", b"mif1", b"msf1")
"""The brands of photos, which share the container of MP4."""
_ATOMS: Final = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
_MAGIC: Final = (
    b"\x1a\x45\xdf\xa3",  # Matroska, WebM
    b"\x00\x00\x01\xba",  # MPEG program stream
    b"\x00\x00\x01\xb3",  # MPEG video
    b"\x30\x26\xb2\x75",  # ASF: WMV, WMA
    b"FLV\x01",
)


def is_container(head: bytes) -> bool:
    """Return whether a file that begins with `head` is a container of video, which may hold sound alone."""
    if head[4:8] in _ATOMS:
        return head[8:12] not in _IMAGES
    transport = any(head[at : at + 1] == head[at + size : at + size + 1] == b"G" for at, size in ((0, 188), (4, 192)))
    return transport or head.startswith(_MAGIC) or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")


def _refused(path: Path, kind: Kind) -> IgnoredReason | None:
    """Return why the file at `path` is no record of `kind`, or None if it is one."""
    if path.exists() and not path.is_file():
        return "other-kind"
    named = path.suffix.lower() in SUFFIXES[kind]
    try:
        with path.open("rb") as file:
            container = is_container(file.read(_HEAD))
            if kind == "video":
                return None if container else "unreadable" if named else "other-kind"
            file.seek(0)
            with SOUND.open(file):
                return None
    except UndecodableSource:
        return "other-kind" if not named else CONTAINER_SOUND if container else "unreadable"
    except OSError:
        return "unreadable"


def _walk(root: Path, ignored: dict[IgnoredReason, list[str]]) -> Iterator[Path]:
    """Yield the files under `root` less hidden ones; a linked folder is not entered, and is counted in `ignored`."""

    def unreadable(error: OSError) -> None:
        ignored.setdefault("unreadable", []).append(Path(error.filename).relative_to(root).as_posix())

    for directory, folders, names in os.walk(root, onerror=unreadable):
        here = Path(directory)
        folders[:] = [f for f in folders if not f.startswith(".")]
        for linked in (here / f for f in folders if (here / f).is_symlink()):
            ignored.setdefault("linked-folder", []).append(linked.relative_to(root).as_posix())
        yield from (here / name for name in names if not name.startswith("."))


def _listed(
    where: str | Path | Iterable[str | Path], ignored: dict[IgnoredReason, list[str]]
) -> tuple[Path, list[Path]]:
    """Return the folder that ids are relative to and the files of `where`.

    Raises:
        FileNotFoundError: if a path that is no pattern is not there, or one of a list is no file.
    """
    if isinstance(where, str | Path):
        given = Path(os.path.abspath(Path(where).expanduser()))
        if given.is_dir():
            return given, list(_walk(given, ignored))
        if not given.exists() and glob.has_magic(str(given)):
            fixed = next(p for p in given.parents if not glob.has_magic(str(p)))
            return fixed, [p for p in map(Path, glob.glob(str(given), recursive=True)) if not p.is_dir()]
        where = [given]
    files = sorted({Path(os.path.abspath(Path(p).expanduser())) for p in where})
    if missing := [str(p) for p in files if not p.is_file()]:
        raise FileNotFoundError(f"not found: {', '.join(missing)}. Give a folder, a pattern or a list of files")
    return Path(os.path.commonpath([p.parent for p in files])) if files else Path.cwd(), files


def _said(taken: int, kind: Kind, ignored: dict[IgnoredReason, list[str]]) -> str:
    """Return the counts of the files taken and left out, by reason and suffix, without a file name."""
    total = taken + sum(map(len, ignored.values()))
    parts = []
    for reason, paths in sorted(ignored.items()):
        suffixes = Counter(Path(p).suffix.lower() or "no suffix" for p in paths)
        parts.append(f"{len(paths)} {reason} ({', '.join(f'{s} {n}' for s, n in sorted(suffixes.items()))})")
    return f"{taken} {kind} files of {total}" + (f"; left out {', '.join(parts)}" if parts else "")


def file_dataset(where: str | Path | Iterable[str | Path], *, kind: Kind = "audio") -> Dataset:
    """Return the sound files, or with `kind="video"` the videos, of `where`, one record each.

    `where` is a folder, read at all levels, a pattern such as `"recordings/**/*.wav"`, or a list of files. A record's
    id is the file's path below the folder, the fixed part of the pattern or the folder the listed files share, with
    its suffix; its one input is named `kind`. A task or pipeline over the dataset binds it.

    A file is taken for its content, not its suffix: sound is what soundfile opens (WAV, FLAC, MP3, OGG, AIFF), video
    a container that begins as one (MP4, MOV, Matroska, WebM, AVI, MPEG, WMV). A video may turn out to have no picture,
    as a sound recording in M4A has none. Every other file is counted in `ignored`, and a message gives the counts:

    - `other-kind`: neither its content nor its suffix is of `kind`.
    - `unreadable`: it has a suffix of `kind` and cannot be opened as one, or cannot be read at all.
    - `sound-in-container`: sound in M4A or WMA. Take it with `kind="video"`; `multimodal.demux` gives the sound.
    - `linked-folder`: a link to another folder, which is not entered.

    A plan refuses a dataset with files of the last three and names them; `allow_ignored=True` plans without them.
    Hidden files are neither read nor counted.

    Raises:
        NoRecordings: if no file is of `kind`.
        FileNotFoundError: if `where`, or a file of the list, is not there.
        ValueError: if `kind` is neither `"audio"` nor `"video"`.
    """
    if kind not in SUFFIXES:
        raise ValueError(f"kind is {' or '.join(map(repr, SUFFIXES))}, not {kind!r}")
    ignored: dict[IgnoredReason, list[str]] = {}
    root, files = _listed(where, ignored)
    if not files and not ignored:
        raise NoRecordings(f"no files in {root} for {where}")
    records = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        if (reason := _refused(path, kind)) is not None:
            ignored.setdefault(reason, []).append(relative)
        else:
            inputs = {kind: FileInput(path=relative)}
            records.append(Record(id=unicodedata.normalize("NFC", relative), inputs=inputs))
    said = _said(len(records), kind, ignored)
    if not records:
        ways = {
            "audio": "kind='video' takes videos and sound in M4A, and multimodal.demux gives their sound",
            "video": "kind='audio' takes sound files",
        }
        raise NoRecordings(f"no {kind} in {root}: took {said}. {ways[kind]}")
    logger.log(logging.WARNING if ignored else logging.INFO, "took %s", said)
    return RecordSet(records, root, {reason: tuple(sorted(paths)) for reason, paths in sorted(ignored.items())})
