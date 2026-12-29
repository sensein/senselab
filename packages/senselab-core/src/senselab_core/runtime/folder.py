"""The files dataset: the sound or video files of a folder, a pattern or a list, one record each."""

import glob
import logging
import os
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Final, Literal

from senselab_core.kernel.dataset import (
    CONTAINER_SOUND,
    Dataset,
    FileInput,
    IgnoredReason,
    Record,
    StoredInput,
)
from senselab_core.kernel.signals import UndecodableSource
from senselab_core.runtime.audio_io import SOUND
from senselab_core.runtime.datasets import NoRecordings, RecordSet

logger = logging.getLogger("senselab")

Kind = Literal["audio", "video"]
"""What to take, and the name of each record's one input."""

TakeSound = Callable[[Dataset], Mapping[str, StoredInput | str]]
"""Takes the sound out of the `video` of each record: where it is stored, by record id, or why the file gave none."""

SUFFIXES: Final[dict[Kind, frozenset[str]]] = {
    "audio": frozenset(
        ".3ga .aac .aif .aifc .aiff .amr .au .caf .flac .m4a .m4b .mka .mp3 .oga .ogg .opus .wav .weba .wma".split()
    ),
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

_BARE: Final = (b"\xff\xf1", b"\xff\xf9", b"#!AMR")
"""How bare AAC and AMR begin: sound no container holds and soundfile does not open."""


def is_container(head: bytes) -> bool:
    """Return whether a file that begins with `head` is a container of video, which may hold sound alone."""
    if head[4:8] in _ATOMS and (head[4:8] in (b"mdat", b"moov") or head[:1] == b"\0"):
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
            head = file.read(_HEAD)
            container = is_container(head)
            if kind == "video":
                return None if container else "unreadable" if named else "other-kind"
            file.seek(0)
            with SOUND.open(file):
                return None
    except UndecodableSource:
        return "other-kind" if not named else CONTAINER_SOUND if container or head.startswith(_BARE) else "unreadable"
    except OSError:
        return "unreadable"


def holds_contained_sound(path: Path) -> bool:
    """Return whether the file at `path` is sound that soundfile does not open and `multimodal.demux` may, as M4A is."""
    return _refused(path, "audio") == CONTAINER_SOUND


def _matches(parts: Sequence[str], pattern: Sequence[str], *, below: bool = False) -> bool:
    """Return whether the path `parts` matches `pattern`, or with `below` whether a path below it can."""
    if not parts:
        return bool(pattern) if below else set(pattern) <= {"**"}
    if not pattern:
        return False
    first, *rest = pattern
    if first == "**":
        return _matches(parts, rest, below=below) or _matches(parts[1:], pattern, below=below)
    return fnmatch(parts[0], first) and _matches(parts[1:], rest, below=below)


def _walk(root: Path, pattern: Sequence[str], ignored: dict[IgnoredReason, list[str]]) -> Iterator[Path]:
    """Yield the files under `root` that match `pattern`, less hidden ones.

    A linked folder is not entered; it is counted in `ignored`, as is a folder that cannot be read.
    """

    def unreadable(error: OSError) -> None:
        ignored.setdefault("unreadable", []).append(Path(error.filename).relative_to(root).as_posix())

    for directory, folders, names in os.walk(root, onerror=unreadable):
        here = Path(directory)
        parts = here.relative_to(root).parts
        folders[:] = [f for f in folders if not f.startswith(".") and _matches((*parts, f), pattern, below=True)]
        for linked in (here / f for f in folders if (here / f).is_symlink()):
            ignored.setdefault("linked-folder", []).append(linked.relative_to(root).as_posix())
        yield from (here / n for n in names if not n.startswith(".") and _matches((*parts, n), pattern))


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
            return given, list(_walk(given, ["**"], ignored))
        fixed = next(p for p in given.parents if not glob.has_magic(str(p)))
        if not given.exists() and glob.has_magic(str(given)) and fixed.is_dir():
            return fixed, list(_walk(fixed, given.relative_to(fixed).parts, ignored))
        where = [given]
    files = sorted({Path(os.path.abspath(Path(p).expanduser())) for p in where})
    if missing := [str(p) for p in files if not p.is_file()]:
        raise FileNotFoundError(f"not found: {', '.join(missing)}. Give a folder, a pattern or a list of files")
    return Path(os.path.commonpath([p.parent for p in files])) if files else Path.cwd(), files


def _said(taken: int, kind: Kind, ignored: dict[IgnoredReason, list[str]], faults: Iterable[str]) -> str:
    """Return the counts of the files taken and left out, by reason and suffix; an unknown suffix is `other`.

    `faults` says why each file whose sound was not taken out of its container gave none.
    """
    total = taken + sum(map(len, ignored.values()))
    known = frozenset().union(*SUFFIXES.values())
    parts = []
    for reason, paths in sorted(ignored.items()):
        found = Counter(suffix if (suffix := Path(p).suffix.lower()) in known else "other" for p in paths)
        parts.append(f"{len(paths)} {reason} ({', '.join(f'{s} {n}' for s, n in sorted(found.items()))})")
    said = f"{taken} {kind} files of {total}" + (f"; left out {', '.join(parts)}" if parts else "")
    said += "".join(f"; {count} gave no sound: {why}" for why, count in sorted(Counter(faults).items()))
    videos = any(Path(p).suffix.lower() in SUFFIXES["video"] for p in ignored.get("other-kind", ()))
    return (
        f'{said}; a video file may hold sound alone, which kind="video" takes' if videos and kind == "audio" else said
    )


def _record(path: str, name: str) -> Record:
    """Return the record of the file at `path`, its one input named `name`."""
    return Record(id=unicodedata.normalize("NFC", path), inputs={name: FileInput(path=path)})


def _taken_out(
    paths: Sequence[str], root: Path, demux: TakeSound, ignored: dict[IgnoredReason, list[str]]
) -> tuple[list[Record], list[str]]:
    """Return a record for the sound of each file of `paths` under `root`, and why each other one gave none.

    A file that gave none is added to `ignored` as `unreadable`.
    """
    videos = [_record(path, "video") for path in paths]
    sounds, records, faults = demux(RecordSet(videos, root)), [], []
    for path, video in zip(paths, videos, strict=True):
        if isinstance(sound := sounds[video.id], str):
            faults.append(sound)
            ignored.setdefault("unreadable", []).append(path)
        else:
            records.append(Record(id=video.id, inputs={"audio": sound}))
    return records, faults


def file_dataset(
    where: str | Path | Iterable[str | Path], *, kind: Kind = "audio", demux: TakeSound | None = None
) -> Dataset:
    """Return the sound files, or with `kind="video"` the videos, of `where`, one record each.

    `where` is a folder, read at all levels, a pattern or a list of files. A record's id is the file's path below the
    folder, the fixed part of the pattern or the folder the listed files share, and its one input is named `kind`.
    With `demux`, sound in a container is a record too, whose input is the stored sound `demux` gives; a file it has a
    reason for instead is `unreadable`, and the message says the reason. Every other file is in `ignored`.

    Raises:
        NoRecordings: if no file is of `kind`.
        FileNotFoundError: if `where`, or a file of the list, is not there.
        ValueError: if `kind` is neither `"audio"` nor `"video"`, or videos are to be taken with `demux`.
    """
    if kind not in SUFFIXES:
        raise ValueError(f"kind is {' or '.join(map(repr, SUFFIXES))}, not {kind!r}")
    if demux is not None and kind != "audio":
        raise ValueError(f"demux takes the sound out of sound files in containers, and kind is {kind!r}")
    ignored: dict[IgnoredReason, list[str]] = {}
    root, files = _listed(where, ignored)
    if not files and not ignored:
        raise NoRecordings(f"no files in {root} for {where}")
    records, contained = [], []
    for path in files:
        relative = path.relative_to(root).as_posix()
        reason = _refused(path, kind)
        if reason is None:
            records.append(_record(relative, kind))
        elif reason == CONTAINER_SOUND and demux is not None:
            contained.append(relative)
        else:
            ignored.setdefault(reason, []).append(relative)
    faults: list[str] = []
    if demux is not None and contained:
        sounds, faults = _taken_out(contained, root, demux, ignored)
        records += sounds
    said = _said(len(records), kind, ignored, faults)
    if not records:
        ways = {
            "audio": "demux=True takes the sound out of M4A; kind='video' takes videos",
            "video": "kind='audio' takes sound files",
        }
        raise NoRecordings(f"no {kind} in {root}: took {said}. {ways[kind]}")
    logger.log(logging.WARNING if ignored else logging.INFO, "took %s", said)
    return RecordSet(records, root, {reason: tuple(sorted(paths)) for reason, paths in sorted(ignored.items())})
