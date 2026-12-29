"""`write_audios`: the sounds a run gave, written to a folder."""

import logging
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from senselab_core.kernel.dataset import Record
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.execution.results import Group, Output, ResultSet
from senselab_core.runtime.pcm import Bits, OutOfRange
from senselab_core.runtime.sound_files import (
    AudioWriteReport,
    Writing,
    flac_holds,
    is_sound,
    prepared,
    sound_of,
    written,
)

logger = logging.getLogger("senselab")

Of = Record | Group | None
"""What gave a value; None for one made once for the run."""
Sound = tuple[str, str, object]
"""A sound: its output, its file name without suffix, and its value."""


def _sounds(value: object, name: str) -> Iterator[tuple[str, object]]:
    """Yield each sound of `value`, itself one or a list of them, with its file name; its place in a list ends it."""
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _sounds(item, f"{name}_{i}")
    elif is_sound(value):
        yield name, value


def _given(results: ResultSet, outputs: Sequence[str] | None) -> Iterator[tuple[Of, list[Sound] | None]]:
    """Yield the sounds of `outputs`, or of all, of each record, each group and the run; None for one that failed."""
    for of, given in results.unkept():
        if not isinstance(given, Output):
            yield of, None
            continue
        start = "" if of is None else f"{of.id if isinstance(of, Record) else of.value}_"
        yield (
            of,
            [
                (output, name, sound)
                for output, value in given.outputs.items()
                if outputs is None or output in outputs
                for name, sound in _sounds(value, f"{start}{output}")
            ],
        )


def _path(folder: Path, name: str, sound: Audio, *, wav_if_needed: bool) -> Path:
    """Return the file of `folder` for `sound`; `name` may name folders below it.

    Raises:
        ValueError: `name` leaves the folder.
    """
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts:
        raise ValueError(f"{name!r} does not stay in the folder; write this sound with `write_audio`")
    wav = wav_if_needed and not flac_holds(int(sound.sampling_rate), len(sound.channels))
    return folder.joinpath(*parts[:-1], f"{parts[-1]}{'.wav' if wav else '.flac'}")


def _require_apart(paths: Sequence[Path]) -> None:
    """Refuse two of `paths` that are one on a disk that ignores case or Unicode forms, or one inside the other."""
    taken: set[str] = set()
    for path in paths:
        if (key := _key(path)) in taken:
            raise ValueError(f"two sounds would be written to {str(path)!r}; write them with `write_audio`")
        taken.add(key)
    for path in paths:
        if inside := next((p for p in path.parents if _key(p) in taken), None):
            raise ValueError(f"{str(inside)!r} would be a file and a folder; write these sounds with `write_audio`")


def _key(path: Path) -> str:
    return unicodedata.normalize("NFC", str(path)).casefold()


def _checked(
    results: ResultSet, outputs: Sequence[str] | None, folder: Path, how: Mapping[str, Any], *, wav_if_needed: bool
) -> dict[Path, tuple[str, Writing]]:
    """Return the identity of each sound and how it is to be written, by path, after every check of `write_audios`.

    `how` is as `prepared` takes it.
    """
    writings: dict[Path, tuple[str, Writing]] = {}
    paths: list[Path] = []
    gave: set[str] = set()
    with_sound: set[str] = set()
    failed, silent = 0, Counter[str]()
    for of, found in _given(results, outputs):
        kind = of.key if isinstance(of, Group) else "" if of is None else "record"
        if found is None:
            failed += 1
        elif not found:
            silent[kind] += of is not None
        for output, name, value in found or ():
            gave.add(output)
            with_sound.add(kind)
            sound = sound_of(value)
            path = _path(folder, name, sound, wav_if_needed=wav_if_needed)
            paths.append(path)
            writings[path] = sound.identity, prepared(sound, path, **how)
    if lacking := [o for o in outputs or () if o not in gave]:
        raise ValueError(f"the run gave no sound as {lacking}; it gave some as {sorted(gave)}")
    if not gave:
        raise ValueError("the run gave no sound: see results.failures")
    _require_apart(paths)
    if without := failed + sum(silent[kind] for kind in with_sound):
        logger.warning(
            "%d records or groups gave no sound and have no file: see results.failures and results.left_out", without
        )
    return writings


def write_audios(  # noqa: PLR0913 - what to write, then how
    results: ResultSet,
    folder: str | Path,
    outputs: Sequence[str] | None = None,
    *,
    out_of_range: OutOfRange = "raise",
    replace: bool = False,
    wav_if_needed: bool = False,
    bits: Bits | None = None,
) -> list[AudioWriteReport]:
    """Write the sounds of a run to `folder`, a file each as `write_audio` writes it, and return their reports.

    `outputs` names the outputs to write; without it, all that are sound. A file is named `<record>_<output>.flac`, by
    the group's value for an output of a group and by the output alone for one made once for the run; `_<place>`
    follows for each sound of a list. A record's id that is a path, as `Dataset.files` gives, keeps its folders. All
    sounds are checked first: when one is refused, nothing is written. With `wav_if_needed`, a sound FLAC cannot hold
    is written as WAV, not refused. `bits` is as `write_audio` takes it. A record that failed has no file, and a warning
    counts those. The sounds are read one at a time, once to check them and once to write them, and not kept.

    Raises:
        FileExistsError: a file is there already and `replace` is False.
        ValueError: there is no such sound, two would have one name, or `write_audio` refuses one.
        OSError: as `write_audio`, or a sound that was checked could not be read again; all others are written.
    """
    how = {"out_of_range": out_of_range, "replace": replace, "bits": bits}
    writings = _checked(results, outputs, Path(folder), how, wav_if_needed=wav_if_needed)
    reports: list[AudioWriteReport] = []
    for name, value in ((name, value) for _, found in _given(results, outputs) for _, name, value in found or ()):
        sound = sound_of(value)
        path = _path(Path(folder), name, sound, wav_if_needed=wav_if_needed)
        identity, writing = writings.get(path, (None, None))
        if writing is None or sound.identity != identity:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        reports.append(written(sound, writing))
        del writings[path]
    if writings:
        gone = [str(path) for path in writings]
        raise OSError(
            f"the sounds of {gone} could not be read again and have no file; {len(reports)} others are written"
        )
    return reports
