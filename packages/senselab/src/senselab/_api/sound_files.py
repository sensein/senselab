"""`write_audios`: the sounds a run gave, written to a folder."""

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

from senselab_core.kernel.signals import Audio
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.pcm import OutOfRange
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


def _sounds(value: object, name: str) -> Iterator[tuple[str, object]]:
    """Yield each sound of `value`, itself one or a list of them, with its file name; its place in a list ends it."""
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _sounds(item, f"{name}_{i}")
    elif is_sound(value):
        yield name, value


def _given(results: ResultSet, outputs: Sequence[str] | None) -> tuple[list[tuple[str, str, object]], int]:
    """Return each sound of `outputs`, or of all, as (output, file name, value), and how many records gave none.

    A group counts as a record. Records are counted when others gave sound, and groups when others of their key did.
    """
    scopes = [
        [(f"{record.id}_", given) for record, given in results],
        *([(f"{group.value}_", given) for group, given in held] for held in results.groups.values()),
        *([("", given)] for given in results.shared.values()),
    ]
    found, without = [], 0
    for scope in scopes:
        gave = [
            [
                (output, name, sound)
                for output, value in (given.outputs.items() if isinstance(given, Output) else ())
                if outputs is None or output in outputs
                for name, sound in _sounds(value, f"{start}{output}")
            ]
            for start, given in scope
        ]
        without += gave.count([]) if any(gave) else 0
        found += [one for sounds in gave for one in sounds]
    return found, without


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


def write_audios(  # noqa: PLR0913 - what to write, then how
    results: ResultSet,
    folder: str | Path,
    outputs: Sequence[str] | None = None,
    *,
    out_of_range: OutOfRange = "raise",
    replace: bool = False,
    wav_if_needed: bool = False,
) -> list[AudioWriteReport]:
    """Write the sounds of a run to `folder`, a file each as `write_audio` writes it, and return their reports.

    `outputs` names the outputs to write; without it, all that are sound. A file is named `<record>_<output>.flac`, by
    the group's value for an output of a group and by the output alone for one made once for the run; `_<place>`
    follows for each sound of a list. A record's id that is a path, as `Dataset.files` gives, keeps its folders. All
    sounds are checked first: when one is refused, nothing is written. With `wav_if_needed`, a sound FLAC cannot hold
    is written as WAV, not refused. A record that failed has no file, and a warning counts those.

    Raises:
        FileExistsError: a file is there already and `replace` is False.
        ValueError: there is no such sound, two would have one name, or `write_audio` refuses one.
    """
    found, without = _given(results, outputs)
    gave = {output for output, _, _ in found}
    if lacking := [o for o in outputs or () if o not in gave]:
        raise ValueError(f"the run gave no sound as {lacking}; it gave some as {sorted(gave)}")
    if not found:
        raise ValueError("the run gave no sound: see results.failures")
    writings: dict[str, Writing] = {}
    for _, name, value in found:
        sound = sound_of(value)
        path = _path(Path(folder), name, sound, wav_if_needed=wav_if_needed)
        if (key := str(path).casefold()) in writings:
            raise ValueError(f"two sounds would be written to {str(path)!r}; write them with `write_audio`")
        writings[key] = prepared(sound, path, out_of_range=out_of_range, replace=replace)
    if without:
        logger.warning(
            "%d records or groups gave no sound and have no file: see results.failures and results.left_out", without
        )
    reports = []
    for (_, _, value), writing in zip(found, writings.values(), strict=True):
        writing.path.parent.mkdir(parents=True, exist_ok=True)
        reports.append(written(sound_of(value), writing))
    return reports
