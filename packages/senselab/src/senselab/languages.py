"""What a step does about the language of the text it is given; imports nothing but the standard library and the worker.

A transcript holds its language when somebody gave it or a model detected it, and none when nobody said.
"""

from collections.abc import Collection, Mapping
from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.notes import language

ENGLISH = "en"
UNDETERMINED = "und"
"""The code of a transcript in more than one language, or in one that could not be told."""
IN_A_PIPELINE = "a packaged pipeline has it as `pipelines.<name>.language` of its run config, for the whole run"
WRONGLY_DETECTED = "give `language=` to the speech recognition if it was detected wrongly"
ASSUMED = "assumed"
DETECTED = "detected"
NOT_STATED = "not-stated"
"""The note on an item read by a model whose languages are not known."""


def language_of(transcript: Any) -> str | None:  # noqa: ANN401 - a wire form or a kernel value
    """Return the language of `transcript`, None when it names none."""
    found = transcript.get("language") if isinstance(transcript, Mapping) else getattr(transcript, "language", None)
    return None if found is None else str(found)


def assumed_english(backend: str) -> dict[str, Any]:
    """Return the note that `backend` took an item for English because its language is not known."""
    return language(backend, ASSUMED, [ENGLISH])


def english_only(backend: str, known: str | None, what: str, instead: str) -> list[dict[str, Any]]:
    """Return the notes of an item whose language is `known`, read by `backend` with `what`, which is for English.

    There is a note when the language is not known. `instead` says what to do for another language.

    Raises:
        ContentFault: the item is in another language.
    """
    if known == ENGLISH:
        return []
    if known is None or known == UNDETERMINED:
        return [assumed_english(backend)]
    raise ContentFault(
        f"{what} is for English, and the transcript is in language {known!r}; {instead}, or {WRONGLY_DETECTED}"
    )


def spoken(backend: str, given: str | None, transcript: Any, takes: Collection[str]) -> tuple[str, str | None]:  # noqa: ANN401 - as above
    """Return the language `backend` aligns `transcript` in, and the one that is known: None when English is assumed.

    It is the language `given` to the call, else the transcript's, else English.

    Raises:
        ContentFault: the transcript is in another language than `given`, in one that could not be told, or in one that
            is not among those the backend `takes`.
    """
    held = language_of(transcript)
    if given is not None and held not in (None, UNDETERMINED, given):
        raise ContentFault(
            f"{backend} was given language={given!r}, and the transcript is in language {held!r}; leave `language` "
            "out here, or give it to the speech recognition too"
        )
    known = given or held
    if known == UNDETERMINED:
        raise ContentFault(
            f"{backend} aligns one language, and this recording's could not be told: the speech recognition was not "
            f"sure of one, or heard more than one; give `language=` ({IN_A_PIPELINE}), or cut the recording where the "
            "language changes"
        )
    if known is not None and known not in takes:
        raise ContentFault(
            f"{backend} takes language {sorted(takes)}, and the transcript is in {known!r}; use another aligner, or "
            f"{WRONGLY_DETECTED} ({IN_A_PIPELINE})"
        )
    return known or ENGLISH, known
