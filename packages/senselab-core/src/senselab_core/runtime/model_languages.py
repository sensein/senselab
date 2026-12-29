"""What is said of the language of an item a model reads, and the refusal of one the model is not for.

It applies to a task with the param `language`. The languages of a model are its catalogue entry's; a model of an entry
that states none takes those of its backend, and those of a model without an entry are not known.
"""

from collections.abc import Iterable, Sequence

from pydantic import BaseModel
from senselab_worker.faults import ContentFault
from senselab_worker.notes import language as note

from senselab_core.kernel.languages import UNDETERMINED
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.runtime.keys import Call

PARAM = "language"


def refusal(entry: CatalogueEntry | None, language: str | None) -> str | None:
    """Return why the model of `entry` is not given something in `language`; None when it takes it or says nothing."""
    if entry is None or not entry.languages or language in (None, UNDETERMINED, *entry.languages):
        return None
    return f"model {entry.id!r} is for language {', '.join(entry.languages)}, not {language!r}; give another model"


def known_language(params: BaseModel, values: Iterable[object], entry: CatalogueEntry | None) -> str | None:
    """Return the language of an item: the one `params` name, else that of the transcript among its input `values`.

    It is None for a task without the param `language`, and when nobody said.

    Raises:
        ContentFault: the model of `entry` is for other languages (`refusal`).
    """
    if PARAM not in type(params).model_fields:
        return None
    held = (v.language for v in values if isinstance(v, Transcript))
    known: str | None = getattr(params, PARAM) or next(held, None)
    if why := refusal(entry, known):
        raise ContentFault(
            f"{why}, or, if the transcript's language was detected wrongly, give the right one as `{PARAM}=` to the "
            "speech recognition that made it"
        )
    return known


def language_notes(
    call: Call, backend: str, known: str | None, entry: CatalogueEntry | None, given: Sequence[LanguageNote]
) -> list[dict[str, object]]:
    """Return what the notes `given` by the worker of an item in the language `known` do not say.

    A model for one language took the item for that when its language is not known and none it is for was detected. A
    model without an `entry` read it in a language nobody can check.
    """
    if call.model is None or PARAM not in type(call.params).model_fields:
        return []
    if entry is None:
        detected = next((n.languages for n in given if n.language_from == "detected"), (UNDETERMINED,))
        return [note(backend, "not-stated", [known] if known else detected)]
    told = any(n.language_from == "assumed" or n.languages == entry.languages for n in given)
    if len(entry.languages) == 1 and known in (None, UNDETERMINED) and not told:
        return [note(backend, "assumed", entry.languages)]
    return []
