"""A model made for certain languages: who is refused, what the result notes, and what a user is told."""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from packaged_stub_fixture import _on_stub, _this_interpreter
from senselab._api import languages
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

TASK = "text.classify"
OWN = "cardiffnlp/sentimiento@" + "c" * 40
"""A model of a user's own, which is not in the catalogue."""


@pytest.fixture(autouse=True)
def classify_on_its_stub(tmp_path: Path) -> Iterator[None]:
    """`text.classify` runs its stub in this process, and still names and records the model it is given."""
    [declared] = REGISTRY.backends(TASK)
    module = _on_stub(declared, [])
    vars(module).update(state_bytes=lambda state: 0)  # noqa: ARG005 - the worker's own signature
    fields = {name: getattr(declared, name) for name in BackendSpec.model_fields}
    on_cpu = {"devices": ("cpu",), "precision": {"cpu": "float32"}, "worker": module.__name__}
    registry = Registry()
    registry.add_task(REGISTRY.spec(TASK))
    registry.add_backend(BackendSpec(**{**fields, **on_cpu}))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    languages._SAID.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, module.__name__, module)
        patch.delenv("HF_HUB_OFFLINE", raising=False)
        patch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
        allowed = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset({OWN.split("@", 1)[0]})))
        with served(tmp_path / "pool") as (pool, _), sl.use(pool=pool, execution=pool.profile, config=allowed):
            yield
    use_packaged(previous)


def _spoken(language: str | None) -> Transcript:
    return Transcript(segments=(TranscriptNode(text="estoy muy contento"),), language=language)


def _note(text: object, **given: Any) -> tuple[str, tuple[str, ...]] | None:  # noqa: ANN401 - settings of the task
    found = sl.text.classify(text, **given).language  # type: ignore[arg-type]
    return None if found is None else (found.language_from, found.languages)


@pytest.mark.contract
@pytest.mark.parametrize("text", ["I am glad", _spoken(None), _spoken("und")], ids=["str", "unnamed", "undetermined"])
def test_a_text_of_no_known_language_is_noted_as_read_as_english(text: object) -> None:
    """The packaged model is for English, so that is what was assumed; naming English leaves no note."""
    assert _note(text) == ("assumed", ("en",))
    assert _note(text, language="en") is None


@pytest.mark.contract
def test_the_language_of_a_transcript_is_used() -> None:
    """English needs no note, and another language is refused with the model, its languages and what to do."""
    assert _note(_spoken("en")) is None
    with pytest.raises(ApiError, match=r"roberta-base-sentiment-latest' is for language en, not 'es'; give another"):
        sl.text.classify(_spoken("es"))
    assert _note(_spoken("cy"), language="en") is None, "the caller corrects a wrongly detected language"


@pytest.mark.contract
def test_a_language_given_is_refused_before_anything_runs() -> None:
    """The plan names the model."""
    with pytest.raises(ApiError, match=r"roberta-base-sentiment-latest' is for language en, not 'es'"):
        sl.text.classify("estoy muy contento", language="es")


@pytest.mark.contract
@pytest.mark.parametrize(
    ("text", "language", "noted"),
    [("estoy contento", "es", "es"), (_spoken("es"), None, "es"), ("estoy contento", None, "und")],
    ids=["given", "transcript", "unknown"],
)
def test_a_model_of_ones_own_is_never_refused(
    text: object, language: str | None, noted: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The result and the log say that its languages are not known, whatever the text is in."""
    assert _note(text, language=language, model=OWN) == ("not-stated", (noted,))
    [said] = [r.getMessage() for r in caplog.records if "languages are not known to senselab" in r.getMessage()]
    assert "a call of text.classify" in said


@pytest.mark.contract
def test_the_language_is_in_the_key_of_a_result() -> None:
    """Results in two languages are two results: the text alone is not the key."""
    entries = [sl.text.classify(t, model=OWN).entry for t in (_spoken(None), _spoken("es"), _spoken("fr"))]
    assert len(set(entries)) == 3


@pytest.mark.contract
def test_the_models_made_for_english_say_so() -> None:
    """A model whose card names English alone, of a task that is told a language, states it."""
    named = {e.id for e in CATALOGUE.entries if e.languages == ("en",)}
    assert named == {
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "j-hartmann/emotion-english-distilroberta-base",
        "maai-kyoto/vap_en_kyoto",
        "nvidia/canary-qwen-2.5b",
        "drivendata/pasketti-word",
        "drivendata/pasketti-phonetic",
    }


@pytest.mark.contract
def test_every_task_told_a_language_reads_a_model_that_states_its_own_or_its_backends() -> None:
    """No packaged model of a task with `language` leaves open what it takes, but those that detect it."""
    tasks = {t.name for t in REGISTRY.tasks() if "language" in t.params.model_fields}
    listed = {b.name for t in tasks for b in REGISTRY.backends(t) if "language" in b.supports}
    open_ = {e.id for e in CATALOGUE.entries if tasks & {*e.tasks} and not e.languages and not listed & {*e.backends}}
    assert open_ == {"openai/whisper-large-v3-turbo", "nyralabs/CrisperWhisper2.0_turbo"}
