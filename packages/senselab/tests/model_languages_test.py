"""A model made for certain languages: who is refused, what the result notes, and what a user is told."""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from packaged_stub_fixture import _on_stub, _this_interpreter
from senselab._api import languages
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Registry
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.runtime import model_languages
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records, on_devices
from senselab_worker.faults import ContentFault

import senselab as sl

TASK = "text.classify"
OWN = "cardiffnlp/sentimiento@" + "c" * 40
"""A model of a user's own, which is not in the catalogue."""


@pytest.fixture(autouse=True)
def classify_on_its_stub(tmp_path: Path) -> Iterator[ModuleType]:
    """`text.classify` runs its stub in this process, and still names and records the model it is given."""
    [declared] = REGISTRY.backends(TASK)
    module = _on_stub(declared, [])
    vars(module).update(state_bytes=lambda state: 0)  # noqa: ARG005 - the worker's own signature
    registry = Registry()
    registry.add_task(REGISTRY.spec(TASK))
    registry.add_backend(on_devices(declared, ("cpu",), precision={"cpu": "float32"}, worker=module.__name__))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    languages._SAID.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, module.__name__, module)
        patch.delenv("HF_HUB_OFFLINE", raising=False)
        patch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
        allowed = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset({OWN.split("@", 1)[0]})))
        with served(tmp_path / "pool") as (pool, _), sl.use(pool=pool, execution=pool.profile, config=allowed):
            yield module
    use_packaged(previous)


def _spoken(language: str | None) -> Transcript:
    return Transcript(segments=(TranscriptNode(text="estoy muy contento"),), language=language)


def _notes(text: object, **given: Any) -> list[tuple[str, tuple[str, ...]]]:  # noqa: ANN401 - settings of the task
    return [(n.language_from, n.languages) for n in sl.text.classify(text, **given).language]  # type: ignore[arg-type]


@pytest.mark.contract
@pytest.mark.parametrize("text", ["I am glad", _spoken(None), _spoken("und")], ids=["str", "unnamed", "undetermined"])
def test_a_text_of_no_known_language_is_noted_as_read_as_english(text: object) -> None:
    """The packaged model is for English, so that is what was assumed; naming English leaves no note."""
    assert _notes(text) == [("assumed", ("en",))]
    assert _notes(text, language="en") == []


@pytest.mark.contract
def test_the_language_of_a_transcript_is_used() -> None:
    """English needs no note, and another language is refused with the model, its languages and what to do."""
    assert _notes(_spoken("en")) == []
    with pytest.raises(
        ApiError,
        match=r"roberta-base-sentiment-latest' is for language en, not 'es'; give another model, or, .* to the speech",
    ):
        sl.text.classify(_spoken("es"))
    assert _notes(_spoken("cy"), language="en") == [], "the caller corrects a wrongly detected language"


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
    assert _notes(text, language=language, model=OWN) == [("not-stated", (noted,))]
    [said] = [r.getMessage() for r in caplog.records if "languages are not known to senselab" in r.getMessage()]
    assert "a call of text.classify" in said


@pytest.mark.contract
@pytest.mark.parametrize("given", ["EN", "en-US", "en_GB", "English", "eng"])
def test_a_language_is_one_however_it_is_given(given: str) -> None:
    """A model for English takes each, and the results have one key."""
    entry = sl.text.classify("I am glad", language="en").entry
    assert sl.text.classify("I am glad", language=given).entry == entry


@pytest.mark.contract
def test_a_word_that_is_no_language_is_refused_with_what_to_give() -> None:
    """The setting is refused by itself, whatever the model."""
    with pytest.raises(ApiError, match="'Klingon' is no language senselab knows; give its ISO 639 code, such as 'en'"):
        sl.text.classify("I am glad", language="Klingon", model=OWN)


def _detected(*languages: str) -> LanguageNote:
    return LanguageNote(backend="b", language_from="detected", languages=languages)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("model", "given", "added"),
    [
        ("drivendata/pasketti-word", (_detected("es"),), [("assumed", ["en"])]),
        ("drivendata/pasketti-word", (_detected("en"),), []),
        ("drivendata/pasketti-word", (LanguageNote(backend="b", language_from="assumed", languages=("en",)),), []),
        (None, (_detected("es"),), [("not-stated", ["es"])]),
        (None, (), [("not-stated", ["und"])]),
        ("openai/whisper-large-v3-turbo", (_detected("es"),), []),
    ],
    ids=["heard-another", "heard-its-own", "said-already", "own-model", "own-model-silent", "many-languages"],
)
def test_a_note_of_the_worker_does_not_hide_what_is_known_of_the_model(
    model: str | None, given: tuple[LanguageNote, ...], added: list[tuple[str, list[str]]]
) -> None:
    """The worker says what it heard, and the runtime what the model is for."""
    entry = None if model is None else CATALOGUE.entry(model)
    params = REGISTRY.spec("audio.speech_to_text").params()
    call = SimpleNamespace(model="m", params=params)
    found = model_languages.language_notes(call, "b", None, entry, given)  # type: ignore[arg-type]
    assert [(n["language_from"], n["languages"]) for n in found] == added


@pytest.mark.contract
def test_a_result_holds_the_note_of_its_worker_and_that_of_the_runtime(
    classify_on_its_stub: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that hears Spanish says so, and the model is still one whose languages are not known."""
    handle = classify_on_its_stub.handle

    def hearing(*args: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - the worker's own signature
        return [{**r, "notes": [_detected("es").model_dump(mode="json")]} for r in handle(*args)]

    monkeypatch.setattr(classify_on_its_stub, "handle", hearing)
    assert _notes("estoy contento", model=OWN) == [("detected", ("es",)), ("not-stated", ("es",))]


@pytest.mark.contract
def test_the_advice_for_a_transcript_in_another_language_works() -> None:
    """`audio.align` refuses `language=` against the transcript, so the refusal does not advise it there."""
    aligner = CATALOGUE.entry("drivendata/pasketti-phonetic")
    params = REGISTRY.spec("audio.align").params()
    with pytest.raises(ContentFault, match="give another model, or, .*to the speech recognition that made it"):
        model_languages.known_language(params, [_spoken("es")], aligner)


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
        "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes",
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "drivendata/pasketti-phonetic",
        "drivendata/pasketti-word",
        "https://github.com/explosion/spacy-models/releases/download/"
        "en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl",
        "ibm-granite/granite-embedding-small-english-r2",
        "j-hartmann/emotion-english-distilroberta-base",
        "maai-kyoto/vap_en_kyoto",
        "nvidia/canary-qwen-2.5b",
        "nvidia/gliner-PII",
        "sentence-transformers/all-MiniLM-L6-v2",
    }


@pytest.mark.contract
def test_every_task_told_a_language_reads_a_model_that_states_its_own_or_its_backends() -> None:
    """No packaged model of a task with `language` leaves open what it takes, but those that detect it."""
    tasks = {t.name for t in REGISTRY.tasks() if "language" in t.params.model_fields}
    listed = {b.name for t in tasks for b in REGISTRY.backends(t) if "language" in b.supports}
    open_ = {e.id for e in CATALOGUE.entries if tasks & {*e.tasks} and not e.languages and not listed & {*e.backends}}
    assert open_ == {"openai/whisper-large-v3-turbo", "nyralabs/CrisperWhisper2.0_turbo"}
