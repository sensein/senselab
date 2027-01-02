"""What an English-only step does about the language of a transcript."""

import importlib
from collections.abc import Callable
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import mms, qwen_aligner
from senselab.audio.tasks.speech_to_text import canary_qwen, qwen_asr
from senselab.audio.tasks.speech_to_text.heard_language import whisper_code
from senselab.languages import english_only, language_of
from senselab_core.kernel.declare import REGISTRY, BackendSpec, UnsupportedParams
from senselab_core.kernel.languages import language_code
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_worker.faults import ContentFault

import senselab as sl


@pytest.mark.logic
def test_english_passes_the_unknown_is_noted_and_another_language_is_refused() -> None:
    """The refusal names the language and says how to go on."""
    note = {"backend": "b", "language_from": "assumed", "languages": ["en"]}
    assert english_only("b", "en", "the list", "give another") == []
    assert english_only("b", None, "the list", "give another") == [note]
    assert english_only("b", "und", "the list", "give another") == [note]
    with pytest.raises(ContentFault, match="in language 'fr'; give another, or give `language=` to the speech recog"):
        english_only("b", "fr", "the list", "give another")


@pytest.mark.logic
@pytest.mark.parametrize("language", [None, "fr"])
def test_the_language_is_read_from_a_value_and_from_its_wire_form(language: str | None) -> None:
    """Workers read wire forms and transforms read values."""
    value: Any = Transcript(segments=(), language=language)
    assert language_of(value) == language_of(wire_form(value)) == language


@pytest.mark.logic
def test_a_three_letter_code_is_held_as_the_two_letter_one() -> None:
    """`eng` is English to every later step; a language without a two-letter code keeps its own, and `und` stays."""
    held = {code: Transcript(segments=(), language=code).language for code in ("eng", "ger", "deu", "en", "yue", "und")}
    assert held == {"eng": "en", "ger": "de", "deu": "de", "en": "en", "yue": "yue", "und": "und"}
    for name in ("audio.speech_to_text", "audio.align", "audio.turn_taking", "text.classify"):
        params = REGISTRY.spec(name).params
        assert [params(language=x).language for x in ("eng", "English", "en-US", None)] == ["en", "en", "en", None]  # type: ignore[call-arg, attr-defined]


TAKES_LANGUAGE = [b for name in ("audio.speech_to_text", "audio.align") for b in REGISTRY.backends(name)]


@pytest.mark.logic
def test_every_task_with_a_language_is_covered_below() -> None:
    """A new task with a `language` param joins the next test or the runtime's notes, unless the caller must give it."""
    noted_by_the_runtime = {"audio.turn_taking", "text.classify"}
    required = {"text.syntax"}
    assert all(REGISTRY.spec(name).params.model_fields["language"].is_required() for name in required)
    assert {b.task for b in TAKES_LANGUAGE} | noted_by_the_runtime | required == {
        spec.name for spec in REGISTRY.tasks() if "language" in spec.params.model_fields
    }


@pytest.mark.contract
@pytest.mark.parametrize("backend", TAKES_LANGUAGE, ids=lambda b: b.name)
def test_a_call_that_names_no_language_says_which_was_used(backend: BackendSpec) -> None:
    """The model's detection is in the transcript and a note; where English is assumed only the note says so."""
    worker = importlib.import_module(backend.worker)
    state = worker.load({"stub": True, "device": "cpu"})
    audio = Audio.from_array(numpy.sin(numpy.arange(32000) / 7.0).astype(numpy.float32)[None], 16000)
    inputs = {"audio": wire_form(audio), "transcript": wire_form(Transcript(segments=(TranscriptNode(text="a b"),)))}
    timestamps = {"timestamps": "none"} if backend.task == "audio.speech_to_text" else {}
    [plain] = worker.handle(state, [{"id": "a", "inputs": inputs}], {"language": None, **timestamps})
    [note] = [n for n in plain["notes"] if "language_from" in n]
    assert (note["backend"], note["languages"]) == (backend.name, ["en"])
    assert (note["language_from"] == "detected") == (language_of(plain["outputs"]["transcript"]) == "en")
    [named] = worker.handle(state, [{"id": "a", "inputs": inputs}], {"language": "en", **timestamps})
    assert language_of(named["outputs"]["transcript"]) == "en" and "notes" not in named


@pytest.mark.contract
@pytest.mark.parametrize(
    ("task", "channels"),
    [
        (lambda code: sl.audio.TurnTaking(language=code), 2),
        (lambda code: sl.audio.SpeechToText(str(CATALOGUE.entry("drivendata/pasketti-word").ref), language=code), 1),
    ],
    ids=["turn-taking", "pasketti-word"],
)
def test_an_audio_model_for_english_refuses_another_language_in_the_plan(
    task: Callable[[str], Any], channels: int
) -> None:
    """The backend takes the language, or does not say what it takes; the model is what is for English."""
    sound = Audio.from_array(numpy.zeros((channels, 16000), dtype=numpy.float32), 16000)
    records = sl.Dataset.from_mapping({"a": {"audio": sound}})
    assert sl.plan(task("en"), records).hash
    with pytest.raises(UnsupportedParams, match="is for language en, not 'fr'; give another model"):
        sl.plan(task("fr"), records)


@pytest.mark.contract
def test_every_name_and_code_a_packaged_recognizer_or_aligner_has_for_a_language_is_taken() -> None:
    """Each is held as the code the tool has for that language."""
    whisper = pytest.importorskip("transformers.models.whisper.tokenization_whisper")
    names = {**whisper.TO_LANGUAGE_CODE, **{code: code for code in whisper.LANGUAGES}}
    assert {given: whisper_code(language_code(given)) for given in names} == names
    qwen = {**qwen_asr.CODES, **{name: code for code, name in qwen_aligner.LANGUAGES.items()}}
    assert {given: language_code(given) for given in qwen} == qwen
    codes = {*qwen_asr.CODES.values(), *mms.LANGUAGES, *(c for c in canary_qwen.LANGUAGES if c is not None)}
    assert {code: language_code(code) for code in codes} == {code: code for code in codes}
