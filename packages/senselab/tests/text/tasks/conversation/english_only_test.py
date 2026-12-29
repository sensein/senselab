"""The steps whose packaged words or rules are for English, on transcripts of known and unknown language."""

from types import ModuleType
from typing import Any

import pytest
from conversation_fixture import said, words
from senselab.metrics.tasks import asr_agreement, wer
from senselab.metrics.tasks._agreement import AsrAgreementParams
from senselab.text.tasks.conversation import (
    dialogue_acts_rules,
    dialogue_acts_vllm,
    disfluencies,
    turn_markers,
    turns,
)
from senselab.text.tasks.conversation.lexicon import PACKAGED
from senselab.text.tasks.conversation.settings import CONTENT
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.faults import ContentFault

LINES = (("A", 0.0, 2.0, "yes we did um that"), ("B", 2.0, 4.0, "well thank you"))
STEPS = [
    pytest.param(turns, {"lexicon": {"backchannel": ["oui"]}}, "backchannel", id="turns"),
    pytest.param(turn_markers, {"lexicon": {n: ["oui"] for n in turn_markers.READS}}, "stopwords", id="turn_markers"),
    pytest.param(disfluencies, {"lexicon": {n: ["euh"] for n in disfluencies.READS}}, "fillers_um", id="disfluencies"),
    pytest.param(dialogue_acts_vllm, {"lexicon": {n: ["le"] for n in CONTENT}}, "stopwords", id="dialogue_acts-vllm"),
    pytest.param(dialogue_acts_rules, None, "vllm", id="dialogue_acts-rules"),
]
"""A worker, the params that make it fit for another language, and a word of its refusal."""


def _result(worker: ModuleType, inputs: dict[str, Any], **params: Any) -> dict[str, Any]:  # noqa: ANN401
    state = worker.load({"stub": True}) if worker is dialogue_acts_vllm else None
    wired = {p: None if value is None else wire_form(value, READER) for p, value in inputs.items()}
    [result] = worker.handle(state, [{"id": "a", "inputs": wired}], {"backend_params": {}, **params})
    assert isinstance(result, dict)
    return result


def _spoken(worker: ModuleType, language: str | None) -> dict[str, Any]:
    if worker is turns:
        transcript, speakers = words(*LINES)
        inputs: dict[str, Any] = {"transcript": transcript, "speakers": speakers}
    else:
        inputs = said(*LINES)
    return {**inputs, "transcript": Transcript(**{**dict(_fields(inputs["transcript"])), "language": language})}


def _fields(transcript: Transcript) -> dict[str, Any]:
    return {name: getattr(transcript, name) for name in ("segments", "extent", "time_step_ns")}


def _assumed(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in result.get("notes", []) if n.get("language_from") == "assumed"]


@pytest.mark.logic
@pytest.mark.parametrize(("worker", "fit", "names"), STEPS)
def test_a_conversation_step_notes_an_unknown_language_and_refuses_another(
    worker: ModuleType, fit: dict[str, Any] | None, names: str
) -> None:
    """English passes, the unknown is noted, French is refused with the way out, and the way out is one."""
    assert _assumed(_result(worker, _spoken(worker, "en"))) == []
    [note] = _assumed(_result(worker, _spoken(worker, None)))
    assert note["languages"] == ["en"]
    refused = _result(worker, _spoken(worker, "fr"))
    assert isinstance(refused["error"], ContentFault)
    assert "is for English" in str(refused["error"]) and names in str(refused["error"])
    if fit is not None:
        fitted = _result(worker, _spoken(worker, "fr"), **fit)
        assert "outputs" in fitted and _assumed(fitted) == []


@pytest.mark.logic
def test_the_named_lists_are_lists_of_the_lexicon() -> None:
    """A list a refusal names can be given in `lexicon`."""
    assert {*turn_markers.READS, *disfluencies.READS, *CONTENT, "backchannel"} <= set(PACKAGED)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("reference", "hypothesis", "outcome"),
    [
        ("en", "fr", "scored"),
        (None, "en", "scored"),
        (None, None, "noted"),
        (None, "fr", "noted"),
        ("fr", "fr", "refused"),
    ],
)
def test_the_references_language_decides_whether_the_english_normalizer_fits(
    reference: str | None, hypothesis: str | None, outcome: str
) -> None:
    """A wrongly detected hypothesis still counts as an error; `normalise="none"` scores any language."""
    segments = (TranscriptNode(text="yes we did"),)
    inputs = {
        "reference": Transcript(segments=segments, language=reference),
        "hypothesis": Transcript(segments=segments, language=hypothesis),
    }
    result = _result(wer, inputs)
    assert ("refused" if "error" in result else "noted" if _assumed(result) else "scored") == outcome
    plain = _result(wer, inputs, normalise="none")
    assert "outputs" in plain and "notes" not in plain


@pytest.mark.logic
def test_the_agreement_of_two_recognizers_with_the_packaged_filler_words_is_for_english() -> None:
    """Other filler words, or none, fit another language."""
    [transcript, _] = words(*LINES)

    def result(primary: str | None, secondary: str | None, **params: Any) -> dict[str, Any]:  # noqa: ANN401
        fields = _fields(transcript)
        inputs = {
            "primary": Transcript(**fields, language=primary),
            "secondary": Transcript(**fields, language=secondary),
            "spans": None,
        }
        return _result(asr_agreement, inputs, **params)

    assert "notes" not in result("en", "en") and "notes" not in result("en", None)
    assert len(_assumed(result(None, None))) == 1
    assert len(_assumed(result("en", "cy"))) == 1 and len(_assumed(result("cy", "en"))) == 1
    for named in (("fr", "fr"), ("fr", None), ("und", "fr")):
        refusal = str(result(*named)["error"])
        assert "filler_words" in refusal and "`language=`" in refusal
    assert AsrAgreementParams().filler_words
    fitted = result("fr", "fr", filler_words=[])
    assert "outputs" in fitted and "notes" not in fitted
