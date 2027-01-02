"""Training data is shown beside the license of the weights, in one set of words, and refuses no model."""

import logging
import re

import numpy
import pytest
from pipeline_fixture import recording, stand_in
from senselab._api.packaged import CATALOGUE
from senselab.reference._catalog import task_entry
from senselab.reference._render import linked, models_page
from senselab.reference._site import task_page
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.licenses import license_class
from senselab_core.runtime.training_data import WORDS, training_text

import senselab as sl

__all__ = ["stand_in"]

FOUR = {
    "open": ("audio.embeddings", "ECAPA"),
    "restricted": ("audio.enhance", "SepFormer"),
    "partly": ("audio.align", "MMS"),
    "unknown": ("audio.speech_to_text", "WhisperLargeV3Turbo"),
}


def _without(catalogue: Catalogue) -> list[str]:
    return [e.id for e in catalogue.entries if e.training_data is None]


@pytest.mark.contract
def test_each_packaged_model_says_what_it_was_trained_on() -> None:
    """An entry without `training_data` fails here; the word alone is enough when nothing is known."""
    assert _without(CATALOGUE) == []
    first, *rest = CATALOGUE.entries
    bare = CATALOGUE.model_copy(update={"entries": (first.model_copy(update={"training_data": None}), *rest)})
    assert _without(bare) == [first.id]


@pytest.mark.logic
def test_restricted_data_alone_refuses_no_model_and_the_license_still_does() -> None:
    """Of the models with restricted data, those with a free license run and the others are refused."""
    kinds = {
        e.name: license_class(e.license) for e in CATALOGUE.entries if e.training_data and e.training_data.restricted
    }
    for name in ("SepFormer", "Wav2Vec2Emotion", "OdysseyWavLM", "RTMW", "SFace", "YuNet", "EmotiEffLib"):
        assert kinds[name] is None, name
    assert kinds["SortformerV1"] == kinds["PyFeat"] == kinds["VTC2"] == "non-commercial"
    assert kinds["SAM3"] == kinds["Brouhaha"] == kinds["RetinaFace"] == "unknown"


@pytest.mark.contract
@pytest.mark.parametrize("known", FOUR)
def test_each_word_is_in_the_list_the_pages_and_the_description(known: str) -> None:
    """The same text everywhere, with the address of restricted terms as a link on a page."""
    task, name = FOUR[known]
    [entry] = [e for e in CATALOGUE.entries if e.name == name]
    assert entry.training_data is not None and entry.training_data.known == known
    word, text = WORDS[entry.training_data.known], training_text(entry.training_data)
    shown = str(sl.models(task))
    assert re.search(rf"^{name} .* {word} ", shown, re.M) and f"{name}: {text}" in " ".join(shown.split())
    assert re.search(rf"^{re.escape(task)} +{name} .* {word} ", str(sl.models()), re.M)
    [described] = [m for m in sl.describe(task)["models"] if m["name"] == name]
    assert described["training_data"]["known"] == known and described["training_data"]["text"] == text
    for page in (task_page(task_entry(task)), models_page()):
        assert any(f"`{entry.id}" in row and linked(text) in row for row in page.splitlines())


@pytest.mark.contract
def test_the_models_a_tool_loads_by_itself_have_it_too() -> None:
    """In the description and on the page."""
    [companion, *_] = sl.describe("video.face_embeddings")["backends"][0]["companions"]
    text = companion["training_data"]["text"]
    assert text.startswith("restricted: WIDER FACE (") and linked(text) in task_page(
        task_entry("video.face_embeddings")
    )


@pytest.mark.logic
@pytest.mark.usefixtures("stand_in")
def test_the_record_of_a_run_has_the_license_and_the_training_data(tmp_path_factory: pytest.TempPathFactory) -> None:
    """A stand-in runs in place of the model."""
    result = sl.audio.diarize(recording(tmp_path_factory.mktemp("r") / "talk.wav", 1, 16_000))
    [entry] = [e for e in CATALOGUE.entries if e.name == "StreamingSortformerV2"]
    assert result.context.model_terms == {entry.id: f"CC-BY-4.0; training data: {training_text(entry.training_data)}"}


@pytest.mark.contract
def test_a_plan_says_it_once_and_is_not_refused(caplog: pytest.LogCaptureFixture) -> None:
    """One line, for many records and for the models of every step; none when the data is open."""
    audio = Audio.from_array(numpy.zeros((1, 16_000), dtype=numpy.float32), 16_000)
    records = sl.Dataset.from_mapping({str(n): {"audio": audio} for n in range(3)})
    with caplog.at_level(logging.WARNING, logger="senselab"):
        planned = sl.plan(sl.audio.Enhance(sl.audio.enhance.models.SepFormer), records)
    said = [r.getMessage() for r in caplog.records if "training data" in r.getMessage()]
    line = "training data of the models: restricted for speechbrain/sepformer-wham16k-enhancement ("
    assert len(said) == 1 and said[0].startswith(line)
    assert planned.explain().count("training data of the models") == 1 and not planned.refusals
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="senselab"):
        opened = sl.plan(sl.audio.Embeddings(sl.audio.embeddings.models.ECAPA), records)
    assert opened.training_text == "" and "training data" not in caplog.text + opened.explain()
