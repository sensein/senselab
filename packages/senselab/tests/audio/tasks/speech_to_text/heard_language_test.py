"""One language of a recording from what is detected in its windows, and the record of those detections."""

import importlib

import pytest
from senselab.audio.tasks.speech_to_text.heard_language import SURE, Heard, Window, detections, heard, window_starts
from tiny_whisper_fixture import tiny_whisper


@pytest.mark.logic
@pytest.mark.parametrize(
    ("windows", "found"),
    [
        ([("fr", 0.99)], Heard("fr", ("fr",), "fr")),
        ([("fr", 0.99), ("en", 0.4), ("fr", 0.98)], Heard("fr", ("fr",), "fr")),
        ([("en", 0.4), ("en", 0.4), ("fr", SURE)], Heard("fr", ("fr",), "fr")),
        ([("fr", 0.99), ("en", 0.95), ("fr", 0.9)], Heard("und", ("fr", "en"), "fr")),
        ([("en", 0.5), ("nl", 0.7), ("en", 0.4)], Heard("en", ("en",), "en")),
    ],
    ids=["one", "a-pause-does-not-count", "mostly-pauses", "two-languages", "none-sure"],
)
def test_the_language_is_the_one_the_sure_windows_agree_on(windows: list[Window], found: Heard) -> None:
    """Windows that disagree make it undetermined; with none sure it is the likeliest over all."""
    assert heard(windows) == found


@pytest.mark.logic
def test_no_window_is_no_language() -> None:
    """Nothing was detected, so nothing is said."""
    assert heard([]) is None


@pytest.mark.logic
@pytest.mark.parametrize(("seconds", "starts"), [(1, [0]), (30, [0]), (31, [0, 20]), (50, [0, 20]), (51, [0, 20, 40])])
def test_the_windows_are_those_of_the_transformers_pipeline(seconds: int, starts: list[int]) -> None:
    """30 s every 20 s, the last one ending with the audio."""
    assert list(window_starts(seconds, 30)) == starts


@pytest.mark.env
def test_detections_record_each_window_and_change_nothing() -> None:
    """On a real Whisper class: the ids are the model's own, each with its share among the languages."""
    model = tiny_whisper(None)
    torch = importlib.import_module("torch")
    features = torch.randn(3, 80, 16, generator=torch.Generator().manual_seed(1))
    plain = model.detect_language(input_features=features)
    with detections(model) as windows:
        ids = model.detect_language(input_features=features)
    assert torch.equal(ids, plain)
    codes = {50259: "en", 50261: "de"}
    assert [code for code, _ in windows] == [codes[i] for i in plain.tolist()]
    assert all(0.5 <= share <= 1 for _, share in windows)
    assert "detect_language" not in vars(model) and not model._forward_hooks


@pytest.mark.logic
def test_a_model_that_cannot_detect_records_nothing() -> None:
    """A model without the method is left as it is."""
    model = object()
    with detections(model) as windows:
        pass
    assert windows == []
