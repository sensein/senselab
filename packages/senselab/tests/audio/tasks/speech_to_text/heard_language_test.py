"""One language of a recording from what is detected in its windows, and the record of those detections."""

import importlib

import pytest
from senselab.audio.tasks.speech_to_text.heard_language import (
    Heard,
    Window,
    detections,
    heard,
    whisper_code,
    window_starts,
)
from senselab.audio.tasks.speech_to_text.settings import SETTINGS
from tiny_whisper_fixture import tiny_whisper

LEAST = SETTINGS["min_language_probability"]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("windows", "found"),
    [
        ([("fr", LEAST)], Heard("fr", (("fr", LEAST),))),
        ([("fr", 0.98), ("en", 0.4), ("fr", 0.99)], Heard("fr", (("fr", 0.99),))),
        ([("fr", 0.99), ("en", 0.95), ("fr", 0.9)], Heard("und", (("fr", 0.99), ("en", 0.95)))),
        ([("cy", 0.25)], Heard("und", (("cy", 0.25),))),
        ([("nn", 0.30), ("en", 0.28)], Heard("und", (("nn", 0.30), ("en", 0.28)))),
        ([("fr", 0.99), *[("en", 0.35)] * 3], Heard("fr", (("fr", 0.99),))),
        ([("en", 0.7)] * 5 + [("cy", 0.81)], Heard("und", (("en", 0.7), ("cy", 0.81)))),
    ],
    ids=[
        "one",
        "a-pause-does-not-count",
        "two-languages",
        "one-unsure",
        "two-unsure",
        "one-sure-among-pauses",
        "sure-against-the-sum",
    ],
)
def test_a_language_is_named_when_a_sure_window_has_the_likeliest_and_none_another(
    windows: list[Window], found: Heard
) -> None:
    """Otherwise it could not be told, and all that was detected is kept, the likeliest first: it is decoded in that."""
    assert heard(windows, LEAST) == found


@pytest.mark.logic
def test_the_note_of_a_detection_holds_the_probabilities() -> None:
    """Each language has its greatest probability."""
    found = heard([("en", 0.7), ("en", 0.6), ("cy", 0.81)], LEAST)
    assert found is not None and found.note("b") == {
        "backend": "b",
        "language_from": "detected",
        "languages": ["en", "cy"],
        "probabilities": [0.7, 0.81],
    }


@pytest.mark.logic
def test_no_window_is_no_language() -> None:
    """Nothing was detected, so nothing is said."""
    assert heard([], LEAST) is None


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


@pytest.mark.logic
def test_whisper_is_given_its_own_code_for_javanese() -> None:
    """It knows `jw`, where ISO 639 has `jv`; every other code is the same."""
    assert [whisper_code(code) for code in ("jv", "en", None)] == ["jw", "en", None]
