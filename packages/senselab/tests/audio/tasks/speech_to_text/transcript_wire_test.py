"""The `transcript@3` wire form shared by the speech-to-text workers."""

import pytest
from senselab.audio.tasks.speech_to_text.transcript_wire import doc, node


@pytest.mark.logic
def test_node_omits_the_new_scores_when_none() -> None:
    """A node without the scores writes exactly as it did before: no new keys."""
    assert node("hi", None, None, []) == {"text": "hi", "span": None, "confidence": None, "children": []}


@pytest.mark.logic
def test_node_writes_the_scores_when_present() -> None:
    """A node with a score writes it; the other score stays out when it is None."""
    assert node("hi", None, 0.5, [], no_speech_prob=0.02) == {
        "text": "hi",
        "span": None,
        "confidence": 0.5,
        "children": [],
        "no_speech_prob": 0.02,
    }
    assert node("hi", None, None, [], token_entropy=0.8)["token_entropy"] == 0.8


@pytest.mark.logic
def test_doc_bumps_the_format_only_for_a_scored_node() -> None:
    """Unscored transcripts are `@3.0`/`@3.1`; a scored node makes `@3.2`, with or without a language."""
    plain = doc([node("hi", None, None, [])], extent=None, step_ns=None)
    assert plain["format"] == "transcript@3.0"
    named = doc([node("hi", None, None, [])], extent=None, step_ns=None, language="en")
    assert named["format"] == "transcript@3.1"
    scored = doc([node("hi", None, None, [], no_speech_prob=0.02)], extent=None, step_ns=None)
    assert scored["format"] == "transcript@3.2"
    assert doc([node("hi", None, None, [], token_entropy=0.8)], extent=None, step_ns=None, language="en")["format"] == (
        "transcript@3.2"
    )
