"""The `presidio` backend of `text.pii_spans`: the entity types of 1.x, windows, and positions."""

from types import SimpleNamespace
from typing import Any

import pytest
from senselab._api.information import ABOUT
from senselab.text.tasks.pii_spans import presidio as worker
from senselab.text.tasks.pii_spans import presidio_backend  # noqa: F401 - declares the backend
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault, InfrastructureFault

import senselab as sl

PROFILE = packaged_profile().model_dump(mode="json")
NAMES = [c["name"] for c in PROFILE["categories"]]
PARAMS: dict[str, Any] = {"profile": PROFILE, "family": None, "backend_params": {}}


def _item(content: str) -> dict[str, Any]:
    return {"id": "a", "inputs": {"text": PlainText(content=content).model_dump()}}


class _Analyzer:
    """A stand-in for Presidio's analyzer: it marks each occurrence of `marks` in what it is asked."""

    def __init__(self, marks: dict[str, tuple[str, float]]) -> None:
        self.marks = marks
        self.asked: list[dict[str, Any]] = []

    def analyze(self, **asked: Any) -> list[SimpleNamespace]:  # noqa: ANN401
        self.asked.append(asked)
        found = []
        for words, (entity, score) in self.marks.items():
            at = asked["text"].find(words)
            while at >= 0:
                found.append(SimpleNamespace(entity_type=entity, start=at, end=at + len(words), score=score))
                at = asked["text"].find(words, at + 1)
        return found


def _presidio(marks: dict[str, tuple[str, float]]) -> worker.Presidio:
    presidio = object.__new__(worker.Presidio)
    presidio.analyzer = _Analyzer(marks)
    return presidio


def _spans(result: dict[str, Any]) -> TextSpans:
    spans = from_wire_form(result["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    return spans


def _marked(result: dict[str, Any], text: str) -> list[tuple[str, str]]:
    spans = _spans(result)
    assert spans.label is not None
    return [(text[s:e], label) for s, e, label in zip(spans.start.tolist(), spans.end.tolist(), spans.label.tolist())]


@pytest.mark.logic
def test_the_entity_types_and_score_floor_are_those_of_1x() -> None:
    """The analyzer is asked the 15 types of 1.x at 0.4, and each has a category of the profile."""
    presidio = _presidio({})
    presidio.scan("some words", NAMES)
    [asked] = presidio.analyzer.asked
    assert (asked["language"], asked["score_threshold"]) == ("en", 0.4)
    assert sorted(asked["entities"]) == sorted(
        "PERSON EMAIL_ADDRESS PHONE_NUMBER US_SSN CREDIT_CARD IP_ADDRESS LOCATION DATE_TIME NRP MEDICAL_LICENSE "
        "US_DRIVER_LICENSE US_BANK_NUMBER US_PASSPORT IBAN_CODE CRYPTO".split()
    )
    assert set(worker.ENTITY_MAP.values()) == {"PERSON", "LOCATION", "DATE_TIME", "CONTACT", "ID", "OTHER"}


@pytest.mark.logic
def test_positions_are_characters_of_the_text_after_accents_emoji_and_line_breaks() -> None:
    """A span's start and end index the text as given, and two overlapping types become one span."""
    text = "Zoë café 😀👩‍👩‍👧\r\n\n\tJosé Núñez at ada@example.com"
    marks = {
        "José Núñez": ("PERSON", 0.85),
        "ada@example.com": ("EMAIL_ADDRESS", 1.0),
        "ada": ("PERSON", 0.85),
    }
    result = worker.handle(worker.State(_presidio(marks)), [_item(text)], PARAMS)[0]
    assert _marked(result, text) == [("José Núñez", "PERSON"), ("ada@example.com", "CONTACT")]
    assert result["notes"][0]["counts"]["two_categories"] == 1


@pytest.mark.logic
def test_windows_cover_a_long_text_and_give_absolute_offsets() -> None:
    """Every character is in a window, windows overlap, and a text under the limit is one window."""
    assert list(worker.windows("Jane Doe")) == [("Jane Doe", 0)]
    for text in (" ".join(f"w{i}" for i in range(400)), "x" * 1000, "ab\n" * 300):
        cut = list(worker.windows(text, size=100, overlap=20))
        assert all(len(window) <= 100 and text[at : at + len(window)] == window for window, at in cut)
        assert cut[0][1] == 0 and cut[-1][1] + len(cut[-1][0]) == len(text)
        for (window, at), (_, after) in zip(cut, cut[1:]):
            assert at < after <= at + len(window) - 20


@pytest.mark.logic
def test_a_name_past_the_first_window_and_one_across_a_cut_are_each_marked_once() -> None:
    """A text over the window size is read whole, and a span two windows see is kept once."""
    filler = "w " * (worker.WINDOW_CHARACTERS // 2 - 300)
    text = f"{filler}Maria Lindqvist {'v ' * worker.WINDOW_CHARACTERS}and Omar Haddad"
    presidio = _presidio({"Maria Lindqvist": ("PERSON", 0.85), "Omar Haddad": ("PERSON", 0.85)})
    found = presidio.scan(text, NAMES)
    assert [text[start:end] for start, end, _, _ in found] == ["Maria Lindqvist", "Omar Haddad"]
    assert len(presidio.analyzer.asked) > 2


@pytest.mark.logic
def test_the_categories_not_looked_for_are_named_and_a_blank_text_has_no_span() -> None:
    """An item's note names them; a text with no word is not analyzed."""
    presidio = _presidio({})
    [result] = worker.handle(worker.State(presidio), [_item(" \n")], PARAMS)
    assert _marked(result, " \n") == [] and presidio.analyzer.asked == []
    [noted] = worker.handle(worker.State(presidio), [_item("some words")], PARAMS)
    assert noted["notes"] == [
        {"backend": "presidio", "counts": {"ORGANIZATION_not_looked_for": 1, "CONDITION_not_looked_for": 1}}
    ]


@pytest.mark.logic
def test_an_error_is_the_items_fault_and_quotes_no_text() -> None:
    """An analyzer error says its type alone, and a type not asked for fails the item."""
    failing = _presidio({})

    def fail(**asked: Any) -> list[SimpleNamespace]:  # noqa: ANN401
        raise RuntimeError(asked["text"])

    failing.analyzer.analyze = fail
    [result] = worker.handle(worker.State(failing), [_item("ada@example.com")], PARAMS)
    assert isinstance(result["error"], InfrastructureFault) and "ada@example.com" not in str(result["error"])
    with pytest.raises(ContentFault, match="not asked for"):
        _presidio({"ada": ("ORGANIZATION", 0.9)}).scan("ada", NAMES)


@pytest.mark.logic
def test_load_takes_a_stub_or_a_url_pinned_by_its_sha256() -> None:
    """The stub marks digit runs; a hub commit, unknown keys and an empty init are refused."""
    text = "call 555 0142"
    [result] = worker.handle(worker.load({"stub": True, "device": "cpu"}), [_item(text)], PARAMS)
    assert _marked(result, text) == [("555", "ID"), ("0142", "ID")]
    hub = {"model": {"source": "hf", "id": "o/m", "identity": "0" * 40}, "dtype": "float32"}
    for init in (hub, {"stub": True, "bogus": 1}, {}):
        with pytest.raises(ValueError):
            worker.load(init)


@pytest.mark.logic
def test_the_backend_is_isolated_on_the_cpu_and_the_page_says_what_it_does_not_find() -> None:
    """It runs in its own env with its worker placed, and the page states its coverage."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "presidio")
    assert (spec.models, spec.devices, spec.env.kind, spec.env.name) == (
        (worker.MODEL_ID,),
        ("cpu",),
        "isolated",
        "presidio",
    )
    assert spec.worker in spec.worker_sources
    assert worker.MODEL_ID in sl.text.pii_spans.models.SpacyEnglishLarge
    about = ABOUT["text.pii_spans"]
    assert "en_core_web_lg" in about.backends["presidio"]
    assert "The `presidio` backend finds no organizations or health conditions" in " ".join(about.limits)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=name) for name, c in contract_cases(REGISTRY) if name.startswith("presidio::")],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The presidio backend satisfies the generated contract on its stub."""
    case()
