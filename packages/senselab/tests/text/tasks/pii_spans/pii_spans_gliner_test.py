"""The `gliner` backend of `text.pii_spans`: the HIPAA-18 labels, windowing, and re-based positions."""

import re
import warnings
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from senselab._api.information import ABOUT
from senselab.text.tasks.pii_spans import gliner as worker
from senselab.text.tasks.pii_spans import gliner_backend  # noqa: F401 - declares the backend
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


def _found(result: dict[str, Any], text: str) -> list[tuple[str, str, float]]:
    spans = from_wire_form(result["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    assert spans.label is not None and spans.score is not None
    rows = zip(spans.start.tolist(), spans.end.tolist(), spans.label.tolist(), spans.score.tolist())
    return [(text[start:end], label, score) for start, end, label, score in rows]


class _Scanning:
    """A stand-in for the model: it scans a window and returns spans of the whole text it was given."""

    def __init__(self, spans: list[tuple[str, str, float]]) -> None:
        self.spans = spans

    def scan(self, text: str, categories: list[str]) -> list[tuple[int, int, str, float]]:
        return [
            (text.index(words), text.index(words) + len(words), label, score)
            for words, label, score in self.spans
            if label in categories
        ]


@pytest.mark.logic
def test_handle_marks_the_spans_the_model_scans() -> None:
    """The model's spans become `TextSpans` in the profile's categories, in start order."""
    text = "Call ada@example.com or 617-555-0142."
    state = worker.State(_Scanning([("ada@example.com", "CONTACT", 0.95), ("617-555-0142", "CONTACT", 0.9)]))
    assert _found(worker.handle(state, [_item(text)], PARAMS)[0], text) == [
        ("ada@example.com", "CONTACT", 0.95),
        ("617-555-0142", "CONTACT", 0.9),
    ]


@pytest.mark.logic
def test_handle_rejects_backend_params_and_load_rejects_a_ref() -> None:
    """The backend takes no params, and a model loads by commit only."""
    with pytest.raises(ValueError, match="bogus"):
        worker.handle(worker.State(_Scanning([])), [_item("x")], {**PARAMS, "backend_params": {"bogus": 1}})
    with pytest.raises(ValueError, match="40-hex"):
        worker.load(
            {"model": {"source": "hf", "id": worker.MODEL_ID, "identity": "main"}, "device": "cuda", "dtype": "float32"}
        )


@pytest.mark.logic
def test_the_stub_scans_digit_runs_as_id_spans() -> None:
    """The fake stack answers as the other backends do, and a text with no word is not scanned."""
    text = "call 555 0142 now"
    result = worker.handle(worker.load({"stub": True, "device": "cpu"}), [_item(text)], PARAMS)[0]
    assert _found(result, text) == [("555", "ID", 0.5), ("0142", "ID", 0.5)]
    assert _found(worker.handle(worker.load({"stub": True, "device": "cpu"}), [_item("  \n")], PARAMS)[0], "  \n") == []


@pytest.mark.logic
def test_the_labels_are_the_flat_hipaa_18_of_1x() -> None:
    """One label per kind, so labels do not compete with each other, and no label past the 18."""
    assert worker.LABELS == [
        "name",
        "address",
        "date",
        "phone_number",
        "fax_number",
        "email",
        "social_security_number",
        "medical_record_number",
        "health_plan_number",
        "account_number",
        "license_number",
        "vehicle_identifier",
        "device_identifier",
        "url",
        "ip_address",
        "biometric_identifier",
        "photographic_image",
        "unique_identifier",
    ]
    assert worker.THRESHOLD == 0.5
    assert set(worker.LABEL_MAP.values()) == {"PERSON", "LOCATION", "DATE_TIME", "CONTACT", "ID", "OTHER"}
    assert "ORGANIZATION" not in worker.LABEL_MAP.values() and "CONDITION" not in worker.LABEL_MAP.values()


def _split(text: str) -> Iterator[tuple[str, int, int]]:
    """Split as GLiNER's `whitespace` splitter does: words and punctuation marks."""
    for match in re.finditer(r"\w+(?:[-_]\w+)*|\S", text):
        yield match.group(), match.start(), match.end()


def _tokens(text: str) -> list[tuple[int, int]]:
    return [(start, end) for _, start, end in _split(text)]


@pytest.mark.logic
def test_short_text_is_one_window_and_windows_cover_every_token() -> None:
    """A text under the limit is asked whole; a longer one is cut in overlapping windows, with absolute offsets."""
    assert list(worker.chunks("my name is Jane Doe", _tokens("my name is Jane Doe"), 384)) == [
        ("my name is Jane Doe", 0)
    ]
    assert list(worker.chunks(" \n", [], 384)) == []
    text = " ".join(f"w{i}" for i in range(37))
    windows = list(worker.chunks(text, _tokens(text), 5, overlap=2))
    covered: set[str] = set()
    for window_text, offset in windows:
        assert text[offset : offset + len(window_text)] == window_text and len(_tokens(window_text)) <= 5
        covered.update(window_text.split())
    assert len(windows) > 1 and covered == set(text.split())


@pytest.mark.logic
def test_an_overlap_as_wide_as_the_window_still_advances() -> None:
    """The stride is at least one token, so a wide overlap cannot loop forever."""
    text = "one two three"
    assert list(worker.chunks(text, _tokens(text), 2, overlap=5)) == [("one two", 0), ("two three", 4)]


class _FakeModel:
    """A GLiNER stand-in: it reads the first `max_len` tokens of what it is asked, warns, and marks what it read."""

    def __init__(self, marks: dict[str, tuple[str, float]], max_len: int = 384) -> None:
        self.marks = marks
        self.asked: list[tuple[str, list[str], float]] = []
        self.config = SimpleNamespace(max_len=max_len)
        self.data_processor = SimpleNamespace(words_splitter=_split)

    def predict_entities(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
        self.asked.append((text, labels, threshold))
        tokens = _tokens(text)
        if len(tokens) > self.config.max_len:
            warnings.warn(f"Sentence of length {len(tokens)} has been truncated to {self.config.max_len}", stacklevel=2)
            text = text[: tokens[self.config.max_len - 1][1]]
        found = []
        for words, (label, score) in self.marks.items():
            at = text.find(words)
            while at >= 0:
                found.append({"start": at, "end": at + len(words), "label": label, "score": score, "text": words})
                at = text.find(words, at + 1)
        return found


def _gliner(marks: dict[str, tuple[str, float]], max_len: int = 384) -> worker.Gliner:
    gliner = object.__new__(worker.Gliner)
    gliner.model = _FakeModel(marks, max_len)
    return gliner


@pytest.mark.logic
def test_a_long_text_is_read_whole_and_positions_go_back_to_the_whole_text() -> None:
    """Punctuation counts toward the model's limit; a name in the last line and one across a cut are both marked."""
    filler = ", ".join(f"w{i}" for i in range(2500))
    text = f"{filler}\nand Maria Lindqvist"
    words = text.split()
    across = f"{words[191]} {words[192]}"
    gliner = _gliner({"Maria Lindqvist": ("name", 0.9), across: ("name", 0.8)})
    assert gliner.scan(text, NAMES) == [
        (text.index(across), text.index(across) + len(across), "PERSON", 0.8),
        (text.index("Maria"), len(text), "PERSON", 0.9),
    ]
    assert len(gliner.model.asked) > 1 and all(labels == worker.LABELS for _, labels, _ in gliner.model.asked)
    assert all(len(_tokens(window)) <= 384 for window, _, _ in gliner.model.asked)


@pytest.mark.logic
def test_a_cut_by_the_model_is_a_fault() -> None:
    """A window that the model says it cut fails the item; it is never read in part."""
    gliner = _gliner({})
    gliner.model.config = SimpleNamespace(max_len=384)
    gliner.model.predict_entities = lambda *a, **k: warnings.warn(
        "Sentence of length 400 has been truncated to 384", stacklevel=2
    )
    result = worker.handle(worker.State(gliner), [_item("some words")], PARAMS)[0]
    assert "outputs" not in result and isinstance(result["error"], InfrastructureFault)


@pytest.mark.logic
def test_positions_are_characters_of_the_text_after_accents_emoji_and_line_breaks() -> None:
    """A span's start and end index the text as given."""
    text = "Zoë café 😀👩‍👩‍👧\r\n\n\tJosé Núñez"
    result = worker.handle(worker.State(_gliner({"José Núñez": ("name", 0.9)})), [_item(text)], PARAMS)[0]
    spans = from_wire_form(result["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    assert (spans.start.tolist(), spans.end.tolist()) == ([text.index("José")], [len(text)])


@pytest.mark.logic
def test_the_categories_not_looked_for_are_named_and_others_are_refused() -> None:
    """An item's note names them; a profile with a category outside the packaged one's, or none found, is refused."""
    state = worker.load({"stub": True, "device": "cpu"})
    [result] = worker.handle(state, [_item("x")], PARAMS)
    assert result["notes"] == [
        {"backend": "gliner", "counts": {"ORGANIZATION_not_looked_for": 1, "CONDITION_not_looked_for": 1}}
    ]
    for category, reason in (("EMAIL", "cannot find"), ("CONDITION", "finds none")):
        profile = {"categories": [{"name": category, "description": "d"}]}
        with pytest.raises(ValueError, match=reason):
            worker.handle(state, [_item("x")], {**PARAMS, "profile": profile})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("marks", "reason"),
    [
        ({"ada@example.com": ("something", 0.9)}, "not one of the labels"),
        ({"ada@example.com": ("email", "high")}, "not a number"),
    ],
)
def test_an_unreadable_answer_is_a_content_fault(marks: dict[str, tuple[str, float]], reason: str) -> None:
    """A label not asked for, or a score that is not a number, fails the item, quoting no text."""
    with pytest.raises(ContentFault, match=reason):
        _gliner(marks).scan("ada@example.com", NAMES)


@pytest.mark.logic
def test_a_model_error_is_the_items_fault_by_its_type_alone() -> None:
    """An error of the model's code says its type, and no text of the input."""

    class _Raising(_FakeModel):
        def predict_entities(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
            raise RuntimeError("cannot serve ada@example.com")

    gliner = object.__new__(worker.Gliner)
    gliner.model = _Raising({})
    result = worker.handle(worker.State(gliner), [_item("ada@example.com")], PARAMS)[0]
    assert isinstance(result["error"], InfrastructureFault) and "RuntimeError" in str(result["error"])
    assert "ada@example.com" not in str(result["error"])


@pytest.mark.logic
def test_the_backend_is_isolated_on_a_gpu_and_places_every_module_it_imports() -> None:
    """The worker runs in its own `gliner` env, and its sources are listed by full module name."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "gliner")
    assert (spec.version, spec.models, spec.devices) == ("1", (worker.MODEL_ID,), ("cuda", "cpu"))
    assert sl.text.pii_spans.models.GLiNERPII.startswith(f"{worker.MODEL_ID}@")
    assert spec.env.kind == "isolated" and spec.env.name == "gliner"
    assert spec.precision == {"cuda": "float32", "cpu": "float32"} and spec.batch_invariant
    assert set(spec.worker_sources) == {
        "senselab.text.tasks.pii_spans.gliner",
        "senselab.text.tasks.pii_spans.engine",
        "senselab.text.tasks.pii_spans.coverage",
        "senselab.text.tasks.pii_spans.scanning",
        "senselab.item_faults",
    }
    assert spec.worker in spec.worker_sources


@pytest.mark.logic
def test_the_page_says_what_the_backend_does_not_find() -> None:
    """Its coverage is stated on the page."""
    about = ABOUT["text.pii_spans"]
    assert "nvidia/gliner-PII" in about.backends["gliner"]
    assert "The `gliner` backend finds no organizations or health conditions" in " ".join(about.limits)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=name) for name, c in contract_cases(REGISTRY) if name.startswith("gliner::")],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The gliner backend satisfies the generated contract on its stub."""
    case()
