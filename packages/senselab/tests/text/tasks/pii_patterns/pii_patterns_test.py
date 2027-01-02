"""`text.pii_patterns`: spans found by their form, and nothing else."""

import time
import unicodedata
from typing import Any

import pytest
from senselab._api.information import ABOUT
from senselab.text.tasks.pii_patterns import api, patterns_backend  # noqa: F401 - declare the task and backend
from senselab.text.tasks.pii_patterns import patterns as worker
from senselab.text.tasks.pii_spans.coverage import CATEGORIES
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

PARAMS: dict[str, Any] = {"backend_params": {}}


def _item(content: str, wired: bool = True) -> dict[str, Any]:
    text: object = PlainText(content=content).model_dump() if wired else PlainText(content=content)
    return {"id": "a", "inputs": {"text": text}}


def _run(content: str, **params: Any) -> dict[str, Any]:  # noqa: ANN401 - params forwarded to the worker
    worker.load({})
    return worker.handle(None, [_item(content)], {**PARAMS, **params})[0]


def _found(result: dict[str, Any], text: str) -> list[tuple[str, str, float]]:
    spans = from_wire_form(result["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    assert spans.label is not None and spans.score is not None
    rows = zip(spans.start.tolist(), spans.end.tolist(), spans.label.tolist(), spans.score.tolist())
    return [(text[start:end], label, score) for start, end, label, score in rows]


@pytest.mark.logic
def test_patterns_mark_contact_id_date_and_old_age() -> None:
    """Each 1.x pattern keeps its shape and score, under a category of `text.pii_spans`."""
    text = (
        "Mail ada@example.com, call 617-555-0142, visit https://example.com/a, or 192.168.1.10. "
        "SSN 123-45-6789, MRN: 4417829, born 04/05/1971, on 1971-05-04, aged 94."
    )
    assert _found(_run(text), text) == [
        ("ada@example.com", "CONTACT", 0.95),
        ("617-555-0142", "CONTACT", 0.9),
        ("https://example.com/a", "CONTACT", 0.95),
        ("192.168.1.10", "CONTACT", 0.9),
        ("123-45-6789", "ID", 0.95),
        ("4417829", "ID", 0.85),
        ("04/05/1971", "DATE_TIME", 0.9),
        ("1971-05-04", "DATE_TIME", 0.9),
        ("aged 94", "DATE_TIME", 0.9),
    ]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "span"),
    [
        ("I am ninety-four years old.", "ninety-four years old"),
        ("She turned 91.", "turned 91"),
        ("age" + " " * 40 + "94", "age" + " " * 40 + "94"),
        ("He is in his nineties.", "in his nineties"),
        ("A centenarian lives here.", "centenarian"),
        ("My age is 90.", "age is 90"),
        ("Call at 95 y.o. please.", "95 y.o"),
        ("She is 94 years of age.", "94 years of age"),
        ("A man, 94 yrs old.", "94 yrs old"),
        ("A 94 y/o man.", "94 y/o"),
        ("I am 94 and well.", "94"),
        ("I'm ninety-four now.", "ninety-four"),
        ("He is over 95.", "over 95"),
        ("She is in her late nineties.", "in her late nineties"),
    ],
)
def test_ages_over_89_are_marked_in_the_phrasings_on_the_page(text: str, span: str) -> None:
    """Each phrasing that the page lists, over 89."""
    assert [(words, label) for words, label, _ in _found(_run(text), text)] == [(span, "DATE_TIME")]


@pytest.mark.logic
@pytest.mark.parametrize(
    "text",
    [
        "I am 42 years old.",
        "She is forty-two years old.",
        "He turned 89.",
        "Born on 4 May 1971.",
        "Maria Lindqvist lives in Springfield.",
        "The meeting was on Tuesday.",
        "Call 555-0142.",
        "I am 100 percent sure.",
        "She is 98.6 by the thermometer.",
        "I am 42.",
        "I am ninety-nine percent sure.",
    ],
)
def test_no_name_place_month_date_or_age_of_89_or_under_is_marked(text: str) -> None:
    """Only a general form the patterns hold is marked: no names, places, month-name dates or younger ages."""
    assert _found(_run(text), text) == []


@pytest.mark.logic
def test_a_labeled_number_needs_its_label_and_a_value_of_four_characters() -> None:
    """The 1.x label pattern marks the value alone, and only from four characters."""
    assert _found(_run("account number: AB12"), "account number: AB12") == [("AB12", "ID", 0.85)]
    assert _found(_run("account number: AB1"), "account number: AB1") == []
    assert _found(_run("4417829"), "4417829") == []


@pytest.mark.logic
def test_positions_are_characters_of_the_text_after_accents_emoji_and_line_breaks() -> None:
    """Spans index into the whole text, in code points."""
    text = "Zoë café 😀👩‍👩‍👧\r\n\n\tada@example.com"
    spans = from_wire_form(_run(text)["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    assert (spans.start.tolist(), spans.end.tolist()) == ([text.index("ada@")], [len(text)])


@pytest.mark.logic
def test_a_long_text_is_read_whole() -> None:
    """The patterns have no length limit."""
    text = "word " * 20000 + "\nada@example.com"
    assert _found(_run(text), text) == [("ada@example.com", "CONTACT", 0.95)]


@pytest.mark.logic
def test_an_item_that_fails_is_a_fault_and_never_an_empty_list() -> None:
    """An injected failure gives an error and no spans."""
    result = _run("ada@example.com", **{FAULT_KEY: {"fail_items": ["a"]}})
    assert "outputs" not in result and isinstance(result["error"], ContentFault)


@pytest.mark.logic
def test_the_categories_not_looked_for_are_named() -> None:
    """Names are among them, and every category a span may carry is one of `text.pii_spans`."""
    [note] = _run("Maria")["notes"]
    missing = ("PERSON", "LOCATION", "ORGANIZATION", "CONDITION", "OTHER")
    assert note == {"backend": "patterns", "counts": {f"{name}_not_looked_for": 1 for name in missing}}
    assert CATEGORIES == tuple(c.name for c in packaged_profile().categories)
    assert worker.COVERED == set(CATEGORIES) - set(missing)


@pytest.mark.logic
def test_a_labeled_number_may_have_is_after_its_label_and_holds_a_digit() -> None:
    """The word after a label is not taken for the number."""
    for text in ("my account number is 4417829", "medical record number is 4417829", "MRN is: 4417829"):
        assert _found(_run(text), text) == [("4417829", "ID", 0.85)]
    assert _found(_run("your license number was revoked"), "your license number was revoked") == []


@pytest.mark.logic
def test_a_kernel_text_value_is_read_as_a_call_gives_it() -> None:
    """The host worker reads the `PlainText` a call gives, not only its wire form."""
    worker.load({})
    result = worker.handle(None, [_item("ada@example.com", wired=False)], PARAMS)[0]
    assert _found(result, "ada@example.com") == [("ada@example.com", "CONTACT", 0.95)]


@pytest.mark.logic
def test_blank_text_gives_no_spans() -> None:
    """A text with no word has no identifying span."""
    assert _found(_run("  \n"), "  \n") == []


@pytest.mark.logic
def test_the_worker_takes_no_backend_params_and_load_takes_no_unknown_key() -> None:
    """A param or an init key the backend does not take is refused."""
    with pytest.raises(ValueError, match="bogus"):
        _run("x", backend_params={"bogus": 1})
    with pytest.raises(ValueError, match="bogus"):
        worker.load({"bogus": 1})


@pytest.mark.logic
def test_the_backend_is_a_host_backend_with_no_model_and_the_task_has_no_setting() -> None:
    """Patterns run on any computer, in the senselab environment, on a CPU."""
    [spec] = REGISTRY.backends("text.pii_patterns")
    assert (spec.name, spec.version, spec.models, spec.devices) == ("patterns", "1", (), ("cpu",))
    assert spec.env.kind == "host" and spec.batch_invariant and spec.worker == worker.WORKER_MODULE
    assert not REGISTRY.spec("text.pii_patterns").params.model_fields


@pytest.mark.logic
def test_the_page_says_first_what_is_not_found() -> None:
    """The first limit names what is missed and that the task alone does not make a text safe to share."""
    first = ABOUT["text.pii_patterns"].limits[0]
    assert first.startswith("It does not find names, places, organizations, health conditions")
    assert "never enough alone" in first


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY)
        if name.startswith("text.pii_patterns/patterns::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()


@pytest.mark.logic
def test_a_telephone_number_may_have_no_separator_after_its_parenthesis() -> None:
    """A form 1.x did not match."""
    text = "call (617)555-0142"
    assert _found(_run(text), text) == [("(617)555-0142", "CONTACT", 0.9)]


@pytest.mark.logic
@pytest.mark.parametrize("number", ["617) 555-0142", "617)-555-0142", "617\u2011555\u20110142", "+1 617.555.0142"])
def test_a_telephone_number_is_marked_whole_in_forms_that_lose_a_mark(number: str) -> None:
    """An opening parenthesis that is missing, or a hyphen that does not break the line, hides no number."""
    text = f"call {number} today"
    assert _found(_run(text), text) == [(number, "CONTACT", 0.9)]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("account number 4417 8290 1111 was closed", "4417 8290 1111"),
        ("MRN#: 4417829", "4417829"),
        ("MRN 441 782 9 on file", "441 782 9"),
        ("policy number AB 4417-829.", "AB 4417-829"),
        ("MRN:" + " " * 40 + "4417829", "4417829"),
        ("MRN 4417.829", "4417.829"),
        ("account number 4417, 8290 open", "4417, 8290"),
        ("MRN 441\u20117829", "441\u20117829"),
    ],
)
def test_a_labeled_number_is_marked_over_all_its_groups(text: str, number: str) -> None:
    """No group of digits after the label is left in the text."""
    assert _found(_run(text), text) == [(number, "ID", 0.85)]


@pytest.mark.logic
@pytest.mark.parametrize(
    "text", ["o'hara@example.com", "jose\u0301@example.com", "x\u0301@example.com", "a" * 90 + "@example.com"]
)
def test_an_email_name_is_marked_with_its_apostrophe_and_accents(text: str) -> None:
    """No part of the name stays in the text, whose letters and accents are joined where one character holds both."""
    joined = unicodedata.normalize("NFC", text)
    assert _found(_run(text), joined) == [(joined, "CONTACT", 0.95)]


@pytest.mark.logic
@pytest.mark.parametrize("fill", ["a.", " ", "age ", "MRN ", "1-", "4 4", "I am "])
def test_no_pattern_slows_down_on_a_long_text_of_one_kind(fill: str) -> None:
    """A pattern that reads its text again from each position would take minutes here; the cap is generous."""
    text = "age MRN" + fill * 100_000
    started = time.perf_counter()
    _run(text)
    assert time.perf_counter() - started < 60
