"""The `rules` backend of `text.pii_spans`: pattern spans in the profile's categories, and nothing else."""

from typing import Any

import pytest
from senselab._api.information import ABOUT
from senselab.text.tasks.pii_spans import rules as worker
from senselab.text.tasks.pii_spans import rules_backend  # noqa: F401 - declares the backend
from senselab.text.tasks.pii_spans.coverage import CATEGORIES
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

PROFILE = packaged_profile().model_dump(mode="json")
PARAMS: dict[str, Any] = {"profile": PROFILE, "family": None, "backend_params": {}}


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
def test_patterns_mark_contact_id_date_and_old_age_in_the_profile_categories() -> None:
    """Each 1.x pattern keeps its shape and score, under the profile's category."""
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
        ("He is in his nineties.", "in his nineties"),
        ("A centenarian lives here.", "centenarian"),
        ("My age is 90.", "age is 90"),
        ("Call at 95 y.o. please.", "95 y.o"),
    ],
)
def test_ages_over_89_are_marked_in_the_phrasings_1x_scanned(text: str, span: str) -> None:
    """The age scan of 1.x, at the profile's limit of over 89."""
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
def test_the_categories_not_looked_for_are_named_and_others_are_refused() -> None:
    """Names are among them; a profile with an unknown category, or none the patterns mark, is refused."""
    [note] = _run("Maria")["notes"]
    assert note == {
        "backend": "rules",
        "counts": {
            f"{name}_not_looked_for": 1 for name in ("PERSON", "LOCATION", "ORGANIZATION", "CONDITION", "OTHER")
        },
    }
    assert CATEGORIES == tuple(c.name for c in packaged_profile().categories)
    for category, reason in (("EMAIL", "cannot find"), ("PERSON", "finds none")):
        with pytest.raises(ValueError, match=reason):
            _run("x", profile={"categories": [{"name": category, "description": "d"}]})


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
def test_a_custom_profile_keeps_only_its_categories() -> None:
    """A pattern whose category the profile does not hold marks nothing, and no other category is invented."""
    profile = {
        "instruction": "Mark contacts.",
        "categories": [{"name": "CONTACT", "description": "Contact details."}],
    }
    result = _run("ada@example.com on 04/05/1971", profile=profile)
    assert _found(result, "ada@example.com on 04/05/1971") == [("ada@example.com", "CONTACT", 0.95)]


@pytest.mark.logic
def test_the_backend_is_a_host_backend_with_no_model() -> None:
    """Patterns run on any computer, in the senselab environment, on a CPU."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "rules")
    assert (spec.version, spec.models, spec.devices) == ("1", (), ("cpu",))
    assert spec.env.kind == "host" and spec.batch_invariant and spec.worker == worker.WORKER_MODULE


@pytest.mark.logic
def test_the_page_says_the_backend_finds_no_names_and_is_not_a_clear_text() -> None:
    """The backend's place on the page states its coverage, and that its accuracy is not evaluated."""
    about = ABOUT["text.pii_spans"]
    assert "rules" in about.backends and "no model" in about.backends["rules"]
    limits = " ".join(about.limits)
    assert "The `rules` backend finds no names" in limits
    assert "With it alone a text is not free of personal details" in limits
    assert "The accuracy of the `rules` and `gliner` backends is not evaluated." in limits


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=name) for name, c in contract_cases(REGISTRY) if name.startswith("text.pii_spans/rules::")],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The rules backend satisfies the generated contract."""
    case()


@pytest.mark.logic
def test_a_telephone_number_may_have_no_separator_after_its_parenthesis() -> None:
    """A form 1.x did not match."""
    text = "call (617)555-0142"
    assert _found(_run(text), text) == [("(617)555-0142", "CONTACT", 0.9)]
