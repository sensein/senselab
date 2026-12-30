"""The `clairic` backends of `text.pii_spans`: the fields asked, the answers read, and every fault of a partial one."""

import ast
import re
import shutil
import sys
import traceback
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from senselab._api.information.other import ABOUT
from senselab.text.tasks.pii_spans import (
    clairic as worker,
)
from senselab.text.tasks.pii_spans import (
    clairic_backend,  # declares the backends
)
from senselab.text.tasks.pii_spans.engine import joined, located
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import ContentFault, InfrastructureFault, ResourceFault

PROFILE = packaged_profile().model_dump(mode="json")
NAMES = [c["name"] for c in PROFILE["categories"]]
_PARAMS = {"profile": PROFILE, "family": None}
TEXT = "maria saw doctor lin in salem then maria went home"
ASKED = {"max_items": 32}


def _item(value: object, score: float = 0.9, **change: Any) -> dict[str, Any]:  # noqa: ANN401
    """One query's answer: the value, or None where the model says there is no such item."""
    return {"value": value, "confidence": score, "valid": True, "complete": True, **change}


def _response(found: dict[str, list[Any]] | None = None, asked: int = 32, **change: Any) -> dict[str, Any]:  # noqa: ANN401
    """The model's answers: per category every query in order; a pair is a value and its confidence.

    Each list is filled with nulls to `asked` + 1 queries, as many as the model runs.
    """
    found = found or {}
    answers = {
        name: {"items": [_item(*e) if isinstance(e, tuple) else e for e in found.get(name, [])]} for name in NAMES
    }
    for answer in answers.values():
        answer["items"] += [_item(None) for _ in range(asked + 1 - len(answer["items"]))]
    answers.update(change.pop("answers", {}))
    return {"answers": answers, "truncated": False, **change}


class _Model:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.asked: list[tuple[str, dict[str, Any]]] = []

    def ask(self, text: str, fields: dict[str, Any]) -> dict[str, Any]:
        self.asked.append((text, fields))
        return self.response


def _run(response: dict[str, Any], text: str = TEXT, family: str | None = None) -> tuple[dict[str, Any], _Model]:
    model = _Model(response)
    item = {"id": "a", "inputs": {"text": PlainText(content=text).model_dump()}}
    params = {"profile": PROFILE, "family": family, "backend_params": ASKED}
    return worker.handle(worker.State(model), [item], params)[0], model


def _found(result: dict[str, Any], text: str = TEXT) -> list[tuple[str, str, float]]:
    spans = from_wire_form(result["outputs"]["spans"])
    assert isinstance(spans, TextSpans)
    assert spans.label is not None and spans.score is not None
    rows = zip(spans.start.tolist(), spans.end.tolist(), spans.label.tolist(), spans.score.tolist())
    return [(text[start:end], label, round(score, 3)) for start, end, label, score in rows]


@pytest.mark.logic
def test_one_list_field_is_asked_per_category_with_the_instruction_and_the_familys_guidance() -> None:
    """The model is asked the text alone, and one field per category of the profile."""
    _, model = _run(_response(), family="picture-description")
    text, fields = model.asked[0]
    assert text == TEXT and list(fields) == NAMES
    guidance = {f["names"][0]: f["guidance"] for f in PROFILE["families"]}
    for category in PROFILE["categories"]:
        field = fields[category["name"]]
        assert (field["type"], field["items"]) == ("list", "text")
        for part in (PROFILE["instruction"], category["description"], guidance["picture-description"]):
            assert part in field["instructions"]
        assert guidance["productive-vocabulary"] not in field["instructions"]


@pytest.mark.logic
def test_a_value_is_marked_at_every_place_it_stands_with_its_confidence() -> None:
    """A value the model lists once, and gives no span for, is marked wherever the text has it."""
    result, _ = _run(_response({"PERSON": [("maria", 0.9), ("lin", 0.8)], "LOCATION": [("salem", 0.7)]}))
    assert _found(result) == [
        ("maria", "PERSON", 0.9),
        ("lin", "PERSON", 0.8),
        ("salem", "LOCATION", 0.7),
        ("maria", "PERSON", 0.9),
    ]


@pytest.mark.logic
def test_text_listed_under_two_categories_is_one_span_of_both_extents() -> None:
    """Fields are answered apart, so two may list the same words: all of them stay marked, under the higher score."""
    result, _ = _run(_response({"LOCATION": [("salem then", 0.4)], "ORGANIZATION": [("in salem", 0.6)]}))
    assert _found(result) == [("in salem then", "ORGANIZATION", 0.6)]
    assert result["notes"] == [{"backend": "clairic", "counts": {"two_categories": 1}}]


@pytest.mark.logic
@pytest.mark.parametrize(
    "found, spans",
    [
        ([("maria", 0.9), _item(None), ("lin", 0.8)], [("maria", 0.9), ("lin", 0.8), ("maria", 0.9)]),
        ([_item(None), ("lin", 0.8)], [("lin", 0.8)]),
        ([("lin", 0.8), _item(None), _item(None), ("maria", 0.9)], [("maria", 0.9), ("lin", 0.8), ("maria", 0.9)]),
    ],
)
def test_a_value_listed_after_a_null_is_marked(found: list[Any], spans: list[tuple[str, float]]) -> None:
    """The model answers each place of a list apart, so a null does not end it."""
    result, _ = _run(_response({"PERSON": found}))
    assert _found(result) == [(words, "PERSON", score) for words, score in spans]


_ABSENT = "Zebulon"


@pytest.mark.logic
@pytest.mark.parametrize(
    "response, reason",
    [
        (_response(truncated=True), "truncated"),
        ({k: v for k, v in _response().items() if k != "truncated"}, "truncated"),
        (_response({"PERSON": [_item("maria", valid=False)]}), "PERSON"),
        (_response({"PERSON": [_item(None), _item(None, valid=False, failure_reason="not_in_source")]}), "item 2"),
        (_response({"DATE_TIME": [_item(None, complete=False)]}), "cut off"),
        (_response({"PERSON": [(_ABSENT, 0.9)]}), "does not occur"),
        (_response({"PERSON": [_item(None), (_ABSENT, 0.9)]}), "does not occur"),
        (_response({"PERSON": [("", 0.9)]}), "does not occur"),
        (_response({"PERSON": [_item("maria", confidence=None)]}), "confidence"),
        (_response({"PERSON": [_item(["maria"])]}), "not a text"),
        (_response(answers={"PERSON": {"items": []}}), "PERSON"),
        (_response(answers={"PERSON": {}}), "PERSON"),
        (_response({"PERSON": [_item(None)] * 32 + [_item("maria")]}), "max_items"),
        (_response({"PERSON": [_item("maria")] + [_item(None)] * 31 + [_item("lin")]}), "max_items"),
        (_response(answers={"PERSON": {"items": [_item("maria"), _item(None)]}}), "2 answers, not the 33"),
        (_response({"PERSON": [_item(None)] * 34}), "34 answers, not the 33"),
    ],
)
def test_a_partial_or_unreadable_answer_is_the_items_fault(response: dict[str, Any], reason: str) -> None:
    """Nothing is returned for the text, and the fault quotes none of what the model listed."""
    result, _ = _run(response)
    error = str(result["error"])
    assert isinstance(result["error"], ContentFault) and reason in error
    assert not any(name in error for name in ("maria", "lin", _ABSENT))


@pytest.mark.logic
def test_a_value_that_is_not_in_the_text_is_not_reported_as_too_long_a_text() -> None:
    """The fields are read before the response's own flag, which is set for any field that failed."""
    result, _ = _run(_response({"PERSON": [(_ABSENT, 0.9)]}, truncated=True))
    assert "does not occur" in str(result["error"]) and "shorter" not in str(result["error"])


@pytest.mark.logic
@pytest.mark.parametrize(
    "text, setting, asked",
    [(TEXT, 32, 32), (TEXT, 3, 3), ("张伟和李娜去了北京", 32, 9), ("a b", 32, 2), ("maria " * 20_000, 32, 32)],
)
def test_each_list_is_bounded_by_the_setting_and_by_the_characters_of_the_text(
    text: str, setting: int, asked: int
) -> None:
    """The bound does not depend on spaces between words, and does not grow with the text past the setting."""
    model = _Model(_response())
    item = {"id": "a", "inputs": {"text": PlainText(content=text).model_dump()}}
    params = {"profile": PROFILE, "family": None, "backend_params": {"max_items": setting}}
    worker.handle(worker.State(model), [item], params)
    assert {field["max_items"] for field in model.asked[0][1].values()} == {asked}


@pytest.mark.logic
def test_names_in_a_text_without_spaces_are_marked() -> None:
    """A value is found by its characters, so words need no spaces around them."""
    text = "张伟和李娜去了北京"
    result, _ = _run(_response({"PERSON": [("张伟", 0.9), ("李娜", 0.8)]}, asked=9), text=text)
    assert [words for words, _, _ in _found(result, text)] == ["张伟", "李娜"]


@pytest.mark.logic
@pytest.mark.parametrize("params", [{}, {"max_items": 3, "bogus": 1}])
def test_the_worker_takes_max_items_and_nothing_else(params: dict[str, Any]) -> None:
    """A request without the bound, or with another param, is refused."""
    item = {"id": "a", "inputs": {"text": PlainText(content=TEXT).model_dump()}}
    with pytest.raises(ValueError, match="max_items"):
        worker.handle(worker.State(_Model(_response())), [item], {**_PARAMS, "backend_params": params})


@pytest.mark.logic
@pytest.mark.parametrize("backend", ["clairic", "clairic-flash"])
def test_max_items_is_a_backend_param_with_a_packaged_default(backend: str) -> None:
    """The default is the packaged setting, and a caller may raise it."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == backend)
    assert spec.params().model_dump() == {"max_items": 32}
    assert spec.params.model_validate({"max_items": 100}).model_dump() == {"max_items": 100}
    with pytest.raises(ValueError, match="max_items"):
        spec.params.model_validate({"max_items": 0})


@pytest.mark.logic
def test_as_many_values_as_max_items_pass() -> None:
    """Only a list whose last query still holds a value is full."""
    result, _ = _run(_response({"PERSON": [("maria", 0.9)] * 32}))
    assert [words for words, _, _ in _found(result)] == ["maria", "maria"]


@pytest.mark.logic
@pytest.mark.parametrize("model", [worker.MODEL_ID, worker.FLASH_MODEL_ID])
def test_a_commit_nobody_has_reviewed_is_refused(model: str) -> None:
    """The worker replaces functions of the model's code, so it runs only the commits they were read in."""
    with pytest.raises(ValueError, match="reviewed"):
        worker.load(
            {"model": {"source": "hf", "id": model, "identity": "0" * 40}, "device": "cuda", "dtype": "bfloat16"}
        )


@pytest.mark.contract
def test_the_catalogues_commits_are_the_reviewed_ones() -> None:
    """Raising a pin in the catalogue takes a review of the new commit's code."""
    catalogue = Catalogue.load(resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8"))
    for model in (worker.MODEL_ID, worker.FLASH_MODEL_ID):
        assert catalogue.entry(model).revision in worker.REVIEWED_COMMITS[model]


@pytest.mark.logic
def test_the_page_states_the_limit_and_a_param_that_raises_it() -> None:
    """The limit on the page is the packaged one, and its `backend_params` are accepted as written."""
    limits = " ".join(ABOUT["text.pii_spans"].limits)
    default = clairic_backend.packaged_max_items()
    assert f"more than {default}" in limits
    given = ast.literal_eval(re.search(r"backend_params=(\{.*?\}\})", limits).group(1))  # type: ignore[union-attr]
    for name, params in given.items():
        spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == name)
        assert spec.params.model_validate(params).model_dump()["max_items"] > default


@pytest.mark.logic
def test_every_query_of_a_list_is_run_and_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model's code skips queries after a null, sizes a table's list by its rows and ends a list at a null."""
    fields = {"PERSON": {"type": "list"}, "PERSON.item1": {"type": "text"}, "PERSON.item2": {"type": "text"}}
    modules = {
        "schema": SimpleNamespace(
            list_query_fields=lambda fields, name: [f"{name}.item1", f"{name}.item2"],
            assemble_list_predictions=lambda record, predictions: {"PERSON": {"value": []}},
        ),
        "batch_completion": SimpleNamespace(_ordinary_lists=lambda *a: {"PERSON": (0, 1)}),
        "table_rows": SimpleNamespace(prepare=lambda *a, **k: {"PERSON": [{}]}),
        "source_rows": SimpleNamespace(list_bounds=lambda *a, **k: {"PERSON": 1}),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"clairic_runtime.{name}", module)
    monkeypatch.setitem(sys.modules, "clairic_runtime", SimpleNamespace())
    read = worker.read_every_query()
    assert modules["batch_completion"]._ordinary_lists({}, [], None) == {}
    assert modules["table_rows"].prepare("", {}, has_media=False, allow_scoped_pairs=False) == {}
    assert modules["source_rows"].list_bounds("", {}, has_images=False) == {}
    predictions = {"PERSON.item1": _item(None), "PERSON.item2": _item("lin")}
    merged = modules["schema"].assemble_list_predictions({"fields": fields}, predictions)
    assert merged == {"PERSON": {"value": []}}
    assert read == {"PERSON": [predictions["PERSON.item1"], predictions["PERSON.item2"]]}


@pytest.mark.logic
def test_a_text_with_no_word_is_not_asked_and_a_refused_request_is_the_items_fault() -> None:
    """Blank text has no spans; what the model's code refuses, such as a text over its context, is the item's fault."""
    result, model = _run(_response(), text="  \n")
    assert not model.asked and _found(result, "  \n") == []

    class _Refused(ValueError):
        pass

    class _Refusing:
        def ask(self, text: str, fields: dict[str, Any]) -> dict[str, Any]:
            raise _Refused("AR input exceeds the model context; no input was truncated")

    item = {"id": "a", "inputs": {"text": PlainText(content=TEXT).model_dump()}}
    refused = worker.handle(
        worker.State(_Refusing()), [item], {"profile": PROFILE, "family": None, "backend_params": ASKED}
    )
    assert isinstance(refused[0]["error"], ContentFault) and "_Refused" in str(refused[0]["error"])


@pytest.mark.logic
@pytest.mark.parametrize(
    "name, model", [("clairic", "Cloudflare/clairic"), ("clairic-flash", "Cloudflare/clairic-flash")]
)
def test_each_backend_serves_one_model_in_the_clairic_env(name: str, model: str) -> None:
    """The two backends differ in the model, and both run in the one locked env."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == name)
    assert spec.models == (model,) and spec.env.name == "clairic" and spec.devices == ("cuda",)


@pytest.mark.contract
def test_the_stub_worker_marks_digit_runs() -> None:
    """The fake stack of the backends answers as the other backends' does."""
    text = "call 555 0142 now"
    state = worker.load({"stub": True, "device": "cpu"})
    assert state.reads_forwards is False, "the model's code refuses to run with a hook on its modules"
    item = {"id": "a", "inputs": {"text": PlainText(content=text).model_dump()}}
    result = worker.handle(state, [item], {"profile": PROFILE, "family": None, "backend_params": ASKED})[0]
    assert _found(result, text) == [("555", "ID", 0.5), ("0142", "ID", 0.5)]


@pytest.mark.logic
def test_a_host_without_nvcc_is_refused_before_the_weights_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model's libraries compile kernels with `nvcc` when it starts, and say nothing useful when it is missing."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    with pytest.raises(ValueError, match="CUDA_HOME"):
        worker.require_nvcc()
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="nvcc"):
        worker.require_nvcc()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "nvcc").touch()
    worker.require_nvcc()


@pytest.mark.env
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["clairic", "clairic-flash"])
def test_the_pinned_model_marks_a_name_and_a_telephone_number(backend: str, real_worker: RealWorkers) -> None:
    """The model's own code loads in the locked env, on a host whose `CUDA_HOME` names a CUDA 13 toolkit."""
    text = "My name is Margaret Hollis and you can reach me on 617-555-0142."
    client = real_worker("text.pii_spans", backend)
    item = {"id": "a", "inputs": {"text": PlainText(content=text).model_dump()}}
    result = client.run([item], {"profile": PROFILE, "family": None, "backend_params": ASKED})[0]
    assert {"Margaret Hollis", "617-555-0142"} <= {words for words, _, _ in _found(result, text)}


MADE_UP = "Zelvira Quonsett"


class _Raising:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def ask(self, text: str, fields: dict[str, Any]) -> dict[str, Any]:
        raise self.error


@pytest.mark.logic
@pytest.mark.parametrize(
    "model, reason",
    [
        (_Model(_response({"PERSON": [(f"{MADE_UP} Jr", 0.9)]}, asked=3)), "does not occur"),
        (_Model(_response({"PERSON": [_item(MADE_UP, valid=False, failure_reason=MADE_UP)]}, asked=3)), "no value"),
        (_Model(_response({"PERSON": [_item(MADE_UP, complete=MADE_UP)]}, asked=3)), "cut off"),
        (_Model(_response({"PERSON": [_item([MADE_UP])]}, asked=3)), "not a text"),
        (_Model(_response({"PERSON": [_item(MADE_UP, confidence=MADE_UP)]}, asked=3)), "not a number"),
        (_Raising(ValueError(f"cannot serve {MADE_UP}")), "ValueError"),
        (_Raising(KeyError(MADE_UP)), "KeyError"),
        (_Raising(TypeError(MADE_UP)), "TypeError"),
    ],
    ids=["quote", "invalid", "cut-off", "value", "score", "refusal", "key", "type"],
)
def test_a_fault_holds_no_text_of_the_input_or_the_answer(model: Any, reason: str) -> None:  # noqa: ANN401
    """A fault is stored and logged, so it says places, counts and types alone."""
    item = {"id": "a", "inputs": {"text": PlainText(content=f"Ann saw {MADE_UP}.").model_dump()}}
    params = {"profile": PROFILE, "family": None, "backend_params": {"max_items": 3}}
    error = worker.handle(worker.State(model), [item], params)[0]["error"]
    assert isinstance(error, ContentFault) and reason in str(error)
    said = "".join(traceback.format_exception(error))
    assert "Zelvira" not in said and "Quonsett" not in said


class OutOfMemoryError(RuntimeError):
    """Named as the framework's own."""


@pytest.mark.logic
@pytest.mark.parametrize(
    "raised, fault",
    [
        (RuntimeError, InfrastructureFault),
        (IndexError, InfrastructureFault),
        (AssertionError, InfrastructureFault),
        (AttributeError, InfrastructureFault),
        (OutOfMemoryError, ResourceFault),
    ],
)
def test_any_other_error_of_the_model_code_is_told_by_its_type_alone(
    raised: type[Exception], fault: type[Exception]
) -> None:
    """It keeps its class, so that a run that is out of memory is tried again in smaller parts."""
    item = {"id": "a", "inputs": {"text": PlainText(content=f"Ann saw {MADE_UP}.").model_dump()}}
    params = {"profile": PROFILE, "family": None, "backend_params": {"max_items": 3}}
    error = worker.handle(worker.State(_Raising(raised(MADE_UP))), [item], params)[0]["error"]
    assert isinstance(error, fault) and raised.__name__ in str(error)
    said = "".join(traceback.format_exception(error))
    assert "Zelvira" not in said and "Quonsett" not in said


@pytest.mark.logic
def test_every_letter_of_a_quote_that_overlaps_itself_is_marked() -> None:
    """The third of three equal words is part of the second place where two of them stand."""
    found = located([("John John", "PERSON", 0.9)], "John John John said", ["PERSON"])
    assert [span[:2] for span in joined(found, ["PERSON"])] == [(0, 14)]
