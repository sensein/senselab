"""The `clairic` backends of `text.pii_spans`: the fields asked, the answers read, and every fault of a partial one."""

import shutil
from pathlib import Path
from typing import Any

import pytest
from senselab.text.tasks.pii_spans import (
    clairic as worker,
)
from senselab.text.tasks.pii_spans import (
    clairic_backend,  # noqa: F401 - declares the backends
)
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import ContentFault

PROFILE = packaged_profile().model_dump(mode="json")
NAMES = [c["name"] for c in PROFILE["categories"]]
TEXT = "maria saw doctor lin in salem then maria went home"


def _response(found: dict[str, list[tuple[str, float]]] | None = None, **change: Any) -> dict[str, Any]:  # noqa: ANN401
    """The model's response: per category the values it lists, each with its confidence; `change` alters one answer."""
    found = found or {}
    answers = {
        name: {
            "type": "list",
            "value": [value for value, _ in found.get(name, [])],
            "confidences": [score for _, score in found.get(name, [])],
            "valid": True,
            "complete": True,
        }
        for name in NAMES
    }
    for name, altered in change.pop("answers", {}).items():
        answers[name] = {**answers[name], **altered}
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
    params = {"profile": PROFILE, "family": family, "backend_params": {}}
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


@pytest.mark.logic
@pytest.mark.parametrize(
    "response, reason",
    [
        (_response(truncated=True), "truncated"),
        ({k: v for k, v in _response().items() if k != "truncated"}, "truncated"),
        (_response(answers={"PERSON": {"valid": False}}), "PERSON"),
        (_response(answers={"DATE_TIME": {"complete": False}}), "DATE_TIME"),
        (_response({"PERSON": [("mary", 0.9)]}), "does not occur"),
        (_response({"PERSON": [("", 0.9)]}), "does not occur"),
        (_response(answers={"PERSON": {"value": ["maria"], "confidences": []}}), "confidence"),
        (_response(answers={"PERSON": {"value": None}}), "PERSON"),
    ],
)
def test_a_partial_or_unreadable_answer_is_the_items_fault(response: dict[str, Any], reason: str) -> None:
    """Nothing is returned for the text: never fewer spans than the model found, without a sign."""
    result, _ = _run(response)
    assert isinstance(result["error"], ContentFault) and reason in str(result["error"])


@pytest.mark.logic
def test_a_text_with_no_word_is_not_asked_and_a_refused_request_is_the_items_fault() -> None:
    """Blank text has no spans; what the model's code refuses, such as a text over its context, is the item's fault."""
    result, model = _run(_response(), text="  \n")
    assert not model.asked and _found(result, "  \n") == []

    class _Refused(Exception):
        pass

    class _Refusing:
        refusals = (_Refused,)

        def ask(self, text: str, fields: dict[str, Any]) -> dict[str, Any]:
            raise _Refused("AR input exceeds the model context; no input was truncated")

    item = {"id": "a", "inputs": {"text": PlainText(content=TEXT).model_dump()}}
    refused = worker.handle(
        worker.State(_Refusing()), [item], {"profile": PROFILE, "family": None, "backend_params": {}}
    )
    assert isinstance(refused[0]["error"], ContentFault) and "exceeds the model context" in str(refused[0]["error"])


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
    result = worker.handle(state, [item], {"profile": PROFILE, "family": None, "backend_params": {}})[0]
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
    result = client.run([item], {"profile": PROFILE, "family": None, "backend_params": {}})[0]
    assert {"Margaret Hollis", "617-555-0142"} <= {words for words, _, _ in _found(result, text)}
