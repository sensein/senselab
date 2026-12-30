"""The `transformers` backend of `text.pii_spans`: prompt from the profile slice, parsed spans, faults, worker."""

import sys
import traceback
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.text.tasks.pii_spans import (
    engine,
    transformers_backend,  # noqa: F401 - declares the backend
)
from senselab.text.tasks.pii_spans import transformers as worker
from senselab.text.tasks.pii_spans.profile import PiiProfile, packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.keys import Call, call_identity_of
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(
    cpu_count=1,
    memory_bytes=1,
    gpus=(GpuInfo(name="H100", memory_bytes=80 * 2**30, driver=None, index=0, uuid="GPU-0", compute_capability="9.0"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
PROFILE = packaged_profile().model_dump(mode="json")
PARAMS: dict[str, Any] = {"profile": PROFILE, "family": None, "backend_params": {}}
NAMES = [c["name"] for c in PROFILE["categories"]]


def _item(name: str, content: str) -> dict[str, Any]:
    return {"id": name, "inputs": {"text": PlainText(content=content).model_dump()}}


def _run(items: list[dict[str, Any]], faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = worker.load({"stub": True, "device": "cpu"})
    return worker.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _spans(result: dict[str, Any]) -> TextSpans:
    out = from_wire_form(result["outputs"]["spans"])
    assert isinstance(out, TextSpans)
    return out


def _answer(*spans: tuple[str, str, Any]) -> str:
    quoted = ", ".join(f'{{"quote": "{q}", "category": "{c}", "score": {s}}}' for q, c, s in spans)
    return f'Here you go:\n```json\n{{"spans": [{quoted}]}}\n```'


class _Ids(list[int]):
    """A row of token ids, with a `shape` and `tolist` for a slice, as a tensor row gives."""

    @property
    def shape(self) -> tuple[int, int]:
        return (1, len(self))

    def __getitem__(self, at: Any) -> Any:  # noqa: ANN401 - an index or a slice
        out = super().__getitem__(at)
        return _Ids(out) if isinstance(at, slice) else out

    def tolist(self) -> list[int]:
        return list(self)


class _Inputs(dict[str, Any]):
    """A tokenizer's output: `input_ids` of two prompt ids, and a `to` that keeps it."""

    def to(self, _device: str) -> "_Inputs":
        return self


class _Tokenizer:
    """A tokenizer that prompts with two ids and decodes every answer as the one span object."""

    def apply_chat_template(self, *_args: object, **_kwargs: object) -> _Inputs:
        return _Inputs(input_ids=_Ids([1, 2]))

    def decode(self, _ids: Any, **_kwargs: Any) -> str:  # noqa: ANN401 - the decoded token ids
        return _answer(("555", "CONTACT", 0.9))


class _Model:
    """A model whose next answer is the next queued list of new token ids, after two prompt ids."""

    device = "cpu"

    def __init__(self, answers: list[list[int]], ends: int | list[int]) -> None:
        self.answers = [list(answer) for answer in answers]
        self.generation_config = SimpleNamespace(eos_token_id=ends)

    def generate(self, **_kwargs: object) -> list[_Ids]:
        return [_Ids([1, 2, *self.answers.pop(0)])]


def _generator(answers: list[list[int]], ends: int | list[int] = 99) -> worker.Generator:
    generator = object.__new__(worker.Generator)
    generator.tokenizer, generator.model = _Tokenizer(), _Model(answers, ends)
    return generator


@pytest.mark.logic
def test_prompt_built_from_profile_slice() -> None:
    """The prompt carries the slice's instruction, every category, the matching family's guidance only, and the text."""
    profile = {
        "instruction": "MARK-THE-IDENTIFYING",
        "categories": [{"name": "ALPHA", "description": "first kind"}, {"name": "BETA", "description": "second kind"}],
        "families": [
            {"names": ["story-recall"], "guidance": "GUIDE-STORY"},
            {"names": ["open-response-questions"], "guidance": "GUIDE-OPEN"},
        ],
    }
    prompt = engine.build_prompt(profile, "Call me Sam.", "story-recall-b")
    for part in ("MARK-THE-IDENTIFYING", "- ALPHA: first kind", "- BETA: second kind", "GUIDE-STORY"):
        assert part in prompt
    assert "GUIDE-OPEN" not in prompt and engine.text_of(prompt) == "Call me Sam."
    assert "GUIDE-STORY" not in engine.build_prompt(profile, "Call me Sam.", "story")
    packaged = engine.build_prompt(PROFILE, "x", "productive-vocabulary")
    assert PROFILE["instruction"] in packaged and PROFILE["families"][0]["guidance"] in packaged


@pytest.mark.logic
def test_a_callers_profile_brings_no_packaged_guidance() -> None:
    """The documented example, without `families`, has none in the prompt and is the params of an empty list."""
    model = REGISTRY.spec("text.pii_spans").params
    example: Any = (model.model_fields["profile"].examples or [])[0]
    family = "picture-description"
    params = model.model_validate({"profile": example, "family": family})
    assert params == model.model_validate({"profile": {**example, "families": []}, "family": family})
    assert params == model.model_validate({"profile": PiiProfile(**example), "family": family})
    guidance = [f["guidance"] for f in PROFILE["families"]]
    prompt = engine.build_prompt(params.model_dump(mode="json")["profile"], "x", family)
    assert not [g for g in guidance if g in prompt]
    assert [g for g in guidance if g in engine.build_prompt(PROFILE, "x", family)]
    with pytest.raises(ValidationError, match=r"profile is given whole or not at all; missing: \['instruction'\]"):
        model.model_validate({"profile": {"categories": example["categories"]}})


@pytest.mark.logic
def test_packaged_slice_declares_its_derivation_and_refuses_another_format() -> None:
    """The packaged file states how its values were derived, and holds only fields the profile model takes."""
    from importlib import resources

    raw = resources.files("senselab").joinpath("data", "profiles", "pii_spans.yaml").read_text("utf-8")
    assert "derivation:" in raw.split("instruction:")[0]
    assert raw.startswith("format: profile-slice@1.0") and len(packaged_profile().categories) == len(NAMES)
    with pytest.raises(ValueError, match="bogus"):
        PiiProfile.model_validate({**PROFILE, "bogus": 1})


@pytest.mark.logic
def test_findings_parsed_into_text_spans() -> None:
    """Every occurrence of a quoted span becomes a span of the quote's category and score, in code points."""
    text = "😀 Ann met Ann at 555-0100."
    completion = _answer(("Ann", "PERSON", 0.9), ("555-0100", "CONTACT", 2))
    spans = engine.parse_completion(completion, text, NAMES)
    assert spans == [(2, 5, "PERSON", 0.9), (10, 13, "PERSON", 0.9), (17, 25, "CONTACT", 1.0)]
    out = from_wire_form(engine.spans_wire_form(PlainText(content=text).model_dump(), spans))
    assert isinstance(out, TextSpans) and out.length == len(text) and out.text == PlainText(content=text).identity
    assert out.start.tolist() == [2, 10, 17] and out.end.tolist() == [5, 13, 25]
    assert (
        out.label.tolist() == ["PERSON", "PERSON", "CONTACT"]
        and out.score is not None
        and numpy.allclose(out.score, [0.9, 0.9, 1.0])
    )
    assert [text[a:b] for a, b in zip(out.start, out.end, strict=True)] == ["Ann", "Ann", "555-0100"]


@pytest.mark.logic
def test_overlapping_quotes_of_one_category_merge() -> None:
    """Overlapping spans of one category become their union at the higher score."""
    completion = _answer(("Ann Lee", "PERSON", 0.8), ("Lee Park", "PERSON", 0.9))
    assert engine.parse_completion(completion, "Ann Lee Park", NAMES) == [(0, 12, "PERSON", 0.9)]


@pytest.mark.logic
def test_text_of_two_categories_is_one_span_of_the_highest_score_and_is_counted() -> None:
    """A model that lists one word under two categories loses no text, and the item says how often it did."""

    class Twice:
        def generate(self, prompt: str) -> str:  # noqa: ARG002
            return _answer(("Ann Lee", "PERSON", 0.8), ("Lee Park", "LOCATION", 0.9))

    [result] = worker.handle(engine.State(Twice()), [_item("a", "Ann Lee Park")], PARAMS)
    spans = _spans(result)
    assert spans.start.tolist() == [0] and spans.end.tolist() == [12] and spans.label.tolist() == ["LOCATION"]
    assert result["notes"] == [{"backend": "transformers", "counts": {"two_categories": 1}}]


@pytest.mark.logic
@pytest.mark.parametrize(
    "found, joined, count",
    [
        ([(0, 5, "PERSON", 0.5), (3, 9, "LOCATION", 0.7), (8, 12, "ID", 0.6)], [(0, 12, "LOCATION", 0.7)], 2),
        ([(0, 5, "PERSON", 0.5), (3, 9, "PERSON", 0.7), (8, 12, "ID", 0.9)], [(0, 12, "ID", 0.9)], 1),
        ([(0, 9, "ID", 0.5), (2, 4, "LOCATION", 0.5)], [(0, 9, "LOCATION", 0.5)], 1),
        ([(0, 9, "LOCATION", 0.5), (2, 4, "ID", 0.5)], [(0, 9, "LOCATION", 0.5)], 1),
        ([(0, 5, "PERSON", 0.5), (5, 9, "ID", 0.5)], [(0, 5, "PERSON", 0.5), (5, 9, "ID", 0.5)], 0),
    ],
    ids=["chain", "chain-of-one-category-first", "tie", "tie-held-first", "touching"],
)
def test_overlapping_spans_are_joined_over_all_their_text(
    found: list[tuple[int, int, str, float]], joined: list[tuple[int, int, str, float]], count: int
) -> None:
    """Nothing found is lost: the highest score names the span, the first of the categories on a tie."""
    counts: dict[str, int] = {}
    assert engine.joined(found, NAMES, counts) == joined
    assert counts.get(engine.TWO_CATEGORIES, 0) == count


@pytest.mark.logic
@pytest.mark.parametrize(
    ("completion", "match"),
    [
        ("no json at all", "span object"),
        ('{"spans": [{"quote": "Ann"}]}', "span object"),
        (_answer(("Ann", "COLOUR", 0.5)), "category of span 1"),
        (_answer(("Bob", "PERSON", 0.5)), "does not occur"),
        (_answer(("Ann", "PERSON", '"high"')), "not a number"),
    ],
    ids=["no-json", "missing-field", "category", "quote", "score"],
)
def test_malformed_answers_are_content_faults(completion: str, match: str) -> None:
    """An answer that is not the object asked for, or names a span it cannot locate, fails loudly."""
    with pytest.raises(ContentFault, match=match):
        engine.parse_completion(completion, "Ann", NAMES)


@pytest.mark.logic
def test_nothing_identifying_gives_no_spans() -> None:
    """An empty list is an answer: zero spans over the text, not a fault."""
    assert engine.parse_completion('{"spans": []}', "The weather is fine.", NAMES) == []
    [result] = _run([_item("a", "The weather is fine.")])
    assert len(_spans(result).start) == 0


@pytest.mark.logic
@pytest.mark.parametrize("content", ["", "   "])
def test_an_empty_text_gives_no_spans_without_asking_the_model(content: str) -> None:
    """A text with no word has no identifying span, and the model is not asked."""

    class Exploding:
        def generate(self, prompt: str) -> str:  # noqa: ARG002
            raise AssertionError("generated")

    [result] = worker.handle(engine.State(Exploding()), [_item("a", content)], PARAMS)
    out = _spans(result)
    assert len(out.start) == 0 and out.length == len(content)


@pytest.mark.logic
def test_stub_marks_digit_runs_and_ignores_batch_mates() -> None:
    """The stub answers each item from its own text, alone or in a batch, as typed `TextSpans`."""
    a, b = _item("a", "Dial 555 then 0100."), _item("b", "No digits here.")
    together = _run([a, b])
    assert _spans(together[0]).label.tolist() == ["ID", "ID"] and len(_spans(together[1]).start) == 0
    assert numpy.array_equal(_spans(together[0]).start, _spans(_run([a])[0]).start)


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, f"{i} rang 555{n}") for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_spans(faulted[2]).start, _spans(clean[2]).start)


@pytest.mark.logic
def test_a_cut_off_answer_faults_its_item_and_not_its_batch_mate(monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete span object cut off at the limit faults its item, naming the cut-off; the next item is accepted."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    results = worker.handle(
        engine.State(_generator([[1] * engine.MAX_NEW_TOKENS, [1, 99]])),
        [_item("a", "Call me on 555-0100 today."), _item("b", "Dial 555 then 0100.")],
        PARAMS,
    )
    assert isinstance(results[0]["error"], ContentFault)
    assert "cut off" in str(results[0]["error"]) and str(engine.MAX_NEW_TOKENS) in str(results[0]["error"])
    assert _spans(results[1]).label.tolist() == ["CONTACT"]


@pytest.mark.logic
@pytest.mark.parametrize("ends", [99, [98, 99]])
def test_an_answer_at_the_limit_ending_with_an_end_token_is_accepted(
    monkeypatch: pytest.MonkeyPatch, ends: int | list[int]
) -> None:
    """An answer of exactly `MAX_NEW_TOKENS` tokens whose last one is an end token is complete, one id or a list."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    [result] = worker.handle(
        engine.State(_generator([[1] * (engine.MAX_NEW_TOKENS - 1) + [99]], ends)),
        [_item("a", "Call me on 555-0100 today.")],
        PARAMS,
    )
    assert _spans(result).label.tolist() == ["CONTACT"]


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """The backend takes no params; one given is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", "x")], backend_params={"bogus": 1})


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": worker.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            worker.load(init)


@pytest.mark.logic
def test_profile_edit_changes_the_key() -> None:
    """The profile is a param of the call, so a different instruction is a different call identity."""
    spec = REGISTRY.spec("text.pii_spans")
    backend = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "transformers")
    entry = CATALOGUE.entry(worker.MODEL_ID)
    only = ExecutionProfile.load("laptop", {"stack_preferences": {"text.pii_spans": ["transformers"]}})
    placed = resolve_execution(spec, entry, only, HOST, REGISTRY, CATALOGUE)

    def key(profile: dict[str, Any]) -> Any:  # noqa: ANN401
        params = spec.params.model_validate({"profile": profile})
        inputs = {"text": PlainText(content="x").identity}
        return call_identity_of(Call(task=spec, params=params, inputs=inputs), placed)

    assert backend.name == placed.backend.name
    assert key(PROFILE) == key(dict(PROFILE)) and key(PROFILE) != key({**PROFILE, "instruction": "Mark names."})


@pytest.mark.contract
def test_backend_serves_the_catalogue_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `transformers` over the catalogue's default `text.pii_spans` model, pinned by commit."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "transformers")
    assert spec.name == "transformers" and spec.models == (worker.MODEL_ID,) and spec.batch_invariant
    assert spec.env.kind == "isolated" and spec.env.name == "pii-spans" and spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(worker.MODEL_ID)
    assert list(entry.backends) == ["transformers", "vllm"] and spec.stack in entry.stacks
    assert list(entry.default_for) == ["text.pii_spans"]
    only = ExecutionProfile.load("laptop", {"stack_preferences": {"text.pii_spans": ["transformers"]}})
    placed = resolve_execution(REGISTRY.spec("text.pii_spans"), entry, only, HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "transformers"
    assert spec.device_memory_bytes == 73079 * 2**20


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.pii_spans::", "text.pii_spans/transformers::", "transformers::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
@pytest.mark.gpu
def test_pii_spans_transformers_finds_the_identifying_span_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model a name and a number are covered by spans; a content fault leaves batch-mates unchanged."""
    text = "My name is Margaret Hollis and you can reach me on 617-555-0142."
    items = [_item("a", text), _item("b", text), _item("c", "The sky is blue today.")]
    pii = real_worker("text.pii_spans", "transformers")
    clean = pii.run(items, PARAMS)
    covered = {text[a:b] for a, b in zip(_spans(clean[0]).start, _spans(clean[0]).end, strict=True)}
    assert any("Hollis" in c for c in covered) and any("555-0142" in c for c in covered), covered
    faulted = pii.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_spans(faulted[0]).start, _spans(clean[0]).start)
    assert numpy.array_equal(_spans(faulted[2]).start, _spans(clean[2]).start)


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.gpu
def test_pii_spans_transformers_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """Empty, non-BMP, repeated and long texts each give spans inside the text or a typed fault."""
    client = real_worker("text.pii_spans", "transformers")
    cases = {
        "empty": "",
        "emoji": "😀😀 I am Dana Wu 😀",
        "repeated": "Dana Wu said Dana Wu lives here.",
        "long": "The meeting ran long. " * 400 + "Call Dana Wu on 617-555-0142.",
    }
    for name, outputs in run_alone(client, {n: _item(n, c) for n, c in cases.items()}, PARAMS).items():
        out = _spans({"outputs": outputs})
        assert out.length == len(cases[name]) and all(
            0 <= a <= b <= out.length for a, b in zip(out.start, out.end, strict=True)
        )


MADE_UP = "Zelvira Quonsett"


@pytest.mark.logic
@pytest.mark.parametrize(
    "completion",
    [
        _answer((f"{MADE_UP} Jr", "PERSON", 0.5)),
        _answer(("Ann", MADE_UP, 0.5)),
        _answer(("Zelvira", "PERSON", '"Quonsett"')),
        f'{{"spans": [{{"{MADE_UP}": 1}}]}}',
    ],
    ids=["quote", "category", "score", "shape"],
)
def test_a_fault_holds_no_text_of_the_input_or_the_answer(completion: str) -> None:
    """A fault is stored and logged, so it says places and counts alone."""
    with pytest.raises(ContentFault) as raised:
        engine.parse_completion(completion, f"Ann saw {MADE_UP}.", NAMES)
    said = "".join(traceback.format_exception(raised.value))
    assert "Zelvira" not in said and "Quonsett" not in said
