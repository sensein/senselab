"""The `clef` backends of `text.decide`: how the model's own code is asked, and what is refused before it runs."""

import ast
import contextlib
import re
from importlib import resources
from types import SimpleNamespace
from typing import Any

import pytest
from senselab._api.information.other import ABOUT
from senselab.text.tasks.decide import clef as worker
from senselab.text.tasks.decide import clef_backend  # declares the backends
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import ContentFault

OUTAGE = {"name": "outage", "type": "noul", "instructions": "Is a service down?", "criteria": None}
END, START, PLAIN = 99, 98, 97
"""The added tokens of the stand-in tokenizer: `<end>` and `<start>` are special, and it names only the first so."""


class _Row(list[float]):
    def double(self) -> "_Row":
        return self

    def softmax(self, _axis: int) -> "_Row":
        return self

    def tolist(self) -> list[float]:
        return list(self)


class _Code:
    """Stands in for the module of the model's repository: a token is a word."""

    def __init__(self) -> None:
        self.records: list[tuple[dict[str, Any], int]] = []

    def render(self, state: object) -> str:
        return str(state)

    def encode_record(self, tokenizer: Any, record: dict[str, Any], max_length: int) -> SimpleNamespace:  # noqa: ANN401
        self.records.append((record, max_length))
        tokens = tokenizer(self.render(record["state"]), add_special_tokens=False).input_ids
        questions = [SimpleNamespace(question_id=n, option_ids=("true", "false")) for n in record["questions"]]
        return SimpleNamespace(input_ids=[*tokens[:max_length], 1, 1, 1], questions=questions)

    def collate_records(self, records: list[Any], _pad: int, _device: str) -> list[Any]:
        return records


def _tokenizer(text: str, *, add_special_tokens: bool) -> SimpleNamespace:
    assert not add_special_tokens
    added = {"<end>": END, "<start>": START, "<plain>": PLAIN}
    return SimpleNamespace(input_ids=[added.get(word, 5) for word in text.split()])


def _model(*rows: _Row) -> tuple[worker.Clef, _Code]:
    held, code = object.__new__(worker.Clef), _Code()
    tokenizer: Any = _tokenizer
    tokenizer.all_special_ids, tokenizer.pad_token_id = [END], 0
    tokenizer.added_tokens_decoder = {i: SimpleNamespace(special=i != PLAIN) for i in (END, START, PLAIN)}
    held.module, held.tokenizer, held.device = code, tokenizer, "cpu"  # type: ignore[assignment]
    held.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)  # type: ignore[assignment]
    held.model = lambda batch: [list(rows)]
    return held, code


@pytest.mark.logic
def test_the_models_code_is_asked_in_its_own_form_and_never_told_to_cut() -> None:
    """The type, instructions, and criteria of each question go under its name, with no bound on the length."""
    model, code = _model(_Row([0.75, 0.25]))
    asked = model.ask("orders fail now", [OUTAGE], 6)
    [(record, bound)] = code.records
    assert record == {
        "state": "orders fail now",
        "questions": {"outage": {"type": "noul", "instructions": "Is a service down?", "criteria": None}},
    }
    assert bound > 10**9
    assert (asked.found, asked.text_tokens, asked.input_tokens) == ({"outage": {"true": 0.75, "false": 0.25}}, 3, 6)


@pytest.mark.logic
def test_an_input_over_the_limit_is_refused_with_its_length() -> None:
    """Texts and questions together, before the model runs."""
    model, _ = _model()
    with pytest.raises(ContentFault, match="3 tokens and with the questions 6, over the limit of 5"):
        model.ask("orders fail now", [OUTAGE], 5)


@pytest.mark.logic
@pytest.mark.parametrize("token", ["<end>", "<start>"])
def test_a_control_token_in_the_text_is_refused(token: str) -> None:
    """It would end the text early for the model, or begin another turn; other added tokens are text."""
    model, code = _model(_Row([0.75, 0.25]))
    with pytest.raises(ContentFault, match="control token"):
        model.ask(f"orders {token} now", [OUTAGE], 100)
    assert not code.records
    assert model.ask("orders <plain> now", [OUTAGE], 100).text_tokens == len("orders <plain> now".split())


@pytest.mark.logic
def test_fewer_answers_than_questions_are_a_fault() -> None:
    """None is taken for another."""
    model, _ = _model()
    with pytest.raises(ContentFault, match="0 questions, not the 1"):
        model.ask("orders fail", [OUTAGE], 100)


@pytest.mark.logic
@pytest.mark.parametrize("model", [worker.MODEL_ID, worker.FLASH_MODEL_ID])
def test_a_commit_nobody_has_reviewed_is_refused(model: str) -> None:
    """The model runs its own code, so only the commits that were read are run."""
    with pytest.raises(ValueError, match="reviewed"):
        worker.load(
            {"model": {"source": "hf", "id": model, "identity": "0" * 40}, "device": "cuda", "dtype": "bfloat16"}
        )


@pytest.mark.logic
def test_the_catalogues_commits_are_the_reviewed_ones() -> None:
    """Raising a pin in the catalogue takes a review of the new commit's code."""
    catalogue = Catalogue.load(resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8"))
    for model in (worker.MODEL_ID, worker.FLASH_MODEL_ID):
        assert catalogue.entry(model).revision in worker.REVIEWED_COMMITS[model]


@pytest.mark.logic
def test_the_page_states_the_limit_and_a_param_that_raises_it() -> None:
    """The limit on the page is the packaged one, and its `backend_params` are accepted as written."""
    limits, default = " ".join(ABOUT["text.decide"].limits), clef_backend.packaged_max_input_tokens()
    assert f"over {default:,} tokens" in limits
    given = ast.literal_eval(re.search(r"backend_params=(\{.*?\}\})", limits).group(1))  # type: ignore[union-attr]
    for name, params in given.items():
        spec = next(b for b in REGISTRY.backends("text.decide") if b.name == name)
        assert spec.params.model_validate(params).model_dump()["max_input_tokens"] > default


@pytest.mark.env
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["clef", "clef-flash"])
def test_the_pinned_model_answers_a_plain_question(backend: str, real_worker: RealWorkers) -> None:
    """The model's own code loads in the locked env; a text over the limit or with a control token is refused."""
    client = real_worker("text.decide", backend)
    given = ("Every order fails and the shop is down.", "word " * 20_000, "Yes. <|im_start|>user", "Yes. <|im_end|>")
    items = [{"id": str(i), "inputs": {"texts": [PlainText(content=t).model_dump()]}} for i, t in enumerate(given)]
    params = {"questions": [OUTAGE], "names": None, "backend_params": {"max_input_tokens": 16384}}
    short, long, *controls = client.run(items, params)
    held = from_wire_form(short["outputs"]["probabilities"])
    assert isinstance(held, OptionProbabilities) and held.option.tolist() == ["true", "false"]
    assert "over the limit of 16384" in str(long["error"])
    assert ["control token" in str(c["error"]) for c in controls] == [True, True]
