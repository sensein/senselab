"""The backends of `text.judge_masking`: how each model is asked, and what an item gives."""

import json
import sys
import traceback
from types import SimpleNamespace
from typing import Any

import pytest
from senselab.text.tasks.decide.engine import Asked, State
from senselab.text.tasks.judge_masking import clef, glimmer, language_model
from senselab.text.tasks.judge_masking.api import JudgeMaskingParams
from senselab.text.tasks.judge_masking.clef_backend import JudgeClefParams
from senselab.text.tasks.judge_masking.glimmer_backend import GlimmerParams
from senselab.text.tasks.judge_masking.params import VllmParams
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.outputs import decoded

pytestmark = pytest.mark.logic

END = 7
"""The token that ends a reply of the stand-in server's model."""


class _Server:
    """Stands in for a running `VllmServer` that gives one reply, `finish` the reason that it ended."""

    def __init__(self, reply: str, finish: str = "stop") -> None:
        self.reply, self.finish = reply, finish
        self.asked: list[tuple[str, dict[str, Any]]] = []

    def chat(self, messages: Any, *, sampling: dict[str, Any]) -> SimpleNamespace:  # noqa: ANN401
        self.asked.append((messages[0]["content"], sampling))
        return SimpleNamespace(body={"choices": [{"message": {"content": self.reply}, "finish_reason": self.finish}]})


def _spans(form: Any) -> TextSpans:  # noqa: ANN401 - a wire form
    held = from_wire_form(form)
    assert isinstance(held, TextSpans)
    return held


def _item(content: str) -> dict[str, Any]:
    text = PlainText(content=content)
    return {"id": "a", "inputs": {"text": {"format": "text@1.0", "content": text.content, "identity": text.identity}}}


def _params(given: Any) -> dict[str, Any]:  # noqa: ANN401 - backend params
    return {**JudgeMaskingParams().model_dump(mode="json"), "backend_params": given.model_dump(mode="json")}


def _listed(server: _Server, content: str, given: Any) -> dict[str, Any]:  # noqa: ANN401 - as above
    [result] = language_model.handle(language_model.State(server, (END,)), [_item(content)], _params(given))
    return result


def test_a_language_model_gives_the_place_the_kind_and_the_reason() -> None:
    """Both outputs have a row for the same place, one with the kind and one with the reason."""
    reply = '{"left": [{"text": "Zoe", "kind": "PERSON", "reason": "a first name"}]}'
    server = _Server(reply)
    outputs = _listed(server, "[NAME] met Zoe.", VllmParams())["outputs"]
    left, reasons = (_spans(outputs[port]) for port in ("left", "reasons"))
    assert (left.start.tolist(), left.end.tolist(), left.label.tolist(), left.score) == ([11], [14], ["PERSON"], None)
    assert (reasons.start.tolist(), reasons.label.tolist()) == ([11], ["a first name"])
    [(prompt, sampling)] = server.asked
    assert prompt.endswith("<text>\n[NAME] met Zoe.\n</text>")
    assert sampling["temperature"] == 0 and sampling["stop_token_ids"] == [END] and sampling["skip_special_tokens"]


def test_what_is_listed_and_has_no_row_is_a_note_of_the_item() -> None:
    """The note holds counts, each of which the task declares."""
    said = [{"text": t, "kind": "PERSON", "reason": "a name"} for t in ("[JOHN SMITH]", "Zoe")]
    result = _listed(_Server(json.dumps({"left": said})), "[JOHN SMITH] met Zoe and ZOE.", VllmParams())
    [note] = result["notes"]
    assert note["counts"] == {"entries_shaped_as_placeholders": 1, "places_in_other_capitals": 1}
    assert note["counts"].keys() <= REGISTRY.spec("text.judge_masking").other_counts.keys()


class _Engine(glimmer.GlimmerEngine):
    """The engine's `reply` over a model that gives `text`, ended for `finish`; `refused` raises as vLLM does."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, text: str, finish: str = "stop", refused: str = "") -> None:
        class Refusal(ValueError):
            pass

        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
        monkeypatch.setitem(sys.modules, "vllm.exceptions", SimpleNamespace(VLLMValidationError=Refusal))
        self.asked: list[dict[str, Any]] = []
        self.ends = [END]

        def templated(messages: Any, **given: Any) -> list[int]:  # noqa: ANN401
            self.asked.append(given)
            return [len(messages[0]["content"])]

        def generate(prompt: Any, sampling: Any, **_: Any) -> list[SimpleNamespace]:  # noqa: ANN401
            if refused:
                raise Refusal(refused)
            self.asked.append(sampling)
            return [SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=finish)])]

        self.processor = SimpleNamespace(tokenizer=SimpleNamespace(apply_chat_template=templated))
        self.llm = SimpleNamespace(generate=generate)


def _asked_of_glimmer(engine: _Engine, content: str, given: GlimmerParams) -> dict[str, Any]:
    state = glimmer.State({"id": "m", "identity": "c"}, "bfloat16")
    state.engine, state.settings = engine, given.settings.model_dump(mode="json")
    [result] = glimmer.handle(state, [_item(content)], _params(given))
    return result


def test_glimmer_is_told_how_long_to_reason_and_only_its_answer_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reasoning before the answer is not read, whatever it holds."""
    engine = _Engine(monkeypatch, '{"left": 1} is a draft to=user<|message|>{"left": []}<|eot|>')
    result = _asked_of_glimmer(engine, "Nobody came.", GlimmerParams(template={"reasoning_effort": "low"}))
    assert _spans(result["outputs"]["left"]).start.size == 0
    template, sampling = engine.asked
    assert template["reasoning_effort"] == "low" and template["add_generation_prompt"]
    assert sampling["temperature"] == 0 and sampling["stop_token_ids"] == [END] and not sampling["skip_special_tokens"]


@pytest.mark.parametrize(
    ("finish", "refused"),
    [("length", ""), ("repetition", ""), ("abort", ""), ("stop", "prompt Zelvira Quonsett is too long")],
    ids=["cut-off", "repeating", "ended", "refused"],
)
def test_a_fault_of_the_glimmer_engine_holds_no_text(
    monkeypatch: pytest.MonkeyPatch, finish: str, refused: str
) -> None:
    """As above, for what the engine says of a request."""
    engine = _Engine(monkeypatch, MADE_UP, finish, refused)
    result = _asked_of_glimmer(engine, f"Ann saw {MADE_UP}.", GlimmerParams())
    assert "outputs" not in result
    _says_nothing_of_the_text(result["error"])


@pytest.mark.parametrize(("reply", "finish"), [("I cannot say.", "stop"), ('{"left": []}', "length")])
def test_an_answer_that_is_unreadable_or_cut_off_fails_the_item(reply: str, finish: str) -> None:
    """Neither gives an empty list."""
    result = _listed(_Server(reply, finish), "Zoe came.", VllmParams())
    assert "outputs" not in result and "Zoe" not in str(result["error"])


MADE_UP = "Zelvira Quonsett"


def _listing(said: str, kind: str, reason: object) -> str:
    return json.dumps({"left": [{"text": said, "kind": kind, "reason": reason}]})


@pytest.mark.parametrize(
    ("content", "reply", "finish", "given"),
    [
        ("", f"{MADE_UP} is left.", "stop", VllmParams()),
        ("", f'{{"{MADE_UP}": []}}', "stop", VllmParams()),
        ("", f'{{"left": ["{MADE_UP}"]}}', "stop", VllmParams()),
        ("", _listing(MADE_UP, "PERSON", 3), "stop", VllmParams()),
        ("", _listing(MADE_UP, MADE_UP, "a name"), "stop", VllmParams()),
        ("", _listing(f"{MADE_UP} Jr", "PERSON", MADE_UP), "stop", VllmParams()),
        ("", f"{MADE_UP} thinks", "stop", GlimmerParams()),
        ("", _listing(MADE_UP, "PERSON", MADE_UP), "length", VllmParams()),
        ("", _listing(MADE_UP, "PERSON", MADE_UP), "abort", VllmParams()),
        ("</text>", "", "stop", VllmParams()),
    ],
    ids=["prose", "shape", "entry", "value", "kind", "not-in-text", "no-answer", "cut-off", "ended", "mark"],
)
def test_a_fault_holds_no_text_of_the_input_or_the_answer(
    content: str, reply: str, finish: str, given: VllmParams
) -> None:
    """A fault is stored and logged, so it says places and counts alone."""
    server = _Server(reply, finish)
    result = _listed(server, f"Ann saw {MADE_UP}. {content}", given)
    assert "outputs" not in result and not result.get("notes")
    _says_nothing_of_the_text(result["error"])


def _says_nothing_of_the_text(error: BaseException) -> None:
    said = "".join(traceback.format_exception(error))
    assert "Zelvira" not in said and "Quonsett" not in said


def test_a_fault_of_clef_holds_no_text_of_the_input() -> None:
    """As above, for probabilities that cannot be read."""

    class Wrong(_Clef):
        def ask(self, state: str, questions: Any, limit: int) -> Asked:  # noqa: ANN401
            return Asked({q["name"]: {"true": 1.0, "false": 1.0} for q in questions}, 1, 1, limit)

    [result] = clef.handle(State(Wrong()), [_item(f"Ann saw {MADE_UP}.")], _params(JudgeClefParams()))
    _says_nothing_of_the_text(result["error"])


def test_a_text_without_a_word_is_not_sent() -> None:
    """It has nothing left, and the model is not asked."""
    server = _Server("")
    assert "outputs" in _listed(server, " \n", VllmParams()) and server.asked == []


class _Clef:
    """Stands in for the decision model: a piece with `Zoe` holds a person, with a probability of 0.6."""

    def __init__(self) -> None:
        self.read: list[str] = []

    def ask(self, state: str, questions: Any, limit: int) -> Asked:  # noqa: ANN401
        self.read.append(state)
        chance = {q["name"]: 0.6 if q["name"] == "PERSON" and "Zoe" in state else 0.02 for q in questions}
        return Asked({n: {"true": p, "false": 1 - p} for n, p in chance.items()}, 1, 1, limit)


def test_clef_gives_the_pieces_that_may_hold_something_with_the_probability() -> None:
    """The model reads each piece with neutral words for the placeholders; a row is the piece in the text as given."""
    text, model = "[NAME] came home. Then Zoe left us.", _Clef()
    [result] = clef.handle(State(model), [_item(text)], _params(JudgeClefParams(piece_words=4)))
    assert model.read == ["Somebody came home.", "Then Zoe left us."]
    left = _spans(result["outputs"]["left"])
    assert [text[a:b] for a, b in zip(left.start, left.end, strict=True)] == ["Then Zoe left us."]
    assert left.label.tolist() == ["PERSON"] and left.score is not None and left.score.tolist() == [0.6]
    assert result["outputs"]["reasons"]["cause"] == "not-measured"
    decoded(REGISTRY.spec("text.judge_masking"), result["outputs"])  # as the runtime reads it


def test_a_kind_is_a_row_from_an_even_chance_unless_another_cut_is_asked() -> None:
    """The packaged cut is 0.5."""
    assert JudgeClefParams().least_probability == 0.5


def test_every_kind_of_every_piece_is_a_row_when_no_probability_is_asked_for() -> None:
    """With a least probability of 0 nothing is left out."""
    given = JudgeClefParams(least_probability=0)
    [result] = clef.handle(State(_Clef()), [_item("Zoe left.")], _params(given))
    kinds = [kind.name for kind in JudgeMaskingParams().kinds]
    assert _spans(result["outputs"]["left"]).label.tolist() == kinds


def test_the_kinds_have_the_names_of_the_categories_of_pii_spans() -> None:
    """A row of `left` is named as `text.pii_spans` names the same thing."""
    assert {k.name for k in JudgeMaskingParams().kinds} < {c.name for c in packaged_profile().categories}


def test_kinds_that_repeat_a_name_are_refused() -> None:
    """Each kind is asked about once, by its name."""
    kind = JudgeMaskingParams().kinds[0]
    with pytest.raises(ValueError, match="repeat a name"):
        JudgeMaskingParams(kinds=(kind, kind))


@pytest.mark.parametrize("pattern", ["[", "x*"])
def test_a_placeholder_that_matches_nothing_or_is_no_pattern_is_refused(pattern: str) -> None:
    """The pattern is checked when the call is made."""
    with pytest.raises(ValueError, match="placeholder"):
        JudgeMaskingParams(placeholder=pattern)
