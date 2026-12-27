"""`text.dialogue_acts`: an act per utterance, by rules or by a served language model, and one per turn."""

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from conversation_fixture import Line, column, of, run, said
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.text.tasks.conversation import dialogue_acts_rules, dialogue_acts_vllm
from senselab.text.tasks.conversation.dialogue_acts import ACTS, MISSING
from senselab.text.tasks.conversation.dialogue_acts_rules import CONFIDENCES, RULES
from senselab.text.tasks.conversation.dialogue_acts_vllm_backend import VllmParams
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.catalogue import UnknownModel
from senselab_core.runtime.execution.absence import AbsentCauses
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.keys import SINGLE, fixed_formation
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution

LONG = "I grew up in a small town by the coast and we moved"


def _acts(*lines: Line, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    return run(dialogue_acts_rules, said(*lines), **params)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "act"),
    [
        ("What do you do for work?", "wh_question"),
        ("so where did you grow up", "wh_question"),
        ("And you went there for what?", "wh_question"),
        ("Do you have any siblings?", "yes_no_question"),
        ("You moved here last year?", "declarative_question"),
        ("Could you tell me about it?", "directive"),
        ("Tell me about your town.", "directive"),
        ("Close the door please now.", "directive"),
        ("Thank you for coming.", "thanking"),
        ("I am sorry about that.", "apology"),
        ("Hello there everyone.", "greeting_closing"),
        ("It was nice talking today.", "greeting_closing"),
        ("No I went alone.", "disagreement"),
        ("I agree with all of it.", "agreement"),
        ("Okay.", "backchannel"),
        ("Um.", "statement"),
        ("The town was small.", "statement"),
    ],
)
def test_a_rule_reads_the_opening_the_cues_and_the_punctuation(text: str, act: str) -> None:
    """One utterance alone, by the first rule that holds."""
    assert _acts(("A", 0.0, 2.0, text))["acts"].label.tolist() == [act]


RULE_CASES = {
    "wh_question": "What do you do for work?",
    "wh_question_unmarked": "so where did you grow up",
    "wh_question_inside": "And you went there for what?",
    "directive_opening": "Could you tell me about it?",
    "directive_word": "Close the door please now.",
    "yes_no_question": "Do you have any siblings?",
    "yes_no_question_unmarked": "do you have any siblings",
    "declarative_question": "You moved here last year?",
    "thanking": "Thank you for coming.",
    "apology": "I am sorry about that.",
    "greeting_closing": "Hello there everyone.",
    "disagreement_bare": "No.",
    "disagreement": "No I went alone.",
    "agreement": "I agree with all of it.",
    "backchannel": "Okay.",
    "backchannel_filler": "Hmm.",
    "statement": "The town was small.",
    "statement_filler": "Um.",
}


@pytest.mark.logic
@pytest.mark.parametrize("rule", sorted(CONFIDENCES))
def test_each_rule_has_the_confidence_the_data_gives_it(rule: str) -> None:
    """One utterance per rule in the data; the one after a question is the second of two."""
    lines: list[Line] = [("B", 2.0, 4.0, RULE_CASES.get(rule, "Yes."))]
    if rule == "agreement_after_question":
        lines.insert(0, ("A", 0.0, 1.5, "Do you like your job?"))
    assert column(_acts(*lines)["acts"], "confidence")[-1] == CONFIDENCES[rule]


@pytest.mark.logic
def test_the_data_says_how_long_a_bare_response_is() -> None:
    """The same word is a backchannel said as often as the limit and a statement said once more."""
    longest = RULES["response_max_words"]
    found = [_acts(("A", 0.0, 2.0, " ".join(["okay"] * n)))["acts"].label.tolist() for n in (longest, longest + 1)]
    assert found == [["backchannel"], ["statement"]]


@pytest.mark.logic
def test_a_bare_yes_agrees_after_a_question_and_a_backchannel_keeps_its_act() -> None:
    """The act before it, by another speaker, tells an answer from a response; `turns` marks who asked."""
    out = _acts(
        ("A", 0.0, 1.5, "Do you like your job?"),
        ("B", 1.8, 2.1, "Yes."),
        ("A", 2.5, 4.0, "The town was small"),
        ("A", 4.3, 7.5, LONG),
        ("B", 5.0, 5.3, "yeah"),
    )
    assert out["acts"].label.tolist() == ["yes_no_question", "agreement", "statement", "backchannel"]
    assert column(out["acts"], "confidence")[-1] == 0.9 and column(out["acts"], "turn") == [0, 1, 2, 3]
    assert column(out["turns"], "ends_in_question") == [1, 0, 0, 0] and "embedded" in out["turns"].value_names
    a = of(out["by_speaker"], "A")
    assert (a["questions"], a["yes_no_question"], a["statement"], a["questions_per_min"]) == (1, 1, 1, 8)


@pytest.mark.logic
def test_the_act_of_a_turn_that_says_something_is_not_its_opening_response() -> None:
    """A response leads a turn only when nothing after it holds enough content words; a question leads any."""
    answer = ("B", 0.0, 2.0, "Sure. I work as a nurse.")
    assert _acts(answer)["acts"].label.tolist() == ["backchannel", "statement"]
    assert _acts(answer)["turn_acts"].label.tolist() == ["statement"]
    assert _acts(answer, substantive_min_words=3)["turn_acts"].label.tolist() == ["backchannel"]
    asked = _acts(("A", 0.0, 3.0, "I work as a nurse. What do you do?"))
    assert asked["turn_acts"].label.tolist() == ["wh_question"]


class _Model:
    """A served model that calls every utterance asked for a directive, keeping the prompts."""

    def __init__(self) -> None:
        self.prompts = list[str]()

    def generate(self, prompt: str) -> str:
        """Return a directive for each utterance asked for."""
        self.prompts.append(prompt)
        asked = [int(n) for n in re.findall(r"\d+", prompt.splitlines()[-1])]
        entries = [{"utterance": i, "act": "directive", "confidence": 0.8} for i in asked]
        return f"Here: {json.dumps({'acts': entries})}"


TALK = [("AB"[i % 2], float(i), i + 0.9, f"word{i} coast town.") for i in range(5)]


@pytest.mark.logic
def test_a_served_model_labels_the_utterances_in_requests_of_a_set_size_with_context() -> None:
    """Five utterances two at a time are three requests, each showing one earlier utterance."""
    model = _Model()
    tuning = {"utterances_per_request": 2, "context_utterances": 1}
    out = run(dialogue_acts_vllm, said(*TALK), model, backend_params=tuning)
    assert out["acts"].label.tolist() == ["directive"] * 5 and column(out["acts"], "confidence") == [0.8] * 5
    assert [p.splitlines()[-1].rsplit(": ")[-1] for p in model.prompts] == ["0, 1", "2, 3", "4"]
    assert [re.findall(r"word\d", p) for p in model.prompts] == [
        ["word0", "word1"],
        ["word1", "word2", "word3"],
        ["word3", "word4"],
    ]
    assert all(f"- {act}: " in p for act in ACTS for p in model.prompts)


@pytest.mark.logic
def test_a_served_model_is_not_asked_about_a_backchannel() -> None:
    """A backchannel is shown as context and keeps the act its unit has."""
    model = _Model()
    out = run(dialogue_acts_vllm, said(("A", 0.0, 6.0, LONG), ("B", 1.0, 1.3, "mm-hm")), model)
    assert out["acts"].label.tolist() == ["directive", "backchannel"]
    assert model.prompts[0].splitlines()[-1].endswith(": 0")


class _Server:
    """Answers as `_Model`; reply `bad` holds `answer` when given and ended for `finish`."""

    def __init__(self, bad: int | None = None, answer: str | None = None, finish: str = "length") -> None:
        self.model, self.bad, self.answer, self.finish = _Model(), bad, answer, finish
        self.sent: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], *, sampling: dict[str, Any]) -> SimpleNamespace:
        bad = len(self.sent) == self.bad
        self.sent.append(sampling)
        whole = self.model.generate(messages[0]["content"])
        content = self.answer if bad and self.answer else whole
        choice = {"message": {"content": content}, "finish_reason": self.finish if bad else "stop"}
        return SimpleNamespace(body={"choices": [choice]})


def _result(server: Any, *lines: Line) -> dict[str, Any]:  # noqa: ANN401
    """Return the worker's result for the conversation `lines`, asked two utterances at a time."""
    model = {"source": "hf", "id": "org/model", "identity": "0" * 40, "precision": "w4a16"}
    state = dialogue_acts_vllm.load({"model": model, "dtype": "bfloat16", "server": server})
    item = {"id": "a", "inputs": {port: wire_form(value, READER) for port, value in said(*lines).items()}}
    [result] = dialogue_acts_vllm.handle(state, [item], {"backend_params": {"utterances_per_request": 2}})
    return result


def _asked(server: _Server, *lines: Line) -> dict[str, Any]:
    return {port: from_wire_form(value) for port, value in _result(server, *lines)["outputs"].items()}


def _entries(*entries: tuple[object, object, object]) -> str:
    return json.dumps({"acts": [{"utterance": i, "act": act, "confidence": c} for i, act, c in entries]})


GOOD = (2, "directive", 0.8)


def _second_reply_is_not_used(server: _Server, cut_off: int) -> None:
    """The two utterances it was asked for have no act, the others keep theirs, and nothing is asked again."""
    result = _result(server, *TALK)
    acts = from_wire_form(result["outputs"]["acts"])
    assert isinstance(acts, Intervals)
    assert acts.label.tolist() == ["directive", "directive", MISSING, MISSING, "directive"]
    assert numpy.isnan(column(acts, "confidence")).tolist() == [False, False, True, True, False]
    assert len(server.sent) == 3
    counted = {"backend": "vllm", "counts": {"invalid_replies": 1, "cut_off": cut_off}}
    assert [n for n in result["notes"] if "counts" in n] == [counted]


@pytest.mark.logic
@pytest.mark.parametrize("answer", [None, _entries(GOOD)[:-8]], ids=["whole", "broken"])
def test_a_reply_cut_off_at_the_token_limit_leaves_its_utterances_without_an_act(answer: str | None) -> None:
    """All it was asked for, even when the object in it is whole; the request constrains no schema."""
    server = _Server(1, answer)
    _second_reply_is_not_used(server, cut_off=1)
    assert [sorted(s) for s in server.sent] == [["max_tokens", "temperature"]] * 3


@pytest.mark.logic
@pytest.mark.parametrize(
    "answer",
    [
        pytest.param("no idea about it", id="no-object"),
        pytest.param(_entries(GOOD, (3, "statement", 1))[:-8], id="broken-object"),
        pytest.param('{"acts": ' * 100_000, id="endless-nesting"),
        pytest.param('{"acts": 3}', id="no-list"),
        pytest.param('{"acts": [{"utterance": 2, "act": "directive"}]}', id="no-confidence"),
        pytest.param(_entries(GOOD), id="utterance-missing"),
        pytest.param(_entries(GOOD, GOOD, (3, "statement", 1)), id="utterance-twice"),
        pytest.param(_entries(GOOD, (4, "statement", 1)), id="utterance-not-asked"),
        pytest.param(_entries(GOOD, ("3", "statement", 1)), id="utterance-no-number"),
        pytest.param(_entries(GOOD, (3, "monologue", 1)), id="unknown-act"),
        pytest.param(_entries(GOOD, (3, ["statement"], 1)), id="act-no-name"),
        pytest.param(_entries(GOOD, (3, "statement", 1.5)), id="confidence-over-1"),
        pytest.param(_entries(GOOD, (3, "statement", float("nan"))), id="confidence-nan"),
        pytest.param(_entries(GOOD, (3, "statement", "high")), id="confidence-no-number"),
    ],
)
def test_a_malformed_reply_leaves_its_utterances_without_an_act(answer: str) -> None:
    """No rule stands in for it and the good entries beside the bad one are not used."""
    _second_reply_is_not_used(_Server(1, answer, "stop"), cut_off=0)


@pytest.mark.logic
def test_a_run_whose_replies_are_all_valid_counts_none() -> None:
    """The counts are there on every result."""
    [note] = [n for n in _result(_Server(), *TALK)["notes"] if "counts" in n]
    assert note["counts"] == {"invalid_replies": 0, "cut_off": 0}


@pytest.mark.logic
@pytest.mark.parametrize("fault", [ConnectionError("gone"), {"error": "no completion"}], ids=["request", "body"])
def test_a_fault_of_the_server_stays_a_fault(fault: Exception | dict[str, str]) -> None:
    """Only what a reply says is judged: a failed request, or a body without a completion, fails the item."""

    class Failing(_Server):
        def chat(self, messages: list[dict[str, Any]], *, sampling: dict[str, Any]) -> SimpleNamespace:  # noqa: ARG002
            if isinstance(fault, Exception):
                raise fault
            return SimpleNamespace(body=fault)

    result = _result(Failing(), *TALK)
    assert "outputs" not in result and isinstance(result["error"], ConnectionError | ValueError)


@pytest.mark.logic
def test_what_follows_from_an_utterance_without_an_act_is_missing_too() -> None:
    """Its turn's act, whether that turn ends in a question, and its speaker's counts; the others' are as they were."""
    lines = [("A", 0.0, 2.0, "word0 coast. word1 town."), ("B", 3.0, 4.0, "word2 coast."), ("B", 9.0, 9.9, "word3.")]
    whole, cut = _asked(_Server(), *lines), _asked(_Server(1), *lines)
    assert whole["acts"].label.tolist() == ["directive"] * 4
    assert cut["turn_acts"].label.tolist() == ["directive", *[MISSING] * (len(cut["turn_acts"].label) - 1)]
    ends = column(cut["turns"], "ends_in_question")
    assert ends[0] == 0 and all(map(math.isnan, ends[1:]))
    assert of(cut["by_speaker"], "A") == of(whole["by_speaker"], "A")
    assert all(map(math.isnan, of(cut["by_speaker"], "B").values()))


@pytest.mark.logic
def test_the_cause_of_a_missing_act_is_one_of_the_vocabulary() -> None:
    """The label is `<class>:<cause>`, as `signal.place` writes an absence."""
    kind, cause = MISSING.split(":")
    causes = AbsentCauses.load_default()
    assert kind == "content" and cause in causes.content


@pytest.mark.logic
def test_the_rules_run_unless_a_call_names_the_served_model() -> None:
    """The task has no default model, and the catalogue's served model lists it; the backend params are checked."""
    with pytest.raises(UnknownModel):
        CATALOGUE.default("text.dialogue_acts")
    [entry] = [e for e in CATALOGUE.entries if "text.dialogue_acts" in e.tasks]
    spec, profile = PACKAGED.registry.spec("text.dialogue_acts"), ExecutionProfile.load()
    named = [
        resolve_execution(spec, e, profile, None, PACKAGED.registry, CATALOGUE).backend.name for e in (None, entry)
    ]
    assert named == ["rules", "vllm"]
    with pytest.raises(ValueError, match="utterances_per_request"):
        VllmParams(utterances_per_request=0)


@pytest.mark.logic
def test_the_served_model_is_sent_one_conversation_per_request() -> None:
    """The backend declares it, whatever the catalogue records, and a plan and a run name the formation alike."""
    [spec] = [b for b in PACKAGED.registry.backends("text.dialogue_acts") if b.name == "vllm"]
    assert fixed_formation(spec, PACKAGED.registry.spec("text.dialogue_acts")) == SINGLE


@pytest.mark.logic
def test_a_worker_with_a_model_needs_its_server() -> None:
    """The backend asks a running server and starts none; the stub needs neither."""
    model = {"source": "hf", "id": "org/model", "identity": "0" * 40, "precision": "w4a16"}
    with pytest.raises(ValueError, match="server"):
        dialogue_acts_vllm.load({"model": model, "dtype": "bfloat16"})
    assert isinstance(dialogue_acts_vllm.load({"stub": True}), dialogue_acts_vllm.StubModel)


@pytest.mark.limits
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.network
@pytest.mark.vllm_server(starts=1)
def test_the_served_model_labels_a_conversation_longer_than_a_request(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile], record_property: Callable[[str, object], None]
) -> None:
    """On the site profile's card the pinned model labels every utterance, the plain cases as anyone would."""
    [entry] = [e for e in CATALOGUE.entries if "text.dialogue_acts" in e.tasks]
    talk = [
        ("What do you do for work?", {"wh_question"}),
        ("I work as a nurse in the city hospital.", {"statement"}),
        ("Do you like working there?", {"yes_no_question"}),
        ("Yes.", {"agreement"}),
        ("Please tell me about a normal day.", {"directive"}),
        ("I start early and see twenty patients.", {"statement"}),
        ("Thank you so much for your time.", {"thanking"}),
        ("Goodbye and take care.", {"greeting_closing"}),
    ]
    lines = [("AB"[i % 2], 3.0 * i, 3.0 * i + 2, text) for i, (text, _) in enumerate(talk * 4)]
    profile = site_profile({"stack_preferences": {"text.dialogue_acts": ["vllm"]}})
    asked = TaskCall.model_validate(
        {"task": "text.dialogue_acts", "inputs": said(*lines), "model": f"{entry.id}@{entry.revision}", "params": {}}
    )
    with PoolSession(profile, tmp_path / "pool", tmp_path / "results") as session:
        result = call(asked, profile=profile, session=session)
    acts = result.outputs["acts"]
    assert isinstance(acts, Intervals) and result.placement.backend.name == "vllm"
    wrong = [(text, str(act)) for (text, allowed), act in zip(talk * 4, acts.label, strict=True) if act not in allowed]
    record_property("wrong_acts", json.dumps(wrong))
    print(f"{len(wrong)} of {len(lines)} acts wrong: {wrong}")
    assert len(acts.label) == len(lines) and len(wrong) <= len(lines) // 4, wrong
