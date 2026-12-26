"""`text.dialogue_acts`: an act per utterance, by rules or by a served language model, and one per turn."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conversation_fixture import Line, column, of, run, said
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.text.tasks.conversation import dialogue_acts_rules, dialogue_acts_vllm
from senselab.text.tasks.conversation.dialogue_acts import ACTS
from senselab.text.tasks.conversation.dialogue_acts_rules import CONFIDENCES, RULES
from senselab.text.tasks.conversation.dialogue_acts_vllm_backend import VllmParams
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.catalogue import UnknownModel
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.keys import SINGLE, fixed_formation
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_worker.faults import ContentFault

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

    def __init__(self, answer: str | None = None) -> None:
        self.answer, self.prompts = answer, list[str]()

    def generate(self, prompt: str) -> str:
        """Return the fixed answer, else a directive for each utterance asked for."""
        self.prompts.append(prompt)
        asked = [int(n) for n in re.findall(r"\d+", prompt.splitlines()[-1])]
        entries = [{"utterance": i, "act": "directive", "confidence": 0.8} for i in asked]
        return self.answer or f"Here: {json.dumps({'acts': entries})}"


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


@pytest.mark.logic
@pytest.mark.parametrize(
    ("answer", "why"),
    [
        ("no idea about word0", "not the object"),
        ('{"acts": 3}', "not the object"),
        ('{"acts": []}', "once"),
        ('{"acts": [{"utterance": true, "act": "statement", "confidence": 1}]}', "once"),
        ('{"acts": [{"utterance": 0, "act": "word0", "confidence": 1}]}', "act that is not one"),
        ('{"acts": [{"utterance": 0, "act": "statement", "confidence": 1.5}]}', "number from 0 to 1"),
        ('{"acts": [{"utterance": 0, "act": "statement", "confidence": NaN}]}', "number from 0 to 1"),
    ],
)
def test_an_answer_that_is_not_what_was_asked_is_a_content_fault(answer: str, why: str) -> None:
    """No rule stands in for a bad answer, and the message quotes no words of the conversation."""
    with pytest.raises(ContentFault, match=why) as raised:
        run(dialogue_acts_vllm, said(TALK[0]), _Model(answer))
    assert "word0" not in str(raised.value)


class _Server:
    """A server whose every reply is `content`, ended for `finish_reason`; it keeps what it was sent."""

    def __init__(self, content: str, finish_reason: str) -> None:
        self.body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
        self.sent: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], *, sampling: dict[str, Any]) -> SimpleNamespace:  # noqa: ARG002
        self.sent.append(sampling)
        return SimpleNamespace(body=self.body)


@pytest.mark.logic
def test_a_reply_cut_off_at_the_token_limit_is_refused_and_not_asked_again() -> None:
    """It is named as cut off even when the object in it is whole, and the request holds no schema."""
    whole = '{"acts": [{"utterance": 0, "act": "directive", "confidence": 0.8}]}'
    model = {"source": "hf", "id": "org/model", "identity": "0" * 40}

    def asked(server: _Server) -> dict[str, Any]:
        return run(dialogue_acts_vllm, said(TALK[0]), dialogue_acts_vllm.load({"model": model, "server": server}))

    ended = _Server(whole, "stop")
    assert asked(ended)["acts"].label.tolist() == ["directive"]
    assert [sorted(s) for s in ended.sent] == [["max_tokens", "temperature"]]
    for content in (whole, whole[:30]):
        cut = _Server(content, "length")
        with pytest.raises(ContentFault, match="cut off"):
            asked(cut)
        assert len(cut.sent) == 1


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
    model = {"source": "hf", "id": "org/model", "identity": "0" * 40}
    with pytest.raises(ValueError, match="server"):
        dialogue_acts_vllm.load({"model": model})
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
