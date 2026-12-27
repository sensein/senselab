"""Worker of backend `vllm` of `text.dialogue_acts`: utterances labelled by a language model a `VllmServer` serves.

Runs in the calling process. `load` takes the running server in `init["server"]` (or `"stub": True` for the stub
model). Each request asks for the acts of consecutive utterances, shown with the ones before them.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from senselab_worker.notes import validation

from senselab.text.tasks.conversation.contributions import Utterance
from senselab.text.tasks.conversation.dialogue_acts import (
    ACT_SETTINGS,
    ACTS,
    BACKCHANNEL,
    UNLABELLED,
    Label,
    handle_with,
)
from senselab.text.tasks.conversation.lexicon import Lexicon
from senselab.text.tasks.conversation.settings import CONTENT, lexicon_notes
from senselab.text.tasks.pii_spans import vllm

WORKER_MODULE = "senselab.text.tasks.conversation.dialogue_acts_vllm"
_ASKED = "Label these utterances: "
_FORMAT = (
    'Answer with one JSON object and nothing else: {"acts": [{"utterance": <its number>, "act": <one of the acts>, '
    '"confidence": <your confidence, a number from 0 to 1>}]}, one entry for each utterance you are asked for.'
)


INVALID, CUT_OFF = "invalid_replies", "cut_off"
"""The counts in a result's provenance: replies no act was taken from, and those of them that were cut off."""


class InvalidReply(ValueError):  # noqa: N818 - the model's answer
    """An answer that does not give each utterance asked for one act and its confidence."""


class CutOff(InvalidReply):
    """An answer that ended at the token limit; what it lacks is not in it."""


def build_prompt(shown: Mapping[int, Utterance], asked: Sequence[int], names: Mapping[Any, str]) -> str:
    """Return the prompt asking for the acts of utterances `asked` of `shown`, numbered, `names` for the speakers."""
    acts = "\n".join(["Acts:"] + [f"- {name}: {what}" for name, what in ACTS.items()])
    lines = "\n".join(f"{i} {names[u.speaker]}: {' '.join(w.text for w in u.words)}" for i, u in shown.items())
    return "\n\n".join(
        [
            ACT_SETTINGS["instruction"],
            acts,
            _FORMAT,
            f"<transcript>\n{lines}\n</transcript>",
            _ASKED + ", ".join(str(i) for i in asked),
        ]
    )


def parse(completion: str, asked: Sequence[int]) -> dict[int, Label]:
    """Return the label of each utterance in `asked` from the model's answer.

    Raises:
        InvalidReply: the answer is not the JSON object asked for, names an act that is not one or a confidence that
            is not a number from 0 to 1, or does not label each utterance in `asked` once.
    """
    try:
        answer, _ = json.JSONDecoder().raw_decode(completion[max(completion.find("{"), 0) :])
        entries = [(e["utterance"], e["act"], e["confidence"]) for e in answer["acts"]]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise InvalidReply(f"the answer is not the object of acts asked for ({type(exc).__name__})") from exc
    if any(type(i) is not int for i, _, _ in entries) or sorted(i for i, _, _ in entries) != sorted(asked):
        raise InvalidReply(f"the answer does not label each of the {len(asked)} utterances asked for once")
    for i, act, confidence in entries:
        if not isinstance(act, str) or act not in ACTS:
            raise InvalidReply(f"the answer gives utterance {i} an act that is not one of {list(ACTS)}")
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise InvalidReply(f"the answer gives utterance {i} a confidence that is not a number from 0 to 1")
    return {i: (act, float(confidence)) for i, act, confidence in entries}


class StubModel:
    """The fake stack's model: every utterance asked for is a statement."""

    def generate(self, prompt: str) -> str:
        """Return the JSON answer to `prompt`."""
        asked = [int(n) for n in re.findall(r"\d+", prompt.rsplit(_ASKED, 1)[1])]
        return json.dumps({"acts": [{"utterance": i, "act": "statement", "confidence": 0.5} for i in asked]})


class WholeAnswers:
    """The served model, whose answer counts only when it ended by itself."""

    def __init__(self, served: vllm.ServerModel) -> None:
        """Hold the `served` model."""
        self.served = served

    def generate(self, prompt: str) -> str:
        """Return the answer to `prompt`.

        Raises:
            CutOff: the answer was cut off at the token limit.
        """
        text, cut_off = self.served.answer(prompt)
        if cut_off:
            raise CutOff
        return text


def load(init: Mapping[str, Any]) -> Any:  # noqa: ANN401 - a StubModel or WholeAnswers
    """Return the model from `init`, which is that of the `vllm` backend of `text.pii_spans`."""
    state = vllm.load(init)
    return StubModel() if init.get("stub") else WholeAnswers(state.model)


def label(
    utterances: Sequence[Utterance],
    per_request: int,
    context: int,
    model: Any,  # noqa: ANN401 - a StubModel or WholeAnswers
    counts: dict[str, int],
) -> list[Label]:
    """Return the act of each utterance, given in start order: a backchannel's as it is, the others' from `model`.

    An invalid reply leaves all the utterances it was asked for `UNLABELLED` and is added to `counts`; it is neither
    repaired nor asked for again.
    """
    speakers = dict.fromkeys(u.speaker for u in utterances)
    names = {speaker: f"S{i}" for i, speaker in enumerate(speakers, 1)}
    asked = [i for i, u in enumerate(utterances) if not u.backchannel]
    found: dict[int, Label] = {}
    for at in range(0, len(asked), per_request):
        batch = asked[at : at + per_request]
        shown = {i: utterances[i] for i in range(max(0, batch[0] - context), batch[-1] + 1)}
        try:
            found |= parse(model.generate(build_prompt(shown, batch, names)), batch)
        except InvalidReply as exc:
            counts[INVALID] += 1
            counts[CUT_OFF] += isinstance(exc, CutOff)
            found |= dict.fromkeys(batch, UNLABELLED)
    return [found.get(i, BACKCHANNEL) for i in range(len(utterances))]


def handle(state: Any, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ANN401
    """Return one `{"outputs": {...}, "notes": [..., <validation>]}` per item, or its error."""
    tuning = {name: ACT_SETTINGS[name] for name in ("utterances_per_request", "context_utterances")}
    tuning |= params.get("backend_params") or {}

    def handled(item: dict[str, Any]) -> dict[str, Any]:
        counts = {INVALID: 0, CUT_OFF: 0}

        def ask(utterances: Sequence[Utterance], lexicon: Lexicon) -> list[Label]:  # noqa: ARG001 - a `Labeller`
            return label(utterances, tuning["utterances_per_request"], tuning["context_utterances"], state, counts)

        [result] = handle_with(ask, [item], params, lexicon_notes("text.dialogue_acts", *CONTENT))
        if "outputs" not in result:
            return result
        return {**result, "notes": [*result.get("notes", ()), validation("vllm", counts)]}

    return [handled(item) for item in items]
