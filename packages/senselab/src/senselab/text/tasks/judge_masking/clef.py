"""Worker of backend `clef` of `text.judge_masking`: the decision model asked one question per kind about each piece."""

from collections.abc import Mapping
from typing import Any

import numpy

from senselab.text.tasks.decide.clef import load
from senselab.text.tasks.decide.engine import State, answered
from senselab.text.tasks.judge_masking.engine import NO_REASONS, each_text, neutral, pieces, spans_of

__all__ = ["WORKER_MODULE", "handle", "load"]

WORKER_MODULE = "senselab.text.tasks.judge_masking.clef"


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"left", "reasons"}}` per item, or its typed fault; an empty text is not asked."""
    given = params["backend_params"]
    questions = [
        {"name": kind["name"], "type": "noul", "instructions": kind["question"], "criteria": None}
        for kind in params["kinds"]
    ]

    def judged(text: Mapping[str, Any]) -> dict[str, Any]:
        rows = []
        for start, end in pieces(text["content"], given["piece_words"]):
            piece = neutral(
                text["content"][start:end], params["placeholder"], given["stand_ins"], given["other_stand_in"]
            )
            said = answered(questions, state.model.ask(piece, questions, given["max_input_tokens"]))["probabilities"]
            for kind, option, chance in zip(said["question"], said["option"], said["probability"], strict=True):
                if option == "true" and chance >= given["least_probability"]:
                    rows.append((start, end, str(kind), float(chance)))
        left = spans_of(text, [(start, end) for start, end, _, _ in rows], [kind for _, _, kind, _ in rows])
        left["score"] = numpy.array([chance for *_, chance in rows], dtype=numpy.float64)
        return {"left": left, "reasons": NO_REASONS}

    return each_text(items, params, judged)
