"""Worker of backends `clef` and `clef-flash` of `text.decide`: a decision model asked all questions in one pass.

The model's repository holds the code that runs it, loaded from the snapshot at the pinned commit. That code cuts a
long state without saying so, so the whole input is encoded and counted here first. `load` takes the pinned model in
`init["model"]` (or `"stub": True`). `torch` loads when the model is built.
"""

import sys
from collections.abc import Mapping, Sequence
from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.text.tasks.decide.engine import Asked, State, StubModel, handle, within
from senselab.text.tasks.model_code import SDPA, imported, refuse_unread

__all__ = ["FLASH_MODEL_ID", "MODEL_ID", "WORKER_MODULE", "Clef", "handle", "load"]

MODEL_ID = "Cloudflare/clef"
FLASH_MODEL_ID = "Cloudflare/clef-flash"
WORKER_MODULE = "senselab.text.tasks.decide.clef"
ENTRY = "joint_schema_model"
"""The module of the model's repository that loads and asks it."""
REVIEWED_COMMITS = {
    MODEL_ID: frozenset({"171287b2571042abec9e7b99752aee58216b0ed0"}),
    FLASH_MODEL_ID: frozenset({"22b75507981345858dd152fbd9a6f8c0c4068b0a"}),
}
"""The commits of the model repositories whose code has been read."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def control_tokens(tokenizer: Any) -> frozenset[int]:  # noqa: ANN401 - a transformers tokenizer
    """Return the ids of the special tokens of `tokenizer`: those it names, and every added token marked special."""
    marked = (i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
    return frozenset([*tokenizer.all_special_ids, *marked])


class Clef:
    """The model and its decision head, loaded by the code of its pinned repository."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the snapshot at the model's commit, import its loader from it and load the weights.

        Raises:
            ValueError: the commit is not one of `REVIEWED_COMMITS`.
            PrecisionMismatch: the model does not run in `dtype`.
        """
        refuse_unread(model, REVIEWED_COMMITS)
        self.module, snapshot = imported(model, ENTRY)
        import torch  # noqa: PLC0415 - loads when the model is built

        self.torch, self.device = torch, torch.device(device)
        self.model, processor = self.module.load_release_model(
            snapshot, device=device, dtype=getattr(torch, dtype), attn_implementation=SDPA
        )
        self.tokenizer = processor.tokenizer
        check_module(self.model, dtype, str(model["id"]), quantized=False)

    def ask(self, state: str | Mapping[str, str], questions: Sequence[Mapping[str, Any]], limit: int) -> Asked:
        """Return the probability of each option of `questions` about `state`.

        Raises:
            ContentFault: the text holds a control token of the model, or the input is over `limit` tokens.
        """
        text_tokens = self.tokenizer(self.module.render(state), add_special_tokens=False).input_ids
        if set(text_tokens) & control_tokens(self.tokenizer):
            raise ContentFault("the text holds a control token of the model, such as <|im_end|>, so it is not asked")
        fields = {
            q["name"]: {"type": q["type"], "instructions": q.get("instructions"), "criteria": q.get("criteria")}
            for q in questions
        }
        record = self.module.encode_record(
            self.tokenizer, {"state": state, "questions": fields}, max_length=sys.maxsize
        )
        within(len(text_tokens), len(record.input_ids), limit)
        batch = self.module.collate_records([record], self.tokenizer.pad_token_id, self.device)
        with self.torch.inference_mode():
            [logits] = self.model(batch)
        if len(logits) != len(record.questions):
            raise ContentFault(f"the model answered {len(logits)} questions, not the {len(record.questions)} asked")
        found = {
            question.question_id: dict(zip(question.option_ids, row.double().softmax(-1).tolist(), strict=True))
            for question, row in zip(record.questions, logits, strict=True)
        }
        return Asked(found, len(text_tokens), len(record.input_ids), limit)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, `device` and `dtype`, or `stub`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "clef")
    if model is None:
        return State(StubModel())
    return State(Clef(model, str(init.get("device", "cpu")), str(init["dtype"])))
