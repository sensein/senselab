"""The task `text.decide`: the probability of each answer to typed questions about a text."""

from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Text

from senselab.text.tasks.decide.questions import Question, named_once


class DecideParams(TaskParams):
    """Params of `text.decide`: the `questions`, and the `names` of the texts when there are several."""

    questions: tuple[Question, ...] = Field(
        min_length=1,
        description="The questions, all answered in one pass over the texts. The model reads them in this order, and "
        "each can change the answers to the others.",
        examples=[[{"name": "outage", "type": "noul", "instructions": "Is a service down?"}]],
        json_schema_extra={"contract_probe": [{"name": "probe", "type": "noul"}]},
    )
    names: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="A name for each of `texts`, in order, which the model reads with it; it reads them sorted by "
        "name. Left out, there is one text, and it is read as it is.",
        examples=[["message", "reply"]],
    )

    @model_validator(mode="after")
    def _names_each_once(self) -> "DecideParams":
        named_once(self.questions)
        if self.names is not None and (len(set(self.names)) != len(self.names) or not all(self.names)):
            raise ValueError(f"names are given once each and are not empty, got {list(self.names)}")
        return self


@task(name="text.decide", version="1", kind="transform", by_position=("texts",))
class Decide:
    """Answer typed questions about a text, or about several named texts, with a probability for each answer.

    `probabilities` is a row per option of each question, and those of a question sum to 1. `answers` is the most
    probable option of each question; options that share the highest probability are a row each. `levels` is, for each
    `score`, the `expected_level`: the mean of its levels, counted from 0, weighted by their probabilities. No
    threshold is applied and nothing is decided. `size` is the tokens of the texts, those of the whole input, and the
    most that are taken: an input over that is refused, never cut. Text without a word is refused.
    """

    inputs = {"texts": list[Text]}
    outputs = {
        "probabilities": OptionProbabilities,
        "answers": OptionProbabilities,
        "levels": Intervals,
        "size": Intervals,
    }
    Params = DecideParams
