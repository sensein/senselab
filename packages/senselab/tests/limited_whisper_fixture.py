"""A pipeline for the `transformers` worker whose model stops at the token limit on long recordings."""

from types import SimpleNamespace
from typing import Any

import numpy
from senselab.audio.tasks.speech_to_text import huggingface as hf

END = 50257
"""The end token of the multilingual Whisper models."""


class Limited:
    """The stub pipeline with a model that ends by itself on recordings of at most `most` samples, and no others."""

    feature_extractor = hf.StubPipeline.feature_extractor
    device: Any = None

    def __init__(self, most: int) -> None:
        """Hold the longest recording whose decode ends."""
        config = SimpleNamespace(eos_token_id=END, no_timestamps_token_id=50364, is_multilingual=False)
        self.model = SimpleNamespace(
            generate=self._generate,
            generation_config=config,
            config=hf.StubPipeline.model.config,
            parameters=hf.StubPipeline.model.parameters,
        )
        self.most = most

    def _generate(self, sizes: list[int], **flags: bool) -> Any:  # noqa: ANN401 - a ModelOutput
        rows = numpy.array([[0, 1, 2 if n > self.most else END] for n in sizes])
        return SimpleNamespace(sequences=rows)

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
        """Decode each recording and answer as the stub."""
        self.model.generate([len(i["array"]) for i in inputs])
        return hf.StubPipeline()(inputs, **kwargs)


class Late(Limited):
    """A model that gives all it hears as one segment, in the last 0.1 s of each recording."""

    text = " all that was said in this recording"

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
        """Decode each recording and give the text at its end."""
        super().__call__(inputs, **kwargs)
        ends = [len(i["array"]) / i["sampling_rate"] for i in inputs]
        return [{"text": self.text, "chunks": [{"text": self.text, "timestamp": (e - 0.1, e)}]} for e in ends]
