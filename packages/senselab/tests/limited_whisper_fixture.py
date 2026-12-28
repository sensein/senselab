"""A pipeline for the `transformers` worker whose model stops at the token limit on long recordings."""

from collections.abc import Iterator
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

    def preprocess(self, item: dict[str, Any]) -> Iterator[Any]:
        """Give the one window of `item`."""
        yield {**item, "stride": (len(item["array"]), 0, 0)}

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
        """Decode each recording and answer as the stub."""
        self.model.generate([len(window["array"]) for i in inputs for window in self.preprocess(i)])
        return hf.StubPipeline()(inputs, **kwargs)
