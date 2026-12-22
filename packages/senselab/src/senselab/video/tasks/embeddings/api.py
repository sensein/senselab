"""The task `video.embeddings`."""

import math
import numbers
import re
from fractions import Fraction
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding

RATE_TEXT = re.compile(r"[0-9]{1,18}(?:\.[0-9]{1,18})?(?:/[0-9]{1,18})?")
"""The text of a rate: ASCII digits, an optional fraction part and an optional denominator; no sign or exponent."""
MAX_RATE_TEXT = 64  # invariant: two 18-digit numbers, a point and a slash fit well within it


def _ratio_of(value: object) -> Fraction:
    """Return the positive ratio `value` names exactly: text of `RATE_TEXT`, or a real number that is no boolean."""
    if isinstance(value, str):
        text = value.strip() if len(value) <= MAX_RATE_TEXT else ""
        if not RATE_TEXT.fullmatch(text):
            raise ValueError("write a ratio as digits, such as `10000/1001`")
        ratio = Fraction(text)
    elif isinstance(value, bool | numpy.bool_) or not isinstance(value, numbers.Real):
        raise ValueError(f"a {type(value).__name__} names no rate")
    elif isinstance(value, numbers.Rational):
        ratio = Fraction(int(value.numerator), int(value.denominator))
    elif math.isfinite(float(value)):
        ratio = Fraction(float(value))
    else:
        raise ValueError("not finite")
    if ratio <= 0:
        raise ValueError("not positive")
    return ratio


class EmbeddingsParams(TaskParams):
    """Params of `video.embeddings`: the clip's `fps` and `frames_per_clip`, each the model's or the video's if None."""

    fps: int | float | str | None = Field(
        default=None,
        description=(
            "Resample to this exact rate, which must divide the video's frame rate: a ratio such as `10000/1001`, or "
            "an int or float that is exactly the rate (`5`, `12.5`); `9.99` is not `10000/1001`. It is kept as the "
            "reduced fraction. None: keep the frame rate."
        ),
        examples=["10000/1001", 5],
        json_schema_extra={"contract_probe": 5},
    )
    frames_per_clip: int | None = Field(
        default=None,
        ge=1,
        description="Frames in the clip, after resampling; None: the model's own `frames_per_clip`.",
        examples=[16],
        json_schema_extra={"contract_probe": 5},
    )

    @field_validator("fps", mode="before")
    @classmethod
    def _the_reduced_fraction(cls, value: Any) -> str | None:  # noqa: ANN401 - whatever the caller wrote
        if value is None:
            return None
        try:
            ratio = _ratio_of(value)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(
                f"fps is a positive ratio such as `10000/1001`, `5` or `12.5`, got {value!r}: {error}"
            ) from error
        return str(ratio)

    layers: Literal["output"] = Field(default="output", description="The model's output layer.")
    pool: Literal["mean"] = Field(default="mean", description="The mean of the output layer's tokens.")


@task(name="video.embeddings", version="1", kind="transform")
class Embeddings:
    """Embed one clip of a video in the space of the model that produced it.

    The item is the clip: `frames_per_clip` frames, or one more, after resampling to `fps`; one vector. An item with
    fewer is `Absent` (`too-short`); one with more is refused (`UnsupportedInput`). A longer video is windowed and
    cropped first, one clip per item. A clip, a `Video` with a
    span, is read from its span alone.
    """

    inputs = {"video": Video}
    outputs = {"embedding": Embedding}
    Params = EmbeddingsParams
