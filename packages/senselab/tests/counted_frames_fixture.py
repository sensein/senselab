"""A script's first part, for a worker's env: the frame reader with every frame it decodes noted."""

COUNTING = """
from senselab.multimodal import frames

decoded = []
every, first = frames._decoded, frames.container.first_frame


def counting(*given):
    for t, frame in every(*given):
        decoded.append(t)
        yield t, frame


def counting_first(*given):
    decoded.append("first")
    return first(*given)


frames._decoded, frames.container.first_frame = counting, counting_first
"""
"""Puts the time of each frame that `senselab.multimodal.frames` decodes in `decoded`, `first` for a stream's first."""
