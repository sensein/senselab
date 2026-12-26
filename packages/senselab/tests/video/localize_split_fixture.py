"""The videos of the split tests: at the packaged settings the engine refuses one whole and takes each half.

The pinned processor costs 220 tokens for every two frames of 640x360 (11x20 patches of 32 px) and 720 of 1280x720
(20x36). A whole video is 26 620 or 30 240 video tokens, more than the engine's encoder cache holds of one video
(25 088); a half is about half of that.
"""

from fractions import Fraction
from typing import NamedTuple

RATE = 30
"""The videos' frame rate, at which every instant of a case's `fps` is a frame's time."""
EVENT_S = 3.0
"""How long an event lasts."""


class Case(NamedTuple):
    """Four videos of one size, asked at one rate."""

    size: tuple[int, int]
    frames: int
    fps: str
    cut_s: Fraction
    """The instant nearest the middle, where the backend splits them."""
    sent: tuple[int, int, int]
    """The frames sent for a whole video and for its halves."""
    far_s: tuple[float, ...]
    """When the first video's events away from the cut start, two in each half; the `n`th's are `n / 2` s later."""
    pair_tokens: int
    """The video tokens the pinned processor makes of every two frames sent."""

    @property
    def video_tokens(self) -> tuple[int, int, int]:
        """The video tokens of a whole video and of its halves; an odd last frame counts as two."""
        whole, first, second = (-(-frames // 2) * self.pair_tokens for frames in self.sent)
        return whole, first, second

    @property
    def end_s(self) -> Fraction:
        """The videos' length."""
        return Fraction(self.frames, RATE)

    def events(self) -> dict[str, list[tuple[float, float]]]:
        """Return each video's events; the last starts after or at the cut, ends before it, or runs across it."""
        cut, near = float(self.cut_s), float(1 / (2 * Fraction(self.fps)))
        last = {"after": cut + near, "at": cut, "before": cut - near - EVENT_S, "across": cut - EVENT_S / 2}
        starts = {name: [*(s + n / 2 for s in self.far_s), own] for n, (name, own) in enumerate(last.items())}
        return {name: [(s, s + EVENT_S) for s in found] for name, found in starts.items()}


MIDDLE = Case((640, 360), 1203, "6", Fraction(20), (241, 120, 121), (2.5, 10.0, 27.0, 34.5), 220)
LARGE = Case((1280, 720), 1239, "2", Fraction(41, 2), (83, 41, 42), (2.5, 10.0, 27.0, 34.5), 720)
