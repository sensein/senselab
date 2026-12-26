"""The synthetic frames that 1.x's scene description and its 2.x port are compared on, numpy alone."""

import numpy


def images() -> dict[str, numpy.ndarray]:
    """Return RGB frames by name: noise, a flat grey, letterboxed pairs with a dark tile or none, a pillarbox."""
    rng = numpy.random.default_rng(1)
    pair = numpy.zeros((270, 480, 3), dtype=numpy.uint8)
    pair[69:201, 2:240] = rng.integers(60, 220, size=(132, 238, 3), dtype=numpy.uint8)
    dark = pair.copy()
    pair[69:201, 241:479] = rng.integers(60, 220, size=(132, 238, 3), dtype=numpy.uint8)
    dark[69:201, 241:479] = 30
    dark[130:136, 340:380] = 230
    pillar = numpy.zeros((180, 320, 3), dtype=numpy.uint8)
    pillar[:, 40:280] = rng.integers(60, 220, size=(180, 240, 3), dtype=numpy.uint8)
    return {
        "noise": rng.integers(0, 256, size=(64, 96, 3), dtype=numpy.uint8),
        "grey": numpy.full((120, 160, 3), 128, dtype=numpy.uint8),
        "small": rng.integers(0, 40, size=(10, 40, 3), dtype=numpy.uint8),
        "pair": pair,
        "dark": dark,
        "pillar": pillar,
    }


TILES = [(2, 69, 238, 132), (241, 69, 238, 132)]
"""The two tiles of `pair` and `dark`."""


def recording(seconds: int = 30, fps: int = 10) -> list[tuple[int, numpy.ndarray]]:
    """Return `(time_ns, frame)` of a video whose picture changes at 7 s, 8 s, 15.35 s and 20 s."""
    rng = numpy.random.default_rng(4)
    levels = [(0.0, 40), (7.0, 200), (8.0, 90), (15.35, 230), (20.0, 10)]
    out = []
    for i in range(seconds * fps):
        level = [v for at, v in levels if at <= i / fps][-1]
        noise = rng.integers(0, 20, size=(36, 64, 3), dtype=numpy.uint8)
        out.append((i * (1_000_000_000 // fps), (noise + numpy.uint8(level)).astype(numpy.uint8)))
    return out
