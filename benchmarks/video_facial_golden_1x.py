"""Write what 1.x measures on the faces of a call: the golden `video.face_landmarks` and `video.facial_affect` meet.

Usage, in the environment of a synced 1.x checkout that holds `senselab.video.tasks.facial_analysis`::

    python benchmarks/video_facial_golden_1x.py OUT.json VIDEO TILES FPS AFFECT_FPS DEVICE

The tiles are 1.x's own, `TILES` of them; `FPS` is the rate of `geometry` and `AFFECT_FPS` that of `affect`; `DEVICE`
(`cpu` or `cuda`) is the affect model's. Each of the record's
`items` is a tile: its box, its name label, and per table (`geometry`, `affect`) its columns by 1.x's names, a missing
value null.
"""

import json
import math
import sys
from typing import Any

from senselab.video.tasks.facial_analysis import detect_gallery_tiles, extract_face_geometry, extract_facial_affect


def _columns(frame: Any) -> dict[str, list[float | None]]:  # noqa: ANN401 - a pandas frame
    held = {c: [float(v) for v in frame[c]] for c in frame.columns if frame[c].dtype.kind in "bif"}
    return {c: [v if math.isfinite(v) else None for v in values] for c, values in held.items()}


def main() -> None:
    """Measure the tiles of `VIDEO` and write the record."""
    out, video, _, fps, affect_fps, device = sys.argv[1:7]
    layout = detect_gallery_tiles(video)
    tables = {
        "geometry": extract_face_geometry(video, layout=layout, fps=float(fps)),
        "affect": extract_facial_affect(video, layout=layout, fps=float(affect_fps), device=device),
    }
    items = [
        {
            "box": list(t.box),
            "label": [list(m) for m in t.masks],
            **{name: _columns(table.tiles[t.tile_id]) for name, table in tables.items()},
        }
        for t in layout.tiles
    ]
    with open(out, "w") as handle:
        json.dump({"items": items}, handle)


if __name__ == "__main__":
    main()
