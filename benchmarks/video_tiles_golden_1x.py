"""Record the tiles 1.x finds in the synthetic calls of `packages/senselab/tests/video/gallery_fixture.py`.

Run with a 1.x interpreter whose checkout holds `senselab.video.tasks.facial_analysis`; prints the JSON of
`packages/senselab/tests/video/data/tiles_1x.json`::

    PYTHONPATH=packages/senselab/tests/video python benchmarks/video_tiles_golden_1x.py <40-hex commit of 1.x>
"""

import json
import sys

import gallery_fixture as gallery

from senselab.video.tasks.facial_analysis.api import load_defaults
from senselab.video.tasks.facial_analysis.tiles import layout_from_frames


def main() -> None:
    """Print, for each case, 1.x's tiles as `[x, y, width, height, label height, rule, confidence]`."""
    found = {}
    for name in gallery.CASES:
        small, full = gallery.frames(name)
        samples = [(float(i), f) for i, f in enumerate(small)]
        size = (gallery.WIDTH, gallery.HEIGHT)
        layout = layout_from_frames(samples, full, *size, load_defaults()["tiles"], face_detector=gallery.finder(name))
        found[name] = [[*t.box, t.masks[0][3], t.derivation, t.confidence] for t in layout.tiles]
    json.dump({"mark": sys.argv[1], "tiles": found}, sys.stdout, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
