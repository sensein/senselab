"""Write the faces 1.x finds in each frame of a video, and their embeddings: what `video.face_embeddings` is held to.

Usage, in the environment of a synced 1.x checkout that holds `senselab.video.tasks.facial_analysis`::

    python benchmarks/video_face_embeddings_golden_1x.py OUT.json VIDEO FRAMES

Every frame is read, whole, at the width 1.x gives the frames it looks for persons in, with 1.x's settings. Each of the
record's `items` is a frame, the list of its faces in 1.x's order: the `box` in pixels of the scaled frame, which 1.x
rounds, the `score` and the `embedding`. `size` is the width and height of the scaled frame.
"""

import json
import sys

from senselab.video.tasks.facial_analysis.api import load_defaults
from senselab.video.tasks.facial_analysis.frame_stream import iter_frames, probe_video
from senselab.video.tasks.facial_analysis.identity import default_identifier


def main() -> None:
    """Find the faces of `VIDEO` and write the record."""
    out, video, _ = sys.argv[1:4]
    config = load_defaults()["speaker_view"]
    identify = default_identifier(config)
    scale = min(1.0, float(config["identity_width"]) / probe_video(video)["width"])
    items, size = [], None
    for _, pixels in iter_frames(video, scale=scale):
        size = [pixels.shape[1], pixels.shape[0]]
        faces = identify(pixels)
        items.append([{"box": f.box, "score": f.score, "embedding": f.embedding.tolist()} for f in faces])
    with open(out, "w") as handle:
        json.dump({"size": size, "items": items}, handle)


if __name__ == "__main__":
    main()
