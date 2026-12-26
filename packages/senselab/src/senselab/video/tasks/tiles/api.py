"""The task `video.tiles`."""

from senselab_core.kernel.declare import task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals


@task(name="video.tiles", version="1", kind="transform")
class Tiles:
    """Find the fixed participant tiles of a video call recorded in gallery view, and when the layout differs.

    `tiles` has one row per tile, labelled `T0`, `T1` and so on in reading order, over the whole video. Its columns are
    the tile's box in the video's pixels, inside its border (`x`, `y`, `width`, `height`), the box of the name label
    within the tile (`label_x`, `label_y`, `label_width`, `label_height`), a `confidence`, and which rule found the
    tile, one of them 1: `gutter` (dark lines or an image seam), `aspect_split` (faces in every cell of an equal grid),
    `face_split` (groups of faces apart from each other) or `whole_frame` (no tile was found; confidence 0 and no
    label).

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and boxes are in the
    pixels of the upright frame. A file that states a mirroring, an angle that is no multiple of 90 degrees or a
    rotation that changes is refused.

    `layout` has one row per run of sampled frames with one arrangement: `reference` (the tiles), `subset` (some of
    them) or `different`, with the `n_tiles` seen and the `samples` in the run. A change is timed to the sample that
    first shows it.

    Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
    between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
    each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
    """

    inputs = {"video": Video}
    outputs = {"tiles": Intervals, "layout": Intervals}
