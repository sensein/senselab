"""Words that the pages of more than one module share."""

NS = "`start_ns`/`end_ns`, integer nanoseconds"
TILES_IN = "Where to look and when: the output of `video.tiles`, or any spans of the video to look at the whole frame."
CAMERAS = (
    "Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes "
    "between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but "
    "each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it."
)
