"""`video.track_people` in its locked env with SAM 3 on a GPU, on a video made of one public portrait.

The portrait is that of `face_embeddings_env_test.py`. SAM 3 is given out by Meta on request, so the test needs a hub
token that has it, or the model in the cache.
"""

from pathlib import Path

import numpy
import pytest
import senselab.video.tasks.track_people.transformers_backend  # noqa: F401 - declares the backend
from face_embeddings_env_test import DRAW, FPS, _inputs, portrait  # noqa: F401 - a fixture
from facial_analysis_env_test import _in_env, _python
from senselab.video.tasks.track_people.settings import packaged_settings
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.workers import RealWorkers

TASK = "video.track_people"
SIZE, FRAMES = (640, 360), 30


@pytest.mark.env
@pytest.mark.model
@pytest.mark.gpu
def test_two_people_keep_their_numbers_over_the_joins_and_the_model_gives_the_same_twice(
    real_worker: RealWorkers,
    portrait: Path,  # noqa: F811 - the fixture
    tmp_path: Path,
) -> None:
    """Two heads that move toward each other, in pieces of a second: a number for each, and boxes around them."""
    path = tmp_path / "two.mp4"
    frames = [f"150:{120 + 2 * i}:180,-150:{520 - 2 * i}:180" for i in range(FRAMES)]
    _in_env(_python(real_worker, TASK), DRAW, portrait, path, *SIZE, *frames)
    settings = {**packaged_settings().model_dump(mode="json"), "piece_s": 1.0, "shared_s": 0.3}
    params = {"fps": str(FPS), "prompt": "person", "backend_params": {"settings": settings}}
    items = [{"id": i, "inputs": _inputs(path, FRAMES, [(0, 0, *SIZE)])} for i in ("a", "b")]
    results = real_worker(TASK, "transformers").run(items, params)
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    people, twin = (from_wire_form(r["outputs"]["people"]) for r in results)
    assert isinstance(people, Intervals) and isinstance(twin, Intervals) and people.values is not None
    numpy.testing.assert_array_equal(people.values, twin.values)
    track, x, width = (people.values[:, people.value_names.index(n)] for n in ("track", "person_x", "person_width"))
    middle, at = x + width / 2, people.start_ns * FPS // 1_000_000_000
    assert sorted(at.tolist()) == sorted([*range(FRAMES)] * 2)
    left = middle < SIZE[0] / 2
    assert set(track[left]) == {track[left][0]} and set(track[~left]) == {track[~left][0]}
    expected = numpy.where(left, 120 + 2 * at, 520 - 2 * at)
    assert numpy.abs(middle - expected).max() < 30
    counts = results[0]["notes"][0]["counts"]
    assert (counts["pieces"], counts["joined"], counts["not_joined"]) == (3, 4, 0)
