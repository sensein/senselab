"""The vectors of `video.face_embeddings` for pictures of ten people: one person's pairs against different people's.

The pictures are NASA's. `data/face_people.yaml` lists them with NASA's terms; they are fetched, checked and deleted at
the end, and not kept in the repository. What is printed names a picture by its person's label and its number, `p03/4`.
No threshold follows from the numbers.
"""

import hashlib
import itertools
import os
import re
import tempfile
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy
import pytest
import senselab.video.tasks.face_embeddings.sface_backend  # noqa: F401 - declares the backend
import yaml
from face_embeddings_env_test import FPS, TASK, _columns, _inputs
from facial_analysis_env_test import _in_env, _params, _python
from senselab.video.tasks.face_embeddings.settings import packaged_settings
from senselab.video.tasks.face_embeddings.sface import OUTSCORED
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.workers import RealWorkers

LIST: dict[str, Any] = yaml.safe_load((Path(__file__).parent / "data" / "face_people.yaml").read_text("utf-8"))
REQUIRED = "SENSELAB_FACE_PEOPLE_REQUIRED"
"""The environment variable that, when set, makes a picture that cannot be fetched a failure and not a skip."""
FRAMES, LONGEST = 3, 1920
"""The frames of each picture's video, all alike, and its longest side; a smaller picture is not enlarged."""
DRAW = """
import sys

import av

picture, path, frames, longest = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
picture = next(av.open(picture).decode(video=0))
scale = min(1, longest / max(picture.width, picture.height))
width, height = (round(side * scale / 2) * 2 for side in (picture.width, picture.height))
shown = picture.reformat(width, height, format="rgb24", interpolation="AREA").to_ndarray()
out = av.open(path, "w")
stream = out.add_stream("mpeg4", rate=10)
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = width, height, "yuv420p", 20_000_000
for _ in range(frames):
    for packet in stream.encode(av.VideoFrame.from_ndarray(shown, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
print(width, height)
"""
"""Encodes a picture as a video and prints its width and height."""


class Picture(NamedTuple):
    """A picture of the list, by its person's label and its number from 1, and the year it shows."""

    person: str
    number: int
    year: int

    def __str__(self) -> str:
        """The name it has in what is printed."""
        return f"{self.person}/{self.number}"


PICTURES = [
    Picture(person, number, held["year"])
    for person, pictures in LIST["people"].items()
    for number, held in enumerate(pictures, 1)
]


def compare(
    pictures: Sequence[Picture], vectors: Mapping[Picture, numpy.ndarray], alike: Sequence[Sequence[str]]
) -> tuple[list[str], list[str]]:
    """Return what the cosines of all pairs show, line by line, and what makes the test fail.

    It fails when a picture has no vector, and when the median of the pairs of one person is not above that of the pairs
    of different people, or not above that of the pairs chosen as `alike`. It does not fail when pairs overlap.
    """
    faults = [f"{picture} gives no face" for picture in pictures if picture not in vectors]
    pairs = [(float(vectors[one] @ vectors[other]), one, other) for one, other in itertools.combinations(vectors, 2)]
    same = sorted(pair for pair in pairs if pair[1].person == pair[2].person)
    different = sorted(pair for pair in pairs if pair[1].person != pair[2].person)
    close = [pair for pair in different if sorted((pair[1].person, pair[2].person)) in [sorted(two) for two in alike]]
    lines, medians = [], []
    for name, held in (("one person", same), ("different people", different), ("people chosen as alike", close)):
        cosines = [cosine for cosine, *_ in held]
        medians.append(float(numpy.median(cosines)) if cosines else float("nan"))
        spread = numpy.round(numpy.percentile(cosines, [0, 5, 25, 50, 75, 95, 100]), 3).tolist() if cosines else []
        lines.append(f"{name}: {len(held)} pairs, cosine at 0, 5, 25, 50, 75, 95, 100 %: {spread}")
        if held is not same and not medians[0] > medians[-1]:
            faults.append(f"the median of the pairs of one person, {medians[0]:.3f}, is not above that of {name}")
    lines += _by_person(same, different)
    lines.append("pairs of one person, by the years between the two pictures:")
    aged = sorted((abs(one.year - other.year), cosine, one, other) for cosine, one, other in same)
    lines += [f"  {years:2} years  {cosine:.3f}  {one} {other}" for years, cosine, one, other in aged]
    if same and different:
        lines.append("overlap, pairs of one person no higher than the highest of different people:")
        lines += [f"  {c:.3f}  {one} {other}" for c, one, other in same if c <= different[-1][0]]
        lines.append("overlap, pairs of different people no lower than the lowest of one person:")
        lines += [f"  {c:.3f}  {one} {other}" for c, one, other in different if c >= same[0][0]]
    return lines, faults


Pair = tuple[float, Picture, Picture]


def _by_person(same: Sequence[Pair], different: Sequence[Pair]) -> list[str]:
    """Each person's medians, of the own pairs and of those with others, and the highest cosine with another."""
    lines = []
    for person in dict.fromkeys(picture.person for _, *two in (*same, *different) for picture in two):
        own, others = (
            [cosine for cosine, *two in pairs if person in [picture.person for picture in two]]
            for pairs in (same, different)
        )
        shown = [
            f"{name} {value(held):.3f}"
            for name, value, held in (
                ("own median", numpy.median, own),
                ("median with others", numpy.median, others),
                ("highest with another", max, others),
            )
            if held
        ]
        lines.append(f"{person}: {', '.join(shown)}")
    return lines


def each_face(
    columns: Mapping[str, numpy.ndarray], embedded: numpy.ndarray, others: Sequence[numpy.ndarray]
) -> list[str]:
    """Return a line for each face of a picture, the largest first: where it is, and how alike to `others`.

    `columns` are the measures of the faces, `embedded` their vectors, `others` those of the person's other pictures.
    """
    lines = []
    for k, vector in enumerate(embedded):
        box = [round(float(columns[f"face_{side}"][k])) for side in ("x", "y", "width", "height")]
        alike = float(numpy.median([vector @ other for other in others])) if others else float("nan")
        lines.append(
            f"  face {k}: x, y, width, height {box} in the picture, "
            f"{columns['face_height_read'][k]:.0f} pixels high as read, score {columns['face_score'][k]:.2f}, "
            f"median cosine with the person's other pictures {alike:.3f}"
        )
    return lines


def _checked(url: str, digest: str, held: bytes) -> bytes:
    """Return `held`, the file at `url`, whose sha256 must be `digest`."""
    found = hashlib.sha256(held).hexdigest()
    if found != digest:
        pytest.fail(f"{url} has changed: its sha256 is {found}, not {digest}; no other file is taken in its place")
    return held


def _towards(*sides: float) -> numpy.ndarray:
    """A vector of unit length with these first components."""
    vector: numpy.ndarray = numpy.append(sides, numpy.zeros(4 - len(sides)))
    vector /= numpy.linalg.norm(vector)
    return vector


MADE = [Picture("p01", 1, 2000), Picture("p01", 2, 2020), Picture("p02", 1, 2001), Picture("p03", 1, 2002)]
ALIKE = [["p02", "p01"]]


@pytest.mark.logic
def test_people_told_apart_have_no_fault_and_overlapping_pairs_are_named() -> None:
    """The overlap is told and is no fault; the cosines are 0.6 for the one person, and 0, 0.8 and 0.48 for others."""
    vectors = dict(zip(MADE, [_towards(1), _towards(0.6, 0.8), _towards(0, 1), _towards(0, 0, 1)], strict=True))
    lines, faults = compare(MADE, vectors, [["p01", "p02"]])
    assert faults == []
    assert "one person: 1 pairs, cosine at 0, 5, 25, 50, 75, 95, 100 %: [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]" in lines
    assert any(line.startswith("different people: 5 pairs") for line in lines)
    assert any(line.startswith("people chosen as alike: 2 pairs") for line in lines)
    assert "  20 years  0.600  p01/1 p01/2" in lines
    assert "p01: own median 0.600, median with others 0.000, highest with another 0.800" in lines
    assert lines[-4:] == [
        "overlap, pairs of one person no higher than the highest of different people:",
        "  0.600  p01/1 p01/2",
        "overlap, pairs of different people no lower than the lowest of one person:",
        "  0.800  p01/2 p02/1",
    ]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("vectors", "faults"),
    [
        pytest.param([_towards(1), _towards(1), _towards(0, 1)], ["p03/1 gives no face"], id="no-face"),
        pytest.param([_towards(1), _towards(0, 1), _towards(1), _towards(1)], ["different", "alike"], id="lower"),
        pytest.param([_towards(1)] * 4, ["different", "alike"], id="equal"),
        pytest.param([_towards(1), _towards(0.6, 0.8), _towards(0.8, 0.6), _towards(0, 0, 1)], ["alike"], id="alike"),
        pytest.param([], ["gives no face"] * 4 + ["nan"] * 2, id="nothing"),
    ],
)
def test_each_condition_is_a_fault(vectors: list[numpy.ndarray], faults: list[str]) -> None:
    """A picture without a vector; a median that is not above that of different people, or of people chosen as alike."""
    _, found = compare(MADE, dict(zip(MADE, vectors, strict=False)), ALIKE)
    assert len(found) == len(faults) and all(part in fault for part, fault in zip(faults, found, strict=True)), found


@pytest.mark.logic
def test_each_face_of_a_picture_is_told_with_its_place_and_likeness() -> None:
    """The second face is the one like the person's other pictures; one without a vector has no number."""
    sides = {
        "face_x": [100, 500, 0],
        "face_y": [200, 250, 0],
        "face_width": [300, 100, 0],
        "face_height": [400, 200, 0],
    }
    measures = {"face_height_read": [80, 40, 1], "face_score": [0.71, 0.93, 0.7]}
    columns = {name: numpy.array(held) for name, held in {**sides, **measures}.items()}
    embedded = numpy.array([_towards(0, 1), _towards(1), numpy.full(4, numpy.nan)])
    lines = each_face(columns, embedded, [_towards(1), _towards(0.6, 0.8), _towards(0.8, 0, 0.6)])
    assert [line.rpartition(" ")[2] for line in lines] == ["0.000", "0.800", "nan"]
    assert lines[1] == (
        "  face 1: x, y, width, height [500, 250, 100, 200] in the picture, 40 pixels high as read, score 0.93, "
        "median cosine with the person's other pictures 0.800"
    )


@pytest.mark.logic
def test_a_changed_file_fails_and_names_both_digests() -> None:
    """The address and both sha256 are told, and the file is not used."""
    held, other = (hashlib.sha256(text).hexdigest() for text in (b"held", b"other"))
    assert _checked("https://a.b/c", held, b"held") == b"held"
    with pytest.raises(pytest.fail.Exception, match=f"https://a.b/c has changed: its sha256 is {other}, not {held}"):
        _checked("https://a.b/c", held, b"other")


@pytest.mark.contract
def test_the_list_holds_labels_and_pinned_files_and_no_names() -> None:
    """Thirty files of NASA by address and sha256, for ten labels, four pairs of which were chosen as alike."""
    people = LIST["people"]
    assert list(people) == [f"p{k:02}" for k in range(1, 11)]
    assert LIST["source"] == "NASA" and LIST["terms"]["address"].startswith("https://www.nasa.gov/")
    held = [picture for pictures in people.values() for picture in pictures]
    for picture in held:
        assert set(picture) - {"dated"} == {"id", "url", "sha256", "year"}
        name = re.escape(picture["id"])
        assert re.fullmatch(rf"https://images-assets\.nasa\.gov/image/{name}/{name}~(orig|large)\.jpg", picture["url"])
        assert re.fullmatch("[0-9a-f]{64}", picture["sha256"])
    assert len({picture["sha256"] for picture in held}) == len(held) == len(PICTURES) == 30  # noqa: PLR2004 - the list's
    labels = [label for two in LIST["alike"] for label in two]
    assert len(set(labels)) == len(labels) == 8 and set(labels) <= set(people)  # noqa: PLR2004 - four pairs
    pairs = list(itertools.combinations(PICTURES, 2))
    same = sum(one.person == other.person for one, other in pairs)
    assert (same, len(pairs) - same) == (31, 404)


@pytest.fixture
def files(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A directory with the pictures, deleted at the end with all that is in it.

    The test is skipped where a picture cannot be fetched, unless `REQUIRED` is set.
    """
    with tempfile.TemporaryDirectory(dir=tmp_path_factory.getbasetemp()) as directory:
        for picture in PICTURES:
            listed = LIST["people"][picture.person][picture.number - 1]
            try:
                with urllib.request.urlopen(listed["url"], timeout=120) as answer:  # noqa: S310 - a pinned https address
                    held = answer.read()
            except OSError as err:
                if os.environ.get(REQUIRED):
                    raise
                pytest.skip(f"{listed['url']} could not be fetched: {err}")
            _file(Path(directory), picture, "jpg").write_bytes(_checked(listed["url"], listed["sha256"], held))
        yield Path(directory)


def _file(directory: Path, picture: Picture, kind: str) -> Path:
    return directory / f"{picture.person}-{picture.number}.{kind}"


def _faces(
    real_worker: RealWorkers, items: list[dict[str, Any]], face: str
) -> list[tuple[dict[str, numpy.ndarray], numpy.ndarray, int]]:
    """The measures and the vectors of the faces in the first frame of each item, NaN for a face without a vector.

    With them the frames in which another face scored higher than the one taken, as the result's note counts them.
    """
    params = {**_params(TASK), "fps": str(FPS), "face": face}
    params["backend_params"] = {"settings": packaged_settings().model_dump(mode="json")}
    held = []
    for item, result in zip(items, real_worker(TASK, "sface").run(items, params), strict=True):
        assert "outputs" in result, (item["id"], result.get("error"))
        faces, embeddings = (from_wire_form(result["outputs"][port]) for port in ("faces", "embeddings"))
        assert isinstance(faces, Intervals) and isinstance(embeddings, EmbeddingRows)
        first = faces.start_ns == faces.start_ns[0]
        noted = sum(note["counts"].get(OUTSCORED, 0) for note in result.get("notes", []))
        held.append(({n: column[first] for n, column in _columns(faces).items()}, embeddings.vectors[first], noted))
    return held


@pytest.mark.env
@pytest.mark.model
def test_one_persons_pictures_are_more_alike_than_different_peoples(real_worker: RealWorkers, files: Path) -> None:
    """Each picture is a video, whose largest face counts; prints what `compare` finds and each face's height.

    Of a picture with several faces, each is printed, which changes nothing in what counts.
    """
    python, items = _python(real_worker, TASK), {}
    for picture in PICTURES:
        video = _file(files, picture, "mp4")
        width, height = _in_env(python, DRAW, _file(files, picture, "jpg"), video, FRAMES, LONGEST).split()
        items[picture] = {
            "id": str(picture),
            "inputs": _inputs(video, FRAMES, [(0, 0, int(width), int(height))]),
        }
    vectors, crowded = {}, {}
    for picture, (columns, [vector], noted) in zip(
        items, _faces(real_worker, [*items.values()], "largest"), strict=True
    ):
        if numpy.isfinite(vector).all():
            vectors[picture] = vector
        if columns["n_faces"][0] > 1:
            crowded[picture] = noted
        print(f"{picture}: faces {columns['n_faces'][0]:.0f}, height {columns['face_height_read'][0]:.0f} pixels")
    lines, faults = compare(PICTURES, vectors, LIST["alike"])
    print("\n".join(lines))
    found_in = _faces(real_worker, [items[p] for p in crowded], "all") if crowded else []
    print("every face of the pictures with several, of which face 0 counts above:")
    for picture, (columns, found, _) in zip(crowded, found_in, strict=True):
        others = [v for other, v in vectors.items() if other.person == picture.person and other != picture]
        print("\n".join([str(picture), *each_face(columns, found, others)]))
        scores = columns["face_score"]
        print(f"  frames noted for a higher score left out: {crowded[picture]} of {FRAMES}")
        assert crowded[picture] == (FRAMES if scores.max() > scores[0] else 0), picture
    assert not faults, faults
