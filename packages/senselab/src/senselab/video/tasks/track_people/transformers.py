"""Worker of backend `transformers` of `video.track_people`: SAM 3 follows a tile's people, one piece at a time.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub follower and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `torch` and `transformers` load with the model.
"""

import hashlib
import importlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.item_faults import init_model, per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tile_frames import Analyzed, Rows, Sample, Sampling, each
from senselab.video.tile_rows import Box, overlaps, rows_wire, with_box

WORKER_MODULE = "senselab.video.tasks.track_people.transformers"
BACKEND = "transformers"
SAM3 = "facebook/sam3"
COLUMNS = {
    **dict.fromkeys(("person_present", "n_people", "track", "person_score"), "1"),
    **dict.fromkeys(("person_x", "person_y", "person_width", "person_height"), "px"),
}
"""The columns of `people` and their units."""
TRACKS = {
    **dict.fromkeys(("track", "boxes"), "1"),
    "longest_gap": "s",
    **dict.fromkeys(("joins", "lowest_join_overlap", "ended_unclear"), "1"),
}
"""The columns of `tracks` and their units."""
LEAST_SHARED = 2
"""The frames that two pieces share at least, however few the rate takes: the model follows across them."""
LEAST_COMMON = 2
"""The shared frames that a person of both pieces is in at least, so that one alone does not decide."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Person(NamedTuple):
    """One person in one frame of a piece."""

    number: int
    """The same in every frame of the piece; another piece numbers anew."""
    box: tuple[float, float, float, float]
    """Left, top, width, and height, as shares of the picture's."""
    score: float


class Follower(Protocol):
    """Finds and follows what a word names."""

    def follow(self, frames: Sequence[numpy.ndarray], prompt: str, least_part: float) -> list[list[Person]]:
        """Return the people in each of the RGB `frames`, which follow one another; `least_part` as in the settings."""
        ...


class StubFollower:
    """The fake stack's model: one person whose box is made from the digest of the frame; none in a black one."""

    def follow(self, frames: Sequence[numpy.ndarray], prompt: str, least_part: float) -> list[list[Person]]:  # noqa: ARG002 - a Follower
        """Return the person of each frame."""
        found = []
        for pixels in frames:
            seed = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "big")
            x, y, width, height = (numpy.random.default_rng(seed).random(4) / 2).tolist()
            found.append([Person(0, (x, y, width, height), 1.0)] if pixels.any() else [])
        return found


class Parts:
    """The two operations on masks that the model's code else loads as a compiled kernel from the hub.

    Without either, or where one fails, it goes on with a log line, and one person can get several tracks; so
    `failure` holds the first error, for the caller to raise.
    """

    def __init__(self) -> None:
        """Hold no failure."""
        self.failure: Exception | None = None

    def _run(self, work: Callable[[], Any]) -> Any:  # noqa: ANN401 - the result of `work`
        try:
            return work()
        except Exception as error:
            self.failure = self.failure or error
            raise

    def cc_2d(self, mask: Any, *, get_counts: bool) -> tuple[Any, Any]:  # noqa: ANN401, ARG002 - tensors; the kernel's form
        """Return `connected(mask)`."""
        found: tuple[Any, Any] = self._run(lambda: connected(mask))
        return found

    def generic_nms(self, ious: Any, scores: Any, threshold: float, *, use_iou_matrix: bool) -> Any:  # noqa: ANN401, ARG002 - as above
        """Return `best(ious, scores, threshold)`."""
        return self._run(lambda: best(ious, scores, threshold))


def connected(mask: Any) -> tuple[Any, Any]:  # noqa: ANN401 - tensors
    """Return the label and the size of the connected part of each pixel of `mask` `(n, 1, h, w)`, 0 off it.

    Pixels that touch at a corner are connected.
    """
    import torch  # noqa: PLC0415 - loads with the model

    count, _, height, width = mask.shape
    on = mask.bool()
    held = torch.arange(1, height * width + 1, device=mask.device).view(1, 1, height, width) * on
    while True:
        grown = torch.nn.functional.max_pool2d(held.float(), 3, stride=1, padding=1).long() * on
        flat = grown.view(count, -1)
        # A label is the place of a pixel of the same part, whose own label can be further on.
        further = torch.cat([flat.new_zeros(count, 1), flat], dim=1).gather(1, flat).view_as(held)
        if torch.equal(further, held):
            break
        held = further
    flat = held.view(count, -1)
    sizes = flat.new_zeros(count, height * width + 1).scatter_add_(1, flat, torch.ones_like(flat))
    return held.int(), (sizes.gather(1, flat).view_as(held) * on).int()


def _stacked(masks: Iterable[Any]) -> Any:  # noqa: ANN401 - tensors
    import torch  # noqa: PLC0415 - loads with the model

    return torch.stack(list(masks))


def large_parts(masks: Any, least: float) -> Any:  # noqa: ANN401 - tensors
    """Return `masks` `(n, 1, h, w)`, positive where a thing is, without its parts under `least` of its largest one."""
    import torch  # noqa: PLC0415 - loads with the model

    on = masks > 0
    _, sizes = connected(on)
    small = on & (sizes < least * sizes.amax(dim=(2, 3), keepdim=True))
    return torch.where(small, -1.0, masks)


def best(ious: Any, scores: Any, threshold: float) -> Any:  # noqa: ANN401 - tensors
    """Return the places of the masks to keep: best score first, each that overlaps no kept one by more."""
    import torch  # noqa: PLC0415 - loads with the model

    over = (ious > threshold).cpu()
    kept: list[int] = []
    for place in scores.float().argsort(descending=True, stable=True).tolist():
        if not over[place, kept].any():
            kept.append(place)
    return torch.tensor(kept, device=ious.device, dtype=torch.long)


class Sam3:
    """SAM 3 at its pinned commit on one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Load the hub model `model` (`id`, `identity` a 40-hex commit)."""
        import torch  # noqa: PLC0415 - loads with the model
        from transformers import Sam3VideoModel, Sam3VideoProcessor  # noqa: PLC0415 - as above

        code: Any = importlib.import_module(Sam3VideoModel.__module__)
        self._parts = code.cv_utils_kernel = Parts()
        name, commit = str(model["id"]), str(model["identity"])
        self._dtype, self._device = getattr(torch, dtype), device
        kind: Any = Sam3VideoModel
        self.model = kind.from_pretrained(name, revision=commit, dtype=self._dtype).eval()
        self.model.to(device)
        check_module(self.model, dtype, name)
        self._processor = Sam3VideoProcessor.from_pretrained(name, revision=commit)
        tracker: Any = self.model.config.tracker_config
        self._read_back = max(tracker.num_maskmem, tracker.max_object_pointers_in_encoder)

    def follow(self, frames: Sequence[numpy.ndarray], prompt: str, least_part: float) -> list[list[Person]]:
        """Return the people in each of the RGB `frames`, which follow one another."""
        session = self._processor.init_video_session(
            inference_device=self._device, dtype=self._dtype, video_storage_device="cpu"
        )
        session.video_height, session.video_width = frames[0].shape[:2]
        session.processed_frames = _Prepared(frames, self._prepared)
        self._processor.add_text_prompt(session, prompt)
        found = []
        for output in self.model.propagate_in_video_iterator(session):
            found.append(self._people(session, output, least_part))
            if self._parts.failure is not None:
                failure, self._parts.failure = self._parts.failure, None
                raise failure
            self._forget(session, output.frame_idx)
        return found

    def _people(self, session: Any, output: Any, least_part: float) -> list[Person]:  # noqa: ANN401 - the model's own
        """Return the people of the frame that the model's `output` is for."""
        if held := output.obj_id_to_mask:
            output.obj_id_to_mask = dict(zip(held, large_parts(_stacked(held.values()), least_part), strict=True))
        shown = self._processor.postprocess_outputs(session, output)
        corners = shown["boxes"].double().cpu().numpy() / ([session.video_width, session.video_height] * 2)
        scores = output.obj_id_to_tracker_score
        return [
            Person(number, (x, y, right - x, bottom - y), float(scores.get(number, first)))
            for number, first, (x, y, right, bottom) in zip(
                shown["object_ids"].tolist(), shown["scores"].tolist(), corners.tolist(), strict=True
            )
        ]

    def _prepared(self, pixels: numpy.ndarray) -> Any:  # noqa: ANN401 - a tensor
        read = self._processor(images=pixels, device=self._device, return_tensors="pt")
        return read.pixel_values[0].to(self._dtype)

    def _forget(self, session: Any, now: int) -> None:  # noqa: ANN401 - the model's session
        """Drop what the model does not read again: states of frames further back than its memory reaches."""
        for held in session.output_dict_per_obj.values():
            states = held["non_cond_frame_outputs"]
            for frame in [k for k in states if k < now - self._read_back - self.model.hotstart_delay]:
                del states[frame]


class _Prepared(Mapping[int, Any]):
    """The frames as the model reads them, each made when it is asked for."""

    def __init__(self, frames: Sequence[numpy.ndarray], prepare: Any) -> None:  # noqa: ANN401 - a function to a tensor
        self._frames, self._prepare = frames, prepare

    def __getitem__(self, place: int) -> Any:  # noqa: ANN401 - a tensor
        return self._prepare(self._frames[place])

    def __iter__(self) -> Any:  # noqa: ANN401 - an iterator
        return iter(range(len(self._frames)))

    def __len__(self) -> int:
        return len(self._frames)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model and the frame reader."""

    follower: Follower
    frames: StubFrames | PyAvFrames


def _boxes(people: Sequence[Person]) -> numpy.ndarray:
    return numpy.array([p.box for p in people]).reshape(-1, 4)


def same_people(
    before: Sequence[Sequence[Person]], after: Sequence[Sequence[Person]], least: float
) -> dict[int, tuple[int, float]]:
    """Return, for each number of `after` that is a person of `before`, that person's number and their mean overlap.

    Both are the people of the same frames. Two can be one person when their boxes overlap by `least` as a mean over the
    frames that both are in, of which there are `LEAST_COMMON`, or all those of the one in `before` when it has fewer;
    the pair with the largest overlap summed over the frames is taken first, and each person once.
    """
    seen: dict[int, int] = {}
    sums: dict[tuple[int, int], float] = {}
    common: dict[tuple[int, int], int] = {}
    for some, others in zip(before, after, strict=True):
        share = overlaps(_boxes(some), _boxes(others), "union")
        for i, one in enumerate(some):
            seen[one.number] = seen.get(one.number, 0) + 1
            for j, other in enumerate(others):
                pair = (one.number, other.number)
                sums[pair] = sums.get(pair, 0.0) + float(share[i, j])
                common[pair] = common.get(pair, 0) + 1
    joins: dict[int, tuple[int, float]] = {}
    taken: set[int] = set()
    for (old, new), total in sorted(sums.items(), key=lambda item: (-item[1], item[0])):
        enough = common[old, new] >= min(LEAST_COMMON, seen[old])
        if enough and (mean := total / common[old, new]) >= least and new not in joins and old not in taken:
            joins[new] = old, mean
            taken.add(old)
    return joins


def _numbers(frames: Iterable[Sequence[Person]]) -> set[int]:
    return {person.number for people in frames for person in people}


@dataclass
class _Tile:
    """The frames of one tile that are held for the next piece, and the people already followed in the first of them."""

    last: int = -1
    """The place of the last frame among those the rate takes."""
    samples: list[int] = field(default_factory=list)
    starts: list[int] = field(default_factory=list)
    frames: list[numpy.ndarray] = field(default_factory=list)
    before: list[list[Person]] = field(default_factory=list)


class Pieces:
    """Follows each tile a piece at a time, and gives each person a number that no other person of the item has."""

    def __init__(self, follower: Follower, prompt: str, settings: Mapping[str, Any]) -> None:
        """Follow what `prompt` names under the packaged `settings`, or a call's."""
        self._follower, self._prompt, self._settings = follower, prompt, settings
        self._piece, self._shared = (round(settings[k] * NS_PER_S) for k in ("piece_s", "shared_s"))
        self._tiles: dict[Any, _Tile] = {}
        self._numbers = 0
        self.regions: list[Box] = []
        self.people: dict[int, list[Person]] = {}
        """By sample, those in it."""
        self.counts = {"pieces": 0, "joined": 0, "not_joined": 0}
        self._joins: dict[int, list[float]] = {}
        """By number, the overlap of each join of a person who has one."""
        self._unclear: set[int] = set()
        """The people of the last shared frames of a piece who were not found again in the next one."""

    def visit(self, sample: Sample, pixels: numpy.ndarray) -> None:
        """Take the next frame of a tile; one that was off the screen or in another place starts anew."""
        tile = self._tiles.setdefault(sample.place.tile, _Tile())
        if tile.frames and (sample.at != tile.last + 1 or sample.region != self.regions[tile.samples[-1]]):
            self._follow(tile)
            tile = self._tiles[sample.place.tile] = _Tile()
        elif len(tile.frames) > LEAST_SHARED and sample.start_ns - tile.starts[0] >= self._piece + self._shared:
            self._follow(tile)
        tile.last = sample.at
        tile.samples.append(len(self.regions))
        tile.starts.append(sample.start_ns)
        tile.frames.append(pixels)
        self.regions.append(sample.region)

    def finish(self) -> None:
        """Follow what is left of each tile."""
        for tile in self._tiles.values():
            self._follow(tile)

    def _follow(self, tile: _Tile) -> None:
        """Follow the frames held, name the people, and keep the frames that the next piece shares."""
        found = self._follower.follow(tile.frames, self._prompt, self._settings["least_part"])
        found = [[p for p, held in zip(people, with_box(_boxes(people)), strict=True) if held] for people in found]
        shared = len(tile.before)
        joins = same_people(tile.before, found[:shared], self._settings["join_overlap"])
        named = {new: old for new, (old, _) in joins.items()}
        lost, new = _numbers(tile.before) - set(named.values()), _numbers(found[:shared]) - set(named)
        self.counts["pieces"] += 1
        self.counts["joined"] += len(named)
        self.counts["not_joined"] += len(lost) + len(new)
        self._unclear |= lost
        for old, overlap in joins.values():
            self._joins.setdefault(old, []).append(overlap)
        for people in found:
            for person in people:
                if person.number not in named:
                    self._numbers += 1
                    named[person.number] = self._numbers
        found = [[person._replace(number=named[person.number]) for person in people] for people in found]
        self.people |= dict(zip(tile.samples[shared:], found[shared:], strict=True))
        kept = min(numpy.searchsorted(tile.starts, tile.starts[0] + self._piece), max(len(found) - LEAST_SHARED, 0))
        tile.before = found[kept:]
        del tile.samples[:kept], tile.starts[:kept], tile.frames[:kept]

    def tracks(self, found: Analyzed, clock_id: str) -> dict[str, Any]:
        """Return the wire form of the rows of `TRACKS`, one for each person by number."""
        samples: dict[int, list[int]] = {}
        for sample in sorted(self.people):
            for person in self.people[sample]:
                samples.setdefault(person.number, []).append(sample)
        spans, rows, names = found.spans(), [], []
        times = numpy.zeros((0, 2), dtype=numpy.int64)
        for number, held in sorted(samples.items()):
            seen = spans[held]
            gap = max(0, int((seen[1:, 0] - seen[:-1, 1]).max(initial=0)))
            joins = self._joins.get(number, [])
            lowest = min(joins, default=numpy.nan)
            rows.append([number, len(held), gap / NS_PER_S, len(joins), lowest, number in self._unclear])
            times = numpy.vstack([times, [seen[0, 0], seen[-1, 1]]])
            names.append(found.tiles[held[0]])
        return rows_wire(names, times, TRACKS, numpy.array(rows, dtype=float).ravel(), clock_id, found.step_ns)

    def rows(self) -> Rows:
        """Return the rows of `COLUMNS`, sample by sample, a person after another by number."""
        rows = Rows()
        for sample, (left, top, width, height) in enumerate(self.regions):
            people = sorted(self.people[sample])
            sides = numpy.array([width, height] * 2)
            held = [
                [1.0, len(people), p.number, p.score, *((left, top, 0, 0) + sides * p.box).tolist()] for p in people
            ]
            rows.add(*(held or [[0.0, 0.0] + [numpy.nan] * (len(COLUMNS) - 2)]))
        return rows


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: the model does not compute in `dtype`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubFollower(), StubFrames())
    return State(Sam3(model, str(init["device"]), str(init["dtype"])), PyAvFrames())


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.follower, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"people": ..., "tracks": ...}}` per item, or its typed fault."""
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])
    notes: dict[str, dict[str, Any]] = {}

    def follow(item: dict[str, Any]) -> dict[str, Any]:
        video, pieces = item["inputs"]["video"], Pieces(state.follower, params["prompt"], settings)
        found = each(state.frames, video, item["inputs"]["tiles"], sampling, pieces.visit)
        pieces.finish()
        notes[item["id"]] = found.note(BACKEND, pieces.counts)
        clock = video["anchor"]["clock_id"]
        return {"people": found.wire(COLUMNS, pieces.rows(), clock), "tracks": pieces.tracks(found, clock)}

    return noted(items, per_item(items, injected(params), follow, ("people", "tracks")), notes)
