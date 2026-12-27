"""The `band` of `signal.group_embeddings`, suggested from embeddings of people one knows."""

import math
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy
from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.results import Embedding

from senselab.evaluation._codes import codes
from senselab.evaluation._output import WIDTH, bullets, data_frame, plain, text_table
from senselab.evaluation.resampling import DEFAULTS as SETTINGS
from senselab.evaluation.scoring import kernel_value
from senselab.evaluation.table import as_name, ordered
from senselab.signal.tasks.embedding_checks import one_space
from senselab.signal.tasks.group_embeddings import (
    GroupEmbeddingsParams,
    cosines,
    group_sums,
    merges,
    unit_vectors,
)

DEFAULTS: Mapping[str, Any] = SETTINGS["band"]
NO_RECORDINGS = (
    "No recordings= was given, so each embedding counts as a recording of its own. If several are from one recording, "
    "give it: otherwise the band is too strict, and one person ends up in several groups."
)
MOST = GroupEmbeddingsParams.model_fields["max_clustered"].default
"""The most embeddings taken: as many as the grouping clusters with one another by default."""
RELATIVES = (
    "People more alike than these two may be merged: this says nothing about them. Include relatives if you study "
    "families. If these are all strangers, a family can be merged without a warning, as in 26.7 % of simulated runs."
)
"""What a reader who knows only strangers must not miss; the runs are under `band` in the derivations."""


@dataclass(frozen=True)
class KnownPerson:
    """What was given of one person, and mean cosine similarities.

    Attributes:
        embeddings: How many embeddings are theirs.
        recordings: How many recordings those are from; without `recordings`, each embedding counts as one.
        own: The mean similarity between embeddings of different recordings of theirs, None with one recording.
        nearest: The person whose embeddings are the most similar to theirs on average.
        nearest_similarity: That mean similarity. The grouping can join two people at a higher one.
    """

    embeddings: int
    recordings: int
    own: float | None
    nearest: str
    nearest_similarity: float


TO_LISTEN = {
    "like_another": "More like another person than like their own: check first that these are filed under the right "
    "person",
    "least_like_own": "Least like their own person, as some always are: listen for noise or a second voice",
    "alike_turns": "The two most alike turns of {first} and {second}: listen for a noise they share, or these people "
    "are alike",
}
"""Why a recording is one to listen to, by `ToCheck.kind`."""


@dataclass(frozen=True)
class ToCheck:
    """A recording to listen to, and mean cosine similarities.

    Attributes:
        kind: Why: `like_another`, it is more like another person than like the other recordings of its own;
            `least_like_own`, it holds embeddings that are no more like their own person than `joined`, or that are
            under `held`; `alike_turns`, it holds one of the two most alike embeddings of the two most alike people.
        person: The person it is filed under.
        recording: Its name in `recordings`, or the key of its embedding without them.
        own: How alike it is to the other recordings of that person, None if there are none.
        like: The other person whom it is the most like, or the other of the two most alike people.
        similarity: How alike it is to that person's recordings.
        embedding: The key of its embedding that is the reason: the most like that person, the least like its own, or
            the one of the two most alike.
    """

    kind: str
    person: str
    recording: str
    own: float | None
    like: str
    similarity: float
    embedding: str


@dataclass(frozen=True)
class BandChoice:
    """What `choose_band` found: print it, or take `to_dict()`, `to_frame("people")` or `to_frame("to_check")`.

    Attributes:
        band: The two similarities to give `signal.group_embeddings`, None when these people overlap, or are so alike
            that no second number under 1 is `margin` above `joined`.
        most_alike: The two known people whom the grouping joins first.
        joined: The highest similarity at which it joins them. A second number of `band` above it keeps all known
            people apart, one at or below it does not.
        held: The mean similarity to the other recordings of their own person that 95 % of the embeddings reach.
        overlap: The share of the embeddings that are no more like their own person than `joined`.
        to_check: The recordings to listen to, by `kind` in the order of `ToCheck.kind`: those more like another person,
            the most like them first; those with the embeddings that are the least like their own person, the least
            first; and without a band the two that hold the two most alike turns.
        people: Each known person.
        embeddings: How many embeddings were given.
        same_recording: Pairs of embeddings of one person that were left out of `held`, being of one recording.
        recordings_given: Whether the recording of each embedding was said.
        space: The space of the embeddings, the only one the band is for.
        margin: The least distance kept between `joined` and the second number of `band`.
    """

    band: tuple[float, float] | None
    most_alike: tuple[str, str]
    joined: float
    held: float
    overlap: float
    to_check: tuple[ToCheck, ...]
    people: Mapping[str, KnownPerson]
    embeddings: int
    same_recording: int
    recordings_given: bool
    space: str
    margin: float

    @property
    def reason(self) -> str | None:
        """Why there is no band, None when there is one."""
        if self.band is not None:
            return None
        first, second = self.most_alike
        joined = f"{first} and {second} are joined at {self.joined:.3f}"
        if self.held > self.joined:
            return f"There is no room for a band: {joined}, and no number under 1 is {self.margin} above that."
        return (
            f"These people overlap: {joined}, and {self.overlap:.0%} of the embeddings are no more than that like "
            f"their own person ({DEFAULTS['held_share']:.0%} are at least {self.held:.3f})."
        )

    @property
    def what_to_do(self) -> tuple[str, ...]:
        """What to do when there is no band, the first thing first; empty when there is one."""
        if self.band is not None:
            return ()
        first, second = self.most_alike
        return (
            "First check the names of the recordings below and listen to them: one wrong name or odd turn is enough.",
            f"Then add recordings of {first} and {second}, or group these people by hand.",
            "You can also give a `band` yourself, knowing that these two may be merged: this rule finds none in about "
            "a third of the simulated cases where one could work.",
        )

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before using the band."""
        return tuple(_notes(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the choice as plain JSON values, with its reason, what to do and notes."""
        found: dict[str, Any] = plain(self)
        return found | {"reason": self.reason, "what_to_do": list(self.what_to_do), "notes": list(self.notes)}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `people`, a row per person, or `to_check`, a row per recording, as a data frame.

        Raises:
            ValueError: `name` is another.
            MissingExtra: pandas is not installed.
        """
        people = ({"person": person} | plain(row) for person, row in self.people.items())
        tables = {
            "people": (("person", *(f.name for f in fields(KnownPerson))), people),
            "to_check": (tuple(f.name for f in fields(ToCheck)), map(plain, self.to_check)),
        }
        return data_frame(name, tables)

    def _shown_people(self) -> list[tuple[str, KnownPerson]]:
        """Return at most `max_rows` people: the two most alike, the one of the lowest `own`, and the closest."""
        rows = sorted(self.people.items(), key=lambda item: -item[1].nearest_similarity)
        lowest = min(rows, key=lambda item: math.inf if item[1].own is None else item[1].own)[0]
        first = {*self.most_alike, lowest}
        kept = {name for name, _ in sorted(rows, key=lambda item: item[0] not in first)[: DEFAULTS["max_rows"]]}
        return [item for item in rows if item[0] in kept]

    def __str__(self) -> str:
        """Return the band or that there is none, who is most alike, what to listen to, the people, and the notes."""
        first, second = self.most_alike
        band = "no band" if self.band is None else f"band=({self.band[0]:.3f}, {self.band[1]:.3f})"
        rows = self._shown_people()
        table = [(name, _shown(row.own), row.nearest, _shown(row.nearest_similarity)) for name, row in rows]
        more = len(self.people) - len(rows)
        within = (
            f" in {sum(row.recordings for row in self.people.values())} recordings" if self.recordings_given else ""
        )
        parts = [
            f"{band}, from {self.embeddings} embeddings of {len(self.people)} people{within}"
            + ("" if self.recordings_given else f"\n{_paragraph(NO_RECORDINGS)}"),
            _paragraph(
                f"The most alike are {first} and {second}: the grouping joins them when the second number of `band` is "
                f"{self.joined:.3f} or lower. {RELATIVES}"
            ),
            _paragraph(
                f"{DEFAULTS['held_share']:.0%} of the embeddings are at least {self.held:.3f} like their own person, "
                f"on average over that person's other {'recordings' if self.recordings_given else 'embeddings'}."
            )
            if self.held > self.joined
            else "",
            bullets("Why there is no band, and what to do", [self.reason, *self.what_to_do] if self.reason else []),
            *self._to_listen(),
            text_table(("person", "own", "nearest", "similarity"), table)
            + (f'\nand {more} more, all in `to_frame("people")`' if more else ""),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)

    def _to_listen(self) -> Iterator[str]:
        first, second = self.most_alike
        for kind, title in TO_LISTEN.items():
            rows = [row for row in self.to_check if row.kind == kind]
            said = [_two_turns(*rows)] if kind == "alike_turns" and rows else list(map(self._listed, rows))
            yield bullets(title.format(first=first, second=second), _some(said))

    def _listed(self, row: ToCheck) -> str:
        others = "recordings" if self.recordings_given else "embeddings"
        own = f"{row.recording} of {row.person}: {_shown(row.own)} like their other {others}"
        most = f", {row.similarity:.3f} like {row.like}" if row.kind == "like_another" else ""
        which = "most" if row.kind == "like_another" else "least"
        return own + most + ("" if row.embedding == row.recording else f", the {which} in {row.embedding}")


def _two_turns(one: ToCheck, other: ToCheck) -> str:
    said = [
        f"{row.recording} of {row.person}" + ("" if row.embedding == row.recording else f" in {row.embedding}")
        for row in (one, other)
    ]
    return " and ".join(said)


def _paragraph(text: str) -> str:
    return textwrap.fill(text, WIDTH, break_on_hyphens=False, break_long_words=False)


def _some(found: Sequence[str]) -> list[str]:
    """Return the first `max_listed` of `found` and how many more there are."""
    most = DEFAULTS["max_listed"]
    return [*found[:most], *([f"and {len(found) - most} more"] if len(found) > most else [])]


def _shown(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _notes(choice: BandChoice) -> Iterator[str]:
    yield (
        "Tested on made-up vectors only, never on real voices or faces. Check the groups on recordings that you kept "
        "back."
    )
    if choice.band is not None:
        upper = choice.band[1]
        under = {name: row.own for name, row in choice.people.items() if row.own is not None and row.own < upper}
        yield "One person can still end up as two groups: look at `may_be_one` of the grouping." + (
            f" The likeliest are those whose `own` is under the second number; listen to their recordings: "
            f"{', '.join(_some(list(under)))}."
            if under
            else ""
        )
    yield "The similarities in the table are means. People can be joined at a higher one, so take no band from them."


def _names(given: Mapping[str, object], embeddings: Mapping[str, object], what: str) -> list[str]:
    """Return the name `given` has for each of `embeddings`, in their order.

    Raises:
        ValueError: the two do not have the same keys, or a name is missing.
    """
    without, extra = embeddings.keys() - given.keys(), given.keys() - embeddings.keys()
    if without or extra:
        raise ValueError(
            f"{what}= must have the keys of the embeddings: {len(without)} of these are not in it, and {len(extra)} of "
            "its keys have no embedding"
        )
    names = [as_name(given[key]) for key in embeddings]
    if missing := names.count(None):
        raise ValueError(f"{missing} of {len(names)} names in {what}= are missing")
    return [name for name in names if name is not None]


def _vectors(given: Mapping[str, object]) -> list[Embedding]:
    """Return the embeddings of `given`, each an `Embedding` or its wire form.

    Raises:
        TypeError: one is something else.
        ValueError: there are more than the grouping clusters.
    """
    found = [kernel_value(value) for value in given.values()]
    if len(found) > MOST:
        raise ValueError(f"{len(found)} embeddings; give at most {MOST}, as many as the grouping clusters by default")
    other = next((type(value).__name__ for value in found if not isinstance(value, Embedding)), None)
    if other:
        raise TypeError(f"embeddings= holds a {other}; give an Embedding for each key")
    return [value for value in found if isinstance(value, Embedding)]


def _refuse_few(recordings: numpy.ndarray, given: bool) -> None:
    """Refuse fewer people than a band is suggested from, given how many `recordings` each has.

    Raises:
        ValueError: they are too few.
    """
    people, each = DEFAULTS["min_people"], DEFAULTS["min_recordings"]
    of = "recordings" if given else "embeddings"
    if len(recordings) < people:
        raise ValueError(
            f"{len(recordings)} people; give at least {people}, with {each} or more {of} each: fewer say little about "
            "how alike others are"
        )
    enough = int((recordings >= each).sum())
    if enough < people:
        raise ValueError(
            f"{enough} of {len(recordings)} people have {each} or more {of}; a band is suggested from {people} such "
            f"people or more. With one recording of a person, nothing says how alike their recordings are."
        )


def _refuse_copies(units: numpy.ndarray, recording: numpy.ndarray, keys: Sequence[str]) -> None:
    """Refuse equal embeddings of different recordings: a copy is as alike as can be and raises the band.

    Raises:
        ValueError: there are such embeddings.
    """
    first: dict[bytes, int] = {}
    copies = [
        f"{keys[at]} and {keys[i]}"
        for i, row in enumerate(units + 0.0)
        if recording[at := first.setdefault(row.tobytes(), i)] != recording[i]
    ]
    if copies:
        raise ValueError(
            f"embeddings filed under different recordings are equal: {', '.join(_some(copies))}. Keep one of each "
            "copy, or give both the same person and recording if they are from one"
        )


def _first_joined(units: numpy.ndarray, person: numpy.ndarray) -> tuple[int, int, float]:
    """Return the two people whom the grouping joins first and the similarity at which it does.

    Every cluster before that merge is of one person, and a later merge is at no higher similarity.
    """
    of = dict(enumerate(person.tolist()))
    for step, (left, right, distance, _) in enumerate(merges(units).tolist()):
        first, second = of[int(left)], of[int(right)]
        if first != second:
            return min(first, second), max(first, second), float(cosines(numpy.array(1.0 - distance)))
        of[len(units) + step] = first
    raise ValueError("one person")


def _to_own(units: numpy.ndarray, person: numpy.ndarray, recording: numpy.ndarray) -> numpy.ndarray:
    """Return each embedding's mean cosine to those of the other recordings of its person, NaN without one."""
    whole, in_person = group_sums(units, person, int(person.max()) + 1)
    part, in_recording = group_sums(units, recording, int(recording.max()) + 1)
    others = in_person[person] - in_recording[recording]
    similarity = numpy.einsum("ij,ij->i", units, whole[person] - part[recording])
    return numpy.where(others > 0, cosines(similarity / numpy.maximum(others, 1)), numpy.nan)


@dataclass(frozen=True)
class _Known:
    """The known embeddings in rows, and for each its key, the number of its person and of its recording.

    `names` are the people and `held_in` the person and name of each recording, by number; `own` is what `_to_own` gave.
    """

    units: numpy.ndarray
    keys: Sequence[str]
    person: numpy.ndarray
    recording: numpy.ndarray
    names: Sequence[str]
    held_in: Sequence[tuple[str, str]]
    own: numpy.ndarray

    def to_check(self, joined: float, held: float, alike: tuple[int, int] | None) -> Iterator[ToCheck]:
        """Yield the recordings to listen to: `alike` are the two most alike people when there is no band."""
        count = len(self.held_in)
        whole, in_person = group_sums(self.units, self.person, len(self.names))
        part, size = group_sums(self.units, self.recording, count)
        of = numpy.zeros(count, dtype=int)
        of[self.recording] = self.person
        between = cosines(part @ whole.T / numpy.outer(size, in_person))
        between[numpy.arange(count), of] = -numpy.inf
        # every embedding of a recording is compared with the same others, so the mean of theirs is the recording's
        own = cosines(numpy.bincount(self.recording, self.own, count) / size)
        turns = [numpy.flatnonzero(self.recording == i) for i in range(count)]

        def found(kind: str, i: int, like: int, turn: int) -> ToCheck:
            mean = None if math.isnan(own[i]) else float(own[i])
            similarity = float(between[i, like])
            return ToCheck(kind, *self.held_in[i], mean, self.names[like], similarity, self.keys[turn])

        nearest, most = between.argmax(axis=1), between.max(axis=1)
        others = [i for i in numpy.argsort(-most, kind="stable").tolist() if most[i] > own[i]]
        for i in others:
            to_like = self.units[turns[i]] @ whole[nearest[i]]
            yield found("like_another", i, nearest[i], turns[i][to_like.argmax()])
        pair = [] if alike is None else self._alike_turns(*alike)
        low = set(self.recording[(self.own <= joined) | (self.own < held)].tolist())
        low -= {*others, *self.recording[pair].tolist()}
        for i in sorted(low, key=lambda i: own[i]):
            yield found("least_like_own", i, nearest[i], turns[i][self.own[turns[i]].argmin()])
        for turn, like in zip(pair, (alike or ())[::-1], strict=True):
            yield found("alike_turns", self.recording[turn], like, turn)

    def _alike_turns(self, first: int, second: int) -> list[int]:
        """Return the row of each of the two people whose cosine with the other's is the highest."""
        rows, columns = (numpy.flatnonzero(self.person == who) for who in (first, second))
        pairs = cosines(self.units[rows] @ self.units[columns].T)
        row, column = numpy.unravel_index(pairs.argmax(), pairs.shape)
        return [int(rows[row]), int(columns[column])]


def choose_band(
    embeddings: Mapping[str, Embedding | Mapping[str, object]],
    people: Mapping[str, object],
    recordings: Mapping[str, object] | None = None,
    *,
    margin: float = DEFAULTS["margin"],
) -> BandChoice:
    """Return a `band` for `signal.group_embeddings` from embeddings of people you know.

    The first number is the highest similarity at which the grouping joins two of these people. The second is the mean
    similarity to their own person that 95 % of the embeddings reach, or `margin` above the first where that is higher.
    When the first is not below that mean similarity, these people overlap: there is no band, and the result says who,
    which recordings to listen to and what to do.

    People more alike than the two most alike known ones may be merged. Include relatives if you study families. In a
    simulation, more than 2 % of the turns went to another person in 26.7 % of the runs with only strangers known, no
    better than with a fixed band of 0.4 to 0.6. With relatives known it was 2.1 %, when the new people were about as
    alike as the known ones; more alike ones are merged far more often. One person had two groups in 9.8 %, and there
    was no band in about a third of the cases where one could work. These were made-up vectors, not real voices or
    faces.

    ```python
    choice = sl.evaluation.choose_band(embeddings, people, recordings)
    print(choice)
    if choice.band:
        task = sl.signal.GroupEmbeddings(band=choice.band)
    ```

    Args:
        embeddings: An embedding for each key, such as a recording's id or a turn's, all of one space.
        people: Who each of them is of, by the same keys: three people or more with two recordings each. One name for
            each person, such as `f1_parent`, and not for a role: the parents of two families are two people.
        recordings: Which recording each of them is from, by the same keys. Embeddings of one recording are alike for
            the recording's sake too, so they are not compared with each other. Without it each counts as a recording.
        margin: The least distance of the second number above the similarity at which two known people are joined.

    Raises:
        ValueError: the keys differ, a name is missing, `margin` is not between 0 and 1, there are too few people with
            several recordings, embeddings of different recordings are equal, or there are more embeddings than the
            grouping clusters.
        TypeError: an argument is not a mapping, or a value of `embeddings` is not an embedding.
        ContentFault: the embeddings differ in space or size, or one is all zeros.
    """
    if not (math.isfinite(margin) and 0 <= margin <= 1):
        raise ValueError(f"margin is a distance between two similarities, from 0 to 1, got {margin}")
    for what, given in (("embeddings", embeddings), ("people", people), ("recordings", recordings or {})):
        if not isinstance(given, Mapping):
            raise TypeError(f"{what}= is a {type(given).__name__}; give a mapping by recording or turn, such as a dict")
    of = _names(people, embeddings, "people")
    within = list(embeddings) if recordings is None else _names(recordings, embeddings, "recordings")
    vectors = _vectors(embeddings)
    space = one_space(vectors, "embeddings of known people")
    names = ordered(of)
    person = codes(of, names)
    held_in = list(dict.fromkeys(zip(of, within, strict=True)))
    recording = codes(list(zip(of, within, strict=True)), held_in)
    in_recording = numpy.bincount(recording)
    each = numpy.bincount(codes([name for name, _ in held_in], names))
    _refuse_few(each, recordings is not None)
    units = unit_vectors(vectors)
    keys = list(embeddings)
    _refuse_copies(units, recording, keys)
    first, second, joined = _first_joined(units, person)
    own = _to_own(units, person, recording)
    held = float(numpy.nanquantile(own, 1 - DEFAULTS["held_share"]))
    second_number = float(cosines(numpy.array(max(held, joined + margin))))
    band = (joined, second_number) if held > joined and second_number < 1 else None
    known = _Known(units, keys, person, recording, names, held_in, own)
    return BandChoice(
        band=band,
        most_alike=(names[first], names[second]),
        joined=joined,
        held=held,
        overlap=float(numpy.mean(own[~numpy.isnan(own)] <= joined)),
        to_check=tuple(known.to_check(joined, held, None if band else (first, second))),
        people=FrozenMapping(_people(names, units, person, own, each)),
        embeddings=len(vectors),
        same_recording=int((in_recording * (in_recording - 1) // 2).sum()),
        recordings_given=recordings is not None,
        space=space,
        margin=margin,
    )


def _people(
    names: Sequence[str], units: numpy.ndarray, person: numpy.ndarray, own: numpy.ndarray, recordings: numpy.ndarray
) -> dict[str, KnownPerson]:
    """Return what was given of each of `names`, the similarity to the own person and to the nearest other one."""
    total, size = group_sums(units, person, len(names))
    mean = total / size[:, None]
    between = cosines(mean @ mean.T)
    numpy.fill_diagonal(between, -numpy.inf)
    nearest = between.argmax(axis=1)
    return {
        name: KnownPerson(
            embeddings=int(size[i]),
            recordings=int(recordings[i]),
            own=float(own[person == i].mean()) if recordings[i] > 1 else None,
            nearest=names[nearest[i]],
            nearest_similarity=float(between[i, nearest[i]]),
        )
        for i, name in enumerate(names)
    }
