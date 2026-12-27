"""The `band` of `signal.group_embeddings`, suggested from embeddings of people one knows."""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy
from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.results import Embedding

from senselab.evaluation._codes import codes
from senselab.evaluation._output import bullets, data_frame, plain, text_table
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
MOST = GroupEmbeddingsParams.model_fields["max_clustered"].default
"""The most embeddings taken: as many as the grouping clusters with one another by default."""
RELATIVES = "People more alike than these two may be merged. Include relatives if you study families."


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


@dataclass(frozen=True)
class BandChoice:
    """What `choose_band` found: print it, or take `to_dict()` or `to_frame("people")`.

    Attributes:
        band: The two similarities to give `signal.group_embeddings`, None when these people overlap.
        most_alike: The two known people whom the grouping joins first.
        joined: The highest similarity at which it joins them. A second number of `band` above it keeps all known
            people apart, one at or below it does not.
        held: The mean similarity to the other recordings of their own person that 95 % of the embeddings reach.
        overlap: The share of the embeddings that are no more like their own person than `joined`.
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
    people: Mapping[str, KnownPerson]
    embeddings: int
    same_recording: int
    recordings_given: bool
    space: str
    margin: float

    @property
    def reason(self) -> str | None:
        """Why there is no band and what to do about it, None when there is one."""
        if self.band is not None:
            return None
        first, second = self.most_alike
        return (
            f"These people overlap: {first} and {second} are joined at {self.joined:.3f}, and {self.overlap:.0%} of "
            f"the embeddings are no more than that like their own person. Add recordings of {first} and {second}, "
            "listen to them, or group these people by hand. You can also give a `band` yourself, knowing that these "
            "two may be merged."
        )

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before using the band."""
        return tuple(_notes(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the choice as plain JSON values, with its reason and notes."""
        found: dict[str, Any] = plain(self)
        return found | {"reason": self.reason, "notes": list(self.notes)}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `people` as a data frame, with a row per person.

        Raises:
            ValueError: `name` is another.
            MissingExtra: pandas is not installed.
        """
        columns = ("person", *(f.name for f in fields(KnownPerson)))
        return data_frame(
            name, {"people": (columns, ({"person": person} | plain(row) for person, row in self.people.items()))}
        )

    def __str__(self) -> str:
        """Return the band or that there is none, the two most alike people, the people as a table, and the notes."""
        first, second = self.most_alike
        band = "no band" if self.band is None else f"band=({self.band[0]:.3f}, {self.band[1]:.3f})"
        rows = sorted(self.people.items(), key=lambda item: -item[1].nearest_similarity)
        shown = [
            (person, _shown(row.own), row.nearest, _shown(row.nearest_similarity))
            for person, row in rows[: DEFAULTS["max_rows"]]
        ]
        more = len(rows) - len(shown)
        recordings = f" in {sum(row.recordings for _, row in rows)} recordings" if self.recordings_given else ""
        parts = [
            f"{band}, from {self.embeddings} embeddings of {len(rows)} people{recordings}",
            f"The most alike are {first} and {second}: the grouping joins them at similarities up to {self.joined:.3f}."
            f"\n{RELATIVES}",
            f"{DEFAULTS['held_share']:.0%} of the embeddings are at least {self.held:.3f} like their own person, on "
            "average over that person's other recordings.",
            bullets("Why there is no band", [self.reason] if self.reason else []),
            text_table(("person", "own", "nearest", "similarity"), shown) + (f"\nand {more} more" if more else ""),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def _shown(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _notes(choice: BandChoice) -> Iterator[str]:
    if choice.recordings_given:
        yield (
            f"{choice.same_recording} pairs of embeddings of one person in one recording were left out of the "
            "similarity to the own person: they are alike for the recording's sake too."
        )
    else:
        yield (
            "No recordings= was given, so each embedding counts as a recording of its own. If several are from one "
            "recording, give it: otherwise the band is too strict, and one person ends up in several groups."
        )
    yield "The similarities in the table are means. People can be joined at a higher one, so take no band from them."
    if choice.band is not None:
        yield "One person can still end up as two groups: look at `may_be_one` of the grouping."
        yield "Check the groups on recordings that you kept back."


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
    enough = int((recordings >= each).sum())
    if enough < people:
        of = "recordings" if given else "embeddings"
        raise ValueError(
            f"{enough} of {len(recordings)} people have {each} or more {of}; a band is suggested from {people} such "
            f"people or more. With one recording of a person, nothing says how alike their recordings are."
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
    When the first is not below that mean similarity, these people overlap: there is no band, and the result says who
    and what to do.

    People more alike than the two most alike known ones may be merged. Include relatives if you study families: with
    only strangers known, more than 2 % of the turns went to another person in 26.7 % of the runs of a simulation, no
    better than with a fixed band of 0.4 to 0.6. With relatives known it was 2.1 %, one person had two groups in
    9.8 %, and there was no band in about a third of the cases where one could work. These were made-up vectors, not
    real voices or faces.

    ```python
    choice = sl.evaluation.choose_band(embeddings, people, recordings)
    print(choice)
    if choice.band:
        task = sl.signal.GroupEmbeddings(band=choice.band)
    ```

    Args:
        embeddings: An embedding for each key, such as a recording's id or a turn's, all of one space.
        people: Who each of them is of, by the same keys: three people or more with two recordings each.
        recordings: Which recording each of them is from, by the same keys. Embeddings of one recording are alike for
            the recording's sake too, so they are not compared with each other. Without it each counts as a recording.
        margin: The least distance of the second number above the similarity at which two known people are joined.

    Raises:
        ValueError: the keys differ, a name is missing, `margin` is not between 0 and 1, there are too few people with
            several recordings, or there are more embeddings than the grouping clusters.
        TypeError: a value of `embeddings` is not an embedding.
        ContentFault: the embeddings differ in space or size, or one is all zeros.
    """
    if not (math.isfinite(margin) and 0 <= margin <= 1):
        raise ValueError(f"margin is a distance between two similarities, from 0 to 1, got {margin}")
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
    first, second, joined = _first_joined(units, person)
    own = _to_own(units, person, recording)
    held = float(numpy.nanquantile(own, 1 - DEFAULTS["held_share"]))
    band = (joined, float(cosines(numpy.array(max(held, joined + margin))))) if held > joined else None
    return BandChoice(
        band=band,
        most_alike=(names[first], names[second]),
        joined=joined,
        held=held,
        overlap=float(numpy.mean(own[~numpy.isnan(own)] <= joined)),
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
