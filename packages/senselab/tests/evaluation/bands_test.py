"""`choose_band`: the band it gives, when it gives none, what it always says, and what it refuses."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.evaluation import BandChoice, choose_band
from senselab.evaluation.bands import DEFAULTS, MOST
from senselab.signal.tasks.group_embeddings import GroupEmbeddingsParams, clusters, group, unit_vectors
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import wire_form
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

TESTED = json.loads((Path(__file__).parent / "data" / "choose_band.json").read_text())["sets"]
"""Made-up sets with what the script of the simulation gave for them."""
ANGLES = {"ada": (0, 10, 4, 14), "ben": (60, 70, 64, 74), "cleo": (180, 190, 184, 194)}
"""Three people in a plane, in degrees: the first two values are of one recording, the others of a second."""


def _embedding(degrees: float, space: str = "made-up") -> Embedding:
    return Embedding(vector=[numpy.cos(numpy.radians(degrees)), numpy.sin(numpy.radians(degrees))], space=space)


def _mean_cosine(*degrees: float) -> float:
    return float(numpy.mean(numpy.cos(numpy.radians(degrees))))


def _known(angles: Mapping[str, tuple[float, ...]] = ANGLES) -> dict[str, Any]:
    """Return the arguments for `angles`, two embeddings per recording."""
    turns = {f"{who}-{i}": (who, i, at) for who, held in angles.items() for i, at in enumerate(held)}
    return {
        "embeddings": {turn: _embedding(at) for turn, (_, _, at) in turns.items()},
        "people": {turn: who for turn, (who, _, _) in turns.items()},
        "recordings": {turn: f"{who}-{i // 2}" for turn, (who, i, _) in turns.items()},
    }


def _tested(case: Mapping[str, Any], *, recordings: bool) -> BandChoice:
    vectors = [Embedding(vector=numpy.array(row.split(), dtype=float), space="made-up") for row in case["vectors"]]
    people, of = case["person"].split(), case["recording"].split()
    return choose_band(
        {str(i): vector for i, vector in enumerate(vectors)},
        {str(i): person for i, person in enumerate(people)},
        {str(i): recording for i, recording in enumerate(of)} if recordings else None,
    )


@pytest.mark.parametrize("case", TESTED, ids=[case["what"] for case in TESTED])
def test_the_bands_are_those_of_the_simulation(case: Mapping[str, Any]) -> None:
    """The numbers known about the rule are of a script, so what ships gives the same bands."""
    chosen = _tested(case, recordings=True)
    assert (chosen.joined, chosen.held) == pytest.approx((case["joined"], case["held"]), abs=1e-8)
    for given, band in ((True, case["band_with_recordings"]), (False, case["band_without"])):
        assert _tested(case, recordings=given).band == (None if band is None else pytest.approx(tuple(band), abs=1e-8))


def test_the_tested_sets_hold_one_without_a_band() -> None:
    """Both ways to the second number and an overlap are among the sets."""
    chosen = [_tested(case, recordings=True) for case in TESTED]
    assert [c.band is None for c in chosen].count(True) == 1
    second = [(c.band[1] > c.held + 1e-9) for c in chosen if c.band]
    assert True in second and False in second


def test_both_numbers_on_angles() -> None:
    """Ada and Ben are 60 degrees apart; the band runs from where they are joined to what the recordings hold."""
    chosen = choose_band(**_known())
    assert chosen.most_alike == ("ada", "ben")
    assert chosen.joined == pytest.approx(
        _mean_cosine(*(b - a for a in ANGLES["ada"] for b in ANGLES["ben"])), abs=1e-8
    )
    own = [_mean_cosine(4, 14), _mean_cosine(6, 4), _mean_cosine(4, 6), _mean_cosine(14, 4)] * 3
    assert chosen.held == pytest.approx(numpy.quantile(own, 0.05), abs=1e-8)
    assert chosen.band == pytest.approx((chosen.joined, chosen.held), abs=1e-9)
    assert (chosen.embeddings, chosen.same_recording, chosen.overlap) == (12, 6, 0.0)


def test_the_band_groups_the_known_people_apart() -> None:
    """The band goes into the grouping as it is, and `joined` is where the grouping joins the two people."""
    known = _known()
    chosen = choose_band(**known)
    embeddings, people = list(known["embeddings"].values()), list(known["people"].values())
    assert chosen.band is not None
    result = group(embeddings, GroupEmbeddingsParams(band=chosen.band))
    pairs = {(label, who) for label, who in zip(result.label, people, strict=True) if label}
    assert len(pairs) == len({label for label, _ in pairs}) and {who for _, who in pairs} == set(ANGLES)
    units = unit_vectors(embeddings)
    apart, joined = (clusters(units, chosen.joined + step, MOST) for step in (1e-6, -1e-6))
    assert (len(set(apart)), len(set(joined))) == (3, 2)


def test_a_margin_moves_the_second_number_alone() -> None:
    """The margin counts where it is more than the embeddings hold; at a cosine of 1 only copies would be joined."""
    known = _known()
    plain = choose_band(**known, margin=0)
    wide = choose_band(**known, margin=0.499)
    assert plain.band == pytest.approx((plain.joined, plain.held), abs=1e-9)
    assert wide.band == pytest.approx((plain.joined, plain.joined + 0.499))
    full = choose_band(**known, margin=1)
    assert full.band is None and "no number under 1 is 1 above that" in str(full)
    assert choose_band(**known).margin == DEFAULTS["margin"]


def test_people_who_overlap_get_no_band_but_the_report() -> None:
    """There is nothing to pass on; who overlaps, both similarities and what to do are said."""
    chosen = choose_band(**_known(ANGLES | {"ben": (5, 40, 45, 12)}))
    assert chosen.band is None and chosen.joined >= chosen.held and chosen.overlap > 0
    assert chosen.reason is not None
    for said in (
        "ada and ben",
        f"{chosen.joined:.3f}",
        "add recordings",
        "check the names",
        "by hand",
        "`band` yourself",
    ):
        assert said in " ".join((chosen.reason, *chosen.what_to_do))
    shown = str(chosen)
    assert shown.startswith("no band") and chosen.reason in " ".join(shown.split()) and f"{chosen.held:.3f}" in shown
    assert "band=" not in shown
    assert chosen.to_dict()["band"] is None and chosen.to_dict()["reason"] == chosen.reason
    first, *rest = chosen.to_dict()["what_to_do"]
    assert first.startswith("First check the names") and len(rest) == 2 and choose_band(**_known()).what_to_do == ()


@pytest.mark.parametrize("ben", [ANGLES["ben"], (5, 40, 45, 12)], ids=["a band", "no band"])
def test_the_most_alike_and_the_warning_are_always_printed(ben: tuple[float, ...]) -> None:
    """A reader who knows only strangers cannot miss what the band does not cover."""
    chosen = choose_band(**_known(ANGLES | {"ben": ben}))
    shown = str(chosen)
    said = " ".join(shown.split())
    assert f"are ada and ben: the grouping joins them when the second number of `band` is {chosen.joined:.3f}" in said
    assert "People more alike than these two may be merged: this says nothing about them." in said
    assert "Include relatives if you study families. If these are all strangers, a family can be merged" in said
    assert "never on real voices or faces" in said


def _named(chosen: BandChoice, kind: str) -> list[tuple[str, str]]:
    return [(row.recording, row.embedding) for row in chosen.to_check if row.kind == kind]


def test_a_recording_under_a_wrong_name_is_the_first_to_check() -> None:
    """One of ben's recordings is filed under ada."""
    chosen = choose_band(**_known(ANGLES | {"ada": (0, 10, 4, 14, 62, 65)}))
    assert chosen.band is None and chosen.most_alike == ("ada", "ben")
    found = chosen.to_check[0]
    assert (found.kind, found.person, found.like) == ("like_another", "ada", "ben")
    assert _named(chosen, "like_another") == [("ada-2", "ada-5")]
    assert "ada-2" not in dict(_named(chosen, "least_like_own")) and dict(_named(chosen, "least_like_own"))
    assert found.own == pytest.approx(_mean_cosine(62, 52, 58, 48, 65, 55, 61, 51))
    assert found.similarity == pytest.approx(_mean_cosine(2, 8, 2, 12, 5, 5, 1, 9))
    assert (
        "check first that these are filed under the right person\n"
        f"- ada-2 of ada: {found.own:.3f} like their other recordings, {found.similarity:.3f} like ben, "
        "the most in ada-5" in str(chosen)
    )
    assert list(chosen.to_frame("to_check")["recording"])[0] == "ada-2"


def test_among_recordings_like_another_person_the_most_like_them_is_first() -> None:
    """Two of ada's are more like ben than like her others; the order is their likeness to him, not the difference."""
    chosen = choose_band(**_known(ANGLES | {"ada": (0, 1, 100, 101, 50, 51, 2, 3)}))
    rows = [row for row in chosen.to_check if row.kind == "like_another"]
    assert [row.recording for row in rows] == ["ada-2", "ada-1"]
    assert [row.similarity > (row.own or 0) + 0.5 for row in rows] == [False, True]
    assert not {"ada-1", "ada-2"} & {recording for recording, _ in _named(chosen, "least_like_own")}


def test_a_noisy_recording_is_named_though_two_others_are_joined() -> None:
    """Dan's is unlike everybody's, and ada and ben are the two whom the grouping joins."""
    held = _known({"ada": (0, 1, 4, 5, 2, 3), "ben": (40, 41, 44, 45, 42, 43), "dan": (180, 181, 184, 185, 270, 271)})
    chosen = choose_band(**held)
    assert chosen.band is None and chosen.most_alike == ("ada", "ben")
    assert _named(chosen, "like_another") == []
    assert _named(chosen, "least_like_own")[0] == ("dan-2", "dan-5") and len(_named(chosen, "least_like_own")) == 3
    assert "- dan-2 of dan: 0.0" in str(chosen) and "listen for noise or a second voice" in str(chosen)


def test_with_a_band_the_embeddings_under_held_are_named() -> None:
    """They set the second number, so they are the ones to listen to; the rest and the two alike turns are not."""
    many = {who: tuple(at + i / 10 for i in range(40)) for who, at in (("ada", 0), ("ben", 90))}
    chosen = choose_band(**_known(many | {"cleo": (180, 180.5, 220, 220.5)}))
    assert chosen.band is not None and {row.kind for row in chosen.to_check} == {"least_like_own"}
    assert {recording for recording, _ in _named(chosen, "least_like_own")} == {"cleo-0", "cleo-1"}


def test_the_two_most_alike_turns_are_named_without_a_band() -> None:
    """One turn each of ada and ben are alike, their recordings are not; neither recording is listed twice."""
    chosen = choose_band(**_known({"ada": (0, 1, 3, 40), "ben": (80, 81, 78, 42), "cleo": (180, 190, 184, 194)}))
    assert chosen.band is None and _named(chosen, "like_another") == []
    assert _named(chosen, "alike_turns") == [("ada-1", "ada-3"), ("ben-1", "ben-3")]
    assert [row.like for row in chosen.to_check if row.kind == "alike_turns"] == ["ben", "ada"]
    assert not {"ada-1", "ben-1"} & {recording for recording, _ in _named(chosen, "least_like_own")}
    shown = str(chosen)
    assert "The two most alike turns of ada and ben: listen for a noise they share" in shown
    assert "\n- ada-1 of ada in ada-3 and ben-1 of ben in ben-3\n" in shown
    single = _known({"ada": (0, 1, 3, 40), "ben": (78, 42), "cleo": (180, 190, 184, 194), "dan": (270, 271, 272, 273)})
    assert [row.own for row in choose_band(**single).to_check if row.person == "ben"] == [None]


def test_a_long_list_is_printed_in_part() -> None:
    """Every recording of two people who are one is to be listened to."""
    angles = {who: tuple(i + at for i in range(0, 80, 5)) for who, at in (("ada", 0), ("ben", 0.5), ("cleo", 180))}
    chosen = choose_band(**_known(angles))
    more = len(_named(chosen, "like_another")) - DEFAULTS["max_listed"]
    assert more > 0 and f"- and {more} more\n" in str(chosen)
    lines = [line for line in str(chosen).splitlines() if " like ben" in line or " like ada" in line]
    assert len(lines) == DEFAULTS["max_listed"]


def test_who_may_be_split_is_named() -> None:
    """Few embeddings of cleo are among the 5 % that hold together less."""
    many = {who: tuple(at + i / 10 for i in range(40)) for who, at in (("ada", 0), ("ben", 90))}
    chosen = choose_band(**_known(many | {"cleo": (180, 180.5, 220, 220.5)}))
    assert chosen.band is not None and (chosen.people["cleo"].own or 1) < chosen.band[1]
    assert "`own` is under the second number; listen to their recordings: cleo." in " ".join(str(chosen).split())
    assert "listen to their recordings" not in str(choose_band(**_known()))


def test_nothing_held_is_no_band() -> None:
    """Where *held* is just *joined* there is no room: here every cosine is 0."""
    known = _known({who: (0, 0, 0, 0) for who in ANGLES})
    turns = [turn for i, turn in enumerate(known["embeddings"]) if i % 2]
    axes = {turn: Embedding(vector=row, space="made-up") for turn, row in zip(turns, numpy.eye(6), strict=True)}
    chosen = choose_band(axes, {turn: known["people"][turn] for turn in turns})
    assert (chosen.joined, chosen.held, chosen.overlap, chosen.band) == (0.0, 0.0, 1.0, None)


def test_copies_are_refused_by_name() -> None:
    """A copy under another id is as alike as can be and would raise the band; within a recording it does not count."""
    known = _known()
    known["embeddings"]["ben-2"] = known["embeddings"]["ada-1"]
    with pytest.raises(ValueError, match="different recordings are equal: ada-1 and ben-2"):
        choose_band(**known)
    choose_band(**_known(ANGLES | {"ada": (0, 0, 4, 14)}))


@pytest.mark.parametrize("what", ["embeddings", "people", "recordings"])
def test_a_list_is_refused(what: str) -> None:
    """The message says what to give."""
    known = _known()
    with pytest.raises(TypeError, match=f"{what}= is a list; give a mapping by recording or turn"):
        choose_band(**known | {what: list(known[what].values())})


def test_recordings_leave_out_pairs_of_one_recording() -> None:
    """Turns of one recording are more alike, so without `recordings` more seems to be held, and a note says so."""
    known = _known({who: (at, at + 1, at + 40, at + 41) for who, at in (("ada", 0), ("ben", 120), ("cleo", 240))})
    given = choose_band(**known)
    known["recordings"] = None
    without = choose_band(**known)
    assert given.held == pytest.approx(_mean_cosine(40, 41)) and without.held > given.held
    assert (given.same_recording, without.same_recording) == (6, 0)
    assert str(without).splitlines()[1].startswith("No recordings= was given") and "No recordings=" not in str(given)
    assert "person's other recordings" in str(given) and "person's other recordings" not in str(without)


def test_a_person_with_one_recording_counts_only_for_joining() -> None:
    """They have nothing to be compared with, but can be one of the two most alike."""
    known = _known(ANGLES | {"dan": (20, 22)})
    chosen = choose_band(**known)
    assert "dan" in chosen.most_alike
    assert chosen.people["dan"].own is None and chosen.people["dan"].recordings == 1
    assert chosen.held == choose_band(**_known()).held


def test_names_of_recordings_are_within_a_person() -> None:
    """`visit1` of two people is two recordings."""
    known = _known()
    same: dict[str, Any] = known | {
        "recordings": {turn: name.split("-")[1] for turn, name in known["recordings"].items()}
    }
    assert choose_band(**same) == choose_band(**known)


def test_the_order_and_the_names_change_nothing() -> None:
    """The keys say who is who, in whatever order the mappings are."""
    known = _known()
    turned: dict[str, Any] = {what: dict(reversed(held.items())) for what, held in known.items()}
    renamed = known | {
        "people": {turn: {"ada": "z", "ben": "y"}.get(who, who) for turn, who in known["people"].items()}
    }
    chosen = choose_band(**known)
    other = choose_band(**turned)
    assert (other.joined, other.held) == pytest.approx((chosen.joined, chosen.held), abs=1e-8)
    assert other.most_alike == chosen.most_alike and list(other.people) == list(chosen.people)
    assert choose_band(**renamed).band == chosen.band and choose_band(**renamed).most_alike == ("y", "z")


def test_wire_forms_are_taken_as_a_run_gives_them() -> None:
    """`results.outputs("embedding")` holds wire forms."""
    known = _known()
    wired: dict[str, Any] = known | {"embeddings": {turn: wire_form(e) for turn, e in known["embeddings"].items()}}
    assert choose_band(**wired) == choose_band(**known)


def test_the_people_are_a_table() -> None:
    """Each person's similarity to their own recordings and to the nearest other person, the most alike first."""
    chosen = choose_band(**_known())
    ada = chosen.people["ada"]
    assert (ada.embeddings, ada.recordings, ada.nearest) == (4, 2, "ben")
    assert ada.own is not None and ada.own > ada.nearest_similarity == pytest.approx(chosen.joined)
    assert str(chosen).index("\ncleo") > max(str(chosen).index("\nada"), str(chosen).index("\nben"))
    frame = chosen.to_frame("people")
    assert list(frame["person"]) == ["ada", "ben", "cleo"] and "nearest_similarity" in frame.columns
    json.dumps(chosen.to_dict(), allow_nan=False)


def test_many_people_are_printed_in_part() -> None:
    """The table always has the two whom the grouping joins first and the one least like themselves."""
    most = DEFAULTS["max_rows"]
    angles = {f"p{i:02}": (i * 25, i * 25 + 1, i * 25 + 2, i * 25 + 3) for i in range(most + 3)}
    chosen = choose_band(**_known(angles))
    assert 'and 3 more, all in `to_frame("people")`' in str(chosen) and len(chosen.people) == most + 3
    lowest = {f"near{i}": (i, i + 0.1, i + 0.2, i + 0.3) for i in range(most + 1)} | {"far": (180, 181, 215, 216)}
    shown = str(choose_band(**_known(lowest)))
    assert "\nfar " in shown and "and 2 more" in shown


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda k: k["people"].popitem(), "people= must have the keys .* 1 of these"),
        (lambda k: k["recordings"].update(other="r"), "recordings= must have the keys .* 1 of its keys"),
        (lambda k: k["people"].update({"ada-0": None}), "1 of 12 names in people= are missing"),
        (lambda k: k.update(margin=-0.1), "margin"),
        (lambda k: k.update(margin=float("nan")), "margin"),
        (lambda k: k.update(recordings=k["people"]), "0 of 3 people have 2 or more recordings; .* 3 such people"),
    ],
    ids=["no person", "no embedding", "no name", "negative margin", "nan margin", "one recording each"],
)
def test_a_call_that_does_not_fit_is_refused(change: Any, message: str) -> None:  # noqa: ANN401 - a change of the arguments
    """Each refusal says what is missing."""
    known = _known()
    change(known)
    with pytest.raises(ValueError, match=message):
        choose_band(**known)


def test_fewer_than_three_people_are_refused() -> None:
    """Two people say little about others; so do three of whom one has a single recording."""
    two = {who: ANGLES[who] for who in ("ada", "ben")}
    for angles, message in ((two, "2 people; give at least 3"), (two | {"cleo": (180, 190)}, "2 of 3 people have 2")):
        with pytest.raises(ValueError, match=message):
            choose_band(**_known(angles))


def test_too_many_embeddings_are_refused() -> None:
    """The grouping would cluster a sample of them, joining people elsewhere than all of them do."""
    known = {str(i): _embedding(i * 360 / (MOST + 1)) for i in range(MOST + 1)}
    with pytest.raises(ValueError, match=f"give at most {MOST}"):
        choose_band(known, dict.fromkeys(known, "ada"))
    known.popitem()
    assert choose_band(known, {turn: int(turn) * 3 // MOST for turn in known}).embeddings == MOST


def test_other_values_and_spaces_are_refused() -> None:
    """A value that is no embedding, two spaces, and an embedding without a direction."""
    known = _known()
    with pytest.raises(TypeError, match="holds a str"):
        choose_band(**known | {"embeddings": known["embeddings"] | {"ada-0": "ada.wav"}})
    with pytest.raises(ContentFault, match="give one space"):
        choose_band(**known | {"embeddings": known["embeddings"] | {"ben-0": _embedding(0, "another")}})
    with pytest.raises(ContentFault, match="no direction"):
        choose_band(
            **known | {"embeddings": known["embeddings"] | {"ben-0": Embedding(vector=[0, 0], space="made-up")}}
        )
