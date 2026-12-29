"""`benchmarks/word_masks.py`: how the words are cut to segments, and the numbers of its two tables."""

import contextlib
import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.fetch import DataManifest
from senselab_core.runtime.profiles import ExecutionProfile

pytestmark = pytest.mark.logic

REPOSITORY = Path(__file__).resolve().parents[4]
BENCHMARKS = REPOSITORY / "benchmarks"
CLUSTER_FIXTURE = REPOSITORY / "packages" / "senselab-core" / "tests" / "data" / "profiles" / "cluster.yaml"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("word_masks", BENCHMARKS / "word_masks.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module()
NS = bench.NS


def _words(*rows: tuple[float, float, str, str]) -> list[Any]:
    return [bench.Heard(*row) for row in rows]


def _texts(segments: list[list[Any]]) -> list[str]:
    return [" ".join(w.text for w in s) for s in segments]


def test_the_manifest_holds_the_annotations_and_every_sound_of_the_meetings() -> None:
    """The files the benchmark opens are the ones the manifest pins."""
    held = {f.path for f in DataManifest.load(BENCHMARKS / "manifests" / "ami-word-times.yaml").files}
    sounds = ["Array1-01", *(f"Headset-{i}" for i in range(len(bench.SPEAKERS)))]
    assert held == {"ami_public_manual_1.6.2.zip", *(f"{m}.{s}.wav" for m in bench.MEETINGS for s in sounds)}


def test_the_reference_holds_the_spoken_words_with_times_of_all_speakers(tmp_path: Path) -> None:
    """Punctuation, sounds that are no word and words without a time are left out; the rest is in time order."""
    spoken = {
        "A": '<w starttime="1.0" endtime="1.5">Hello</w><w starttime="1.5" endtime="1.5" punc="true">,</w>'
        '<vocalsound starttime="2" endtime="3"/><w>lost</w>',
        "B": '<w starttime="0.5" endtime="0.9">a b\'s</w><w starttime="4" endtime="5">_</w>',
    }
    with zipfile.ZipFile(tmp_path / "words.zip", "w") as archive:
        for speaker in bench.SPEAKERS:
            archive.writestr(f"words/M.{speaker}.words.xml", f"<root>{spoken.get(speaker, '')}</root>")
    assert bench.reference(tmp_path / "words.zip", "M") == _words((0.5, 0.9, "ab's", "B"), (1.0, 1.5, "hello", "A"))


def test_a_stream_is_cut_at_a_pause_and_a_long_run_at_its_longest_late_gap() -> None:
    """The pause ends a segment; the run over 10 s is cut before `e`, not at the wider gap in its first half."""
    words = _words((0, 1, "a", "A"), (0.5, 1.2, "b", "B"), (3, 4, "c", "A"), (5.4, 6, "d", "A"), (6.1, 9, "x", "B"))
    words += _words((10, 11, "e", "A"), (11.1, 12.9, "f", "A"), (12.95, 13.5, "g", "A"))
    assert _texts(bench.stream(words)) == ["a b", "c d x", "e f g"]
    assert bench.stream([]) == []
    assert _texts(bench.stream(_words((0, 20, "long", "A"), (20, 21, "b", "A")))) == ["long", "b"]


def test_turns_hold_one_speaker_each_and_are_in_time_order() -> None:
    """A second of silence of the speaker, or 30 s, ends a turn; the words of another do not."""
    words = _words((0, 1, "a", "A"), (0.5, 2, "b", "B"), (1.5, 2, "c", "A"), (3, 4, "d", "A"), (4, 33.5, "e", "A"))
    assert _texts(bench.turns(words)) == ["a c", "b", "d", "e"]


def test_segments_reach_past_their_words_and_only_those_of_a_stream_are_kept_apart() -> None:
    """The edge is 0.2 s, less at the recording's ends; between two of a stream it is in the middle of the gap."""
    segments = [_words((0.1, 1.0, "a", "A")), _words((1.2, 2.9, "b", "B"))]
    assert bench.spans(segments, 3.0, apart=False) == pytest.approx([(0.0, 1.2), (1.0, 3.0)])
    assert bench.spans(segments, 3.0, apart=True) == pytest.approx([(0.0, 1.1), (1.1, 3.0)])


def test_the_first_row_has_the_words_without_a_time_and_the_errors_of_the_others() -> None:
    """Of four words one has no time; the errors are sizes, so 0.1 s early and 0.1 s late are the same."""
    words = _words((1, 2, "a", "A"), (2, 3, "b", "A"), (3, 4, "c", "A"), (4, 5, "d", "A"))
    at = [Span(start_ns=round(a * NS), end_ns=round(b * NS), clock_id="c") for a, b in ((0.9, 2), (2.1, 3), (3.1, 4))]
    assert bench.times_row(list(zip(words, [*at, None], strict=True))) == [
        "4",
        "25.0 %",
        "0.10, 0.10 s",
        "0.00, 0.00 s",
    ]
    assert bench.times_row([(words[0], None)]) == ["1", "100.0 %", "-", "-"]


@pytest.fixture
def one_meeting(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Make the meetings one recording of 10 s with the words `a b`, `c`; its workers can import the script."""
    segments = [_words((1, 2, "a", "A"), (2, 3, "b", "B")), _words((6, 7, "c", "A"))]
    audio = Audio.from_array(numpy.zeros((1, 160_000), "float32"), 16_000.0)
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    monkeypatch.setattr(bench, "recordings", lambda files: iter([("M", "table", "turns", audio, segments)]))
    return segments


def _placed(*texts: str) -> dict[str, Any]:
    """Return `a` placed 0.5 s late, `b` with no time and `c` placed right, in the words `texts`."""

    def at(low: float, high: float) -> Span:
        return Span(start_ns=round(low * NS), end_ns=round(high * NS), clock_id="c")

    a, b, c = texts
    first = TranscriptNode(
        text="a b", span=at(1, 3), children=(TranscriptNode(text=a, span=at(1.5, 2)), TranscriptNode(text=b))
    )
    last = TranscriptNode(text="c", span=at(6, 7), children=(TranscriptNode(text=c, span=at(6, 7)),))
    found = Transcript(segments=(first, last), extent=at(0, 10), time_step_ns=1_000_000)
    return {"model": "m", "case": "M", "transcript": wire_form(found)}


@pytest.mark.usefixtures("one_meeting")
def test_the_report_masks_each_word_alone_with_the_tool() -> None:
    """Without the option only `a` is audible, by its first half second; `b` has its segment's mask, over `a` too.

    With it the masks of `a` and `b` are from the start to `c`, and that of `c` from the end of `a` to the end.
    """
    rows = [line.strip("| ").split(" | ") for line in bench.report([_placed("a", "b", "c")], {}, 0.0, 2).splitlines()]
    assert ["m", "table, turns", "3", "33.3 %", "0.25, 0.47 s", "0.00, 0.00 s"] in rows
    assert ["m", "table, turns", "no", "33.3 %", "0.0 %", "1.00 s", "0.3"] in rows
    assert ["m", "table, turns", "yes", "0.0 %", "0.0 %", "6.00 s", "1.0"] in rows


@pytest.mark.usefixtures("one_meeting")
def test_the_words_are_placed_in_the_segments_of_the_reference_and_saved_for_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`place` gives the tool the text and the time of each segment, and no word; `report` reads what it saved."""
    given = []
    asked: dict[str, Any] = {}

    def use(**settings: Any) -> contextlib.AbstractContextManager[None]:  # noqa: ANN401 - as `sl.use`
        asked.update(settings)
        return contextlib.nullcontext()

    def align(audio: Audio, found: Transcript, model: str) -> Any:  # noqa: ANN401 - a result
        given.append((model, [(s.text, s.children) for s in found.segments], found.segments[1].span))
        return SimpleNamespace(outputs={"transcript": from_wire_form(_placed("a", "b", "c")["transcript"])})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "fetch", lambda manifest, **asked: {})
    monkeypatch.setattr(bench.sl.audio, "align", align)
    monkeypatch.setattr(bench.sl, "use", use)
    bench.main(["place", "some/model@main", "--profile", str(CLUSTER_FIXTURE)])
    assert asked["execution"] == ExecutionProfile.load(CLUSTER_FIXTURE)
    assert asked["config"].licenses.accept == {"some/model"}
    [(model, segments, span)] = given
    assert (model, segments) == ("some/model@main", [("a b", ()), ("c", ())])
    assert span is not None and (span.start_ns, span.end_ns) == (5_800_000_000, 7_200_000_000)
    capsys.readouterr()
    bench.main(["report", "word_masks-some--model@main.jsonl", "--pad", "0", "--processes", "1"])
    assert "| some/model@main | table, turns | 3 | 33.3 % |" in capsys.readouterr().out


@pytest.mark.usefixtures("one_meeting")
def test_the_segments_are_saved_for_a_script_that_reads_no_senselab_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One file a case: the samples, each segment's start and end, and each word with its segment and its times."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "fetch", lambda manifest, **asked: {})
    bench.main(["segments"])
    with numpy.load("word_masks-M.npz") as saved:
        assert saved["samples"].shape == (160_000,) and saved["spans"].tolist() == [[0.8, 3.2], [5.8, 7.2]]
        assert (saved["texts"].tolist(), saved["segment"].tolist()) == (["a", "b", "c"], [0, 0, 1])
        assert saved["times"].tolist() == [[1.0, 2.0], [2.0, 3.0], [6.0, 7.0]]


@pytest.mark.usefixtures("one_meeting")
def test_a_transcript_with_other_words_is_refused() -> None:
    """The words are compared one by one, so a transcript with another is no answer; a lost hyphen is no other word."""
    assert "| m | table, turns | 3 |" in bench.report([_placed("a-", "b", "c")], {}, 0.3, 1)
    with pytest.raises(SystemExit, match="m gave other words than the reference in M"):
        bench.report([_placed("a", "x", "c")], {}, 0.3, 1)
