"""Compare the models of `audio.align` on three public meetings: the times of words, and what a mask leaves audible.

1. Download the meetings and the times of their words, 566 MB, to the data cache:

    python benchmarks/word_masks.py fetch

   The server refuses some requests; run the step again, and it goes on with the files that are missing.

2. Place the words with each model, on a GPU if there is one, and save the transcripts in a file of the current folder:

    python benchmarks/word_masks.py place Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7

   `--profile FILE` is an execution profile, which says where the tools' environments are built.

3. Report on the saved files:

    python benchmarks/word_masks.py report word_masks-*.jsonl

The meetings are of the AMI corpus, four people each, heard by a microphone on the table (`table`) and by the mean of
the four headsets (`headsets`). The text is the reference's, so only the times are compared. It is given in two ways:
`stream`, the words of all speakers in the order they start, cut at pauses to segments of about 10 s, as a recognizer
gives them; and `turns`, a segment for each run of words of one speaker.

The first table has the share of the words without a time and the error of the start and of the end of the others, the
median and the 95th percentile. The second masks each word alone with `audio.redact`, its `pad_s` from `--pad`, with
and without `expand_to_neighbors`. A word is audible when more than 5 ms (`HEARD_S`) of its reference is outside its
mask, and missed when all of it is. The other words silenced are those at least half in the mask.

The reference lets a word last through a short pause, so the errors of the ends are too high by an unknown part.
"""

import argparse
import itertools
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import numpy
import soundfile
from senselab.audio.tasks.redact import mask
from senselab.signal.tasks import series
from senselab_core.kernel.results import Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

HERE = Path(__file__).resolve().parent
NS = 1_000_000_000
MEETINGS = ("ES2004a", "IS1009a", "TS3003a")
SPEAKERS = "ABCD"
"""The speakers of a meeting, in the order of their headsets."""
SOUNDS = ("table", "headsets")
LONGEST_S = {"stream": 10.0, "turns": 30.0}
"""How long a segment may get, by the way the words are given."""
PAUSE_S = {"stream": 1.5, "turns": 1.0}
"""The silence that ends a segment."""
EDGE_S = 0.2
"""How far a segment reaches beyond its first and last word."""
LEAST_S = 0.05
"""How much of its last word a segment holds at least when the next segment starts before that word ends."""
STEP_NS = NS // 100
"""The step of the times in the reference."""
HEARD_S = 0.005
NETWORK: Mapping[str, Literal["online", "offline"]] = {
    "fetch": "online",
    "place": "offline",
    "report": "offline",
    "segments": "offline",
}
MASK_RATE = 1000.0
"""The sampling rate of the silence the masks are placed in; `audio.redact` places them alike at any rate."""


@dataclass(frozen=True)
class Heard:
    """A word of the reference: its times in seconds, its text and who says it."""

    start: float
    end: float
    text: str
    speaker: str


Segments = list[list[Heard]]


def reference(annotations: Path, meeting: str) -> list[Heard]:
    """Return the words of `meeting` that hold a letter or digit and have times, in the order they start."""
    found = []
    with zipfile.ZipFile(annotations) as archive:
        for speaker in SPEAKERS:
            for word in ET.fromstring(archive.read(f"words/{meeting}.{speaker}.words.xml")):  # noqa: S314 - pinned
                start, end, text = word.get("starttime"), word.get("endtime"), (word.text or "").lower()
                if word.tag == "w" and word.get("punc") != "true" and start and end and re.search(r"[^\W_]", text):
                    found.append(Heard(float(start), float(end), "".join(text.split()), speaker))
    return sorted(found, key=lambda w: (w.start, w.end, w.text, w.speaker))


def _pause(words: Sequence[Heard], at: int) -> float:
    """Return the silence before the word `at`."""
    return words[at].start - max(w.end for w in words[:at])


def stream(words: Sequence[Heard]) -> Segments:
    """Return `words` cut at each pause, and a longer run at the longest gap in its second half."""
    found: Segments = []
    now: list[Heard] = []
    for word in words:
        if now and _pause([*now, word], len(now)) >= PAUSE_S["stream"]:
            found, now = [*found, now], []
        now.append(word)
        if len(now) > 1 and max(w.end for w in now) - now[0].start > LONGEST_S["stream"]:
            cut = max(range(len(now) // 2, len(now)), key=partial(_pause, now))
            found, now = [*found, now[:cut]], now[cut:]
    return [*found, now] if now else found


def turns(words: Sequence[Heard]) -> Segments:
    """Return a segment for each run of words of one speaker, in the order they start; those of two may overlap."""
    found: Segments = []
    for speaker in SPEAKERS:
        now: list[Heard] = []
        for word in (w for w in words if w.speaker == speaker):
            if now and (word.start - now[-1].end >= PAUSE_S["turns"] or word.end - now[0].start > LONGEST_S["turns"]):
                found, now = [*found, now], []
            now.append(word)
        found += [now] if now else []
    return sorted(found, key=lambda s: s[0].start)


GIVEN = {"stream": stream, "turns": turns}


def spans(segments: Segments, seconds: float, *, apart: bool) -> list[tuple[float, float]]:
    """Return the start and end of each segment, within a recording of `seconds`; with `apart` none overlap."""
    ends = [max(w.end for w in s) for s in segments]
    found = []
    for i, words in enumerate(segments):
        first, last = words[0].start, words[-1].start
        low, high = max(0.0, first - EDGE_S), min(seconds, ends[i] + EDGE_S)
        if apart and i:
            low = max(low, min((ends[i - 1] + first) / 2, first))
        if apart and i + 1 < len(segments):
            high = min(high, max((ends[i] + segments[i + 1][0].start) / 2, last + LEAST_S))
        found.append((low, high))
    return found


def _span(low: float, high: float, clock_id: str) -> Span:
    return Span(start_ns=round(low * NS), end_ns=round(high * NS), clock_id=clock_id)


def transcript(segments: Segments, audio: Audio, *, apart: bool) -> Transcript:
    """Return the text of `segments` with the time of each segment and of no word."""
    clock, seconds = audio.anchor.clock_id, audio.frames / audio.sampling_rate
    placed = zip(segments, spans(segments, seconds, apart=apart), strict=True)
    nodes = tuple(TranscriptNode(text=" ".join(w.text for w in s), span=_span(*at, clock)) for s, at in placed)
    return Transcript(segments=nodes, extent=_span(0, seconds, clock), time_step_ns=STEP_NS, language="en")


def recordings(files: Mapping[str, Path]) -> Iterator[tuple[str, str, str, Audio, Segments]]:
    """Return the name of each case, its sound, the way its words are given, its audio and its segments."""
    for meeting in MEETINGS:
        words = reference(files["ami_public_manual_1.6.2.zip"], meeting)
        for sound in SOUNDS:
            names = ["Array1-01"] if sound == "table" else [f"Headset-{i}" for i in range(len(SPEAKERS))]
            heard = [soundfile.read(files[f"{meeting}.{name}.wav"], dtype="float32") for name in names]
            frames = min(len(x) for x, _ in heard)
            rate = float(heard[0][1])
            audio = Audio.from_array(numpy.mean([x[:frames] for x, _ in heard], axis=0, dtype="float32")[None], rate)
            within = [w for w in words if w.end <= frames / rate]
            for given, cut in GIVEN.items():
                yield f"{meeting}, {sound}, {given}", sound, given, audio, cut(within)


@dataclass(frozen=True)
class Masked:
    """What the mask of one word does: seconds left audible, all of it or not, its length and the other words in it."""

    audible_s: float
    missed: bool
    mask_s: float
    others: int


def _mask_words(
    found: Transcript, words: Sequence[Heard], seconds: float, params: Mapping[str, Any], some: Sequence[int]
) -> list[Masked]:
    """Return what `audio.redact` with `params` does for each of the words `some`, masked alone."""
    text = found.content
    ends = list(itertools.accumulate((len(w.text) + 1 for w in words)))
    clock = found.extent.clock_id if found.extent else ""
    silence = numpy.zeros((1, int(seconds * MASK_RATE)), "float32")
    audio = Audio.from_array(silence, MASK_RATE)
    audio = audio.model_copy(update={"anchor": audio.anchor.model_copy(update={"clock_id": clock})})
    start, end = (numpy.array([getattr(w, side) for w in words]) for side in ("start", "end"))
    masked = []
    for i in some:
        touched = TextSpans.over(
            PlainText(content=text),
            start=numpy.array([ends[i] - 1 - len(words[i].text)]),
            end=numpy.array([ends[i] - 1]),
            label=numpy.array(["word"]),
        )
        item = {"id": str(i), "inputs": {"audio": audio, "spans": touched, "transcript": found}}
        [result] = mask.handle(None, [item], dict(params))
        if "error" in result:
            raise result["error"]
        at = cast(Intervals, from_wire_form(result["outputs"]["masked"]))
        low, high = float(at.start_ns[0]) / NS, float(at.end_ns[0]) / NS
        inside = numpy.clip(numpy.minimum(end, high) - numpy.maximum(start, low), 0, None)
        hidden = inside >= (end - start) / 2
        masked.append(
            Masked(end[i] - start[i] - inside[i], bool(inside[i] <= 0), high - low, int(hidden.sum() - hidden[i]))
        )
    return masked


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    return "\n".join(f"| {' | '.join(row)} |" for row in (head, ["---"] * len(head), *rows))


def _both(errors: Sequence[float]) -> str:
    """Return the median and the 95th percentile of the sizes of `errors`, or a dash for none."""
    if not len(errors):
        return "-"
    middle, high = numpy.percentile(numpy.abs(errors), [50, 95])
    return f"{middle:.2f}, {high:.2f} s"


def times_row(pairs: Sequence[tuple[Heard, Span | None]]) -> list[str]:
    """Return how many words there are, the share without a time and the errors of the others."""
    timed = [(w, at) for w, at in pairs if at is not None]
    return [
        f"{len(pairs)}",
        f"{100 * (1 - len(timed) / len(pairs)):.1f} %",
        _both([at.start_ns / NS - w.start for w, at in timed]),
        _both([at.end_ns / NS - w.end for w, at in timed]),
    ]


def masks_row(masked: Sequence[Masked]) -> list[str]:
    """Return the shares of the words that are audible and missed, the length of a mask and the others it silences."""
    return [
        f"{100 * numpy.mean([m.audible_s > HEARD_S for m in masked]):.1f} %",
        f"{100 * numpy.mean([m.missed for m in masked]):.1f} %",
        f"{numpy.median([m.mask_s for m in masked]):.2f} s",
        f"{numpy.mean([m.others for m in masked]):.1f}",
    ]


def _letters(text: str) -> str:
    """Return the letters and digits of `text`, as an aligner may drop the marks between them."""
    return "".join(filter(str.isalnum, text))


def report(saved: Sequence[Mapping[str, Any]], files: Mapping[str, Path], pad_s: float, processes: int) -> str:
    """Return both tables for the `saved` transcripts, of the meetings in `files`."""
    held = {name: (sound, given, audio, cut) for name, sound, given, audio, cut in recordings(files)}
    pairs: dict[tuple[str, str, str], list[tuple[Heard, Span | None]]] = {}
    masked: dict[tuple[str, str, str], dict[bool, list[Masked]]] = {}
    with ProcessPoolExecutor(processes) as pool:
        for row in saved:
            sound, given, audio, segments = held[row["case"]]
            found = cast(Transcript, from_wire_form(row["transcript"]))
            words = [w for s in segments for w in s]
            nodes = [w for s in found.segments for w in s.children]
            if [_letters(w.text) for w in nodes] != [_letters(w.text) for w in words]:
                raise SystemExit(f"{row['model']} gave other words than the reference in {row['case']}")
            key = (row["model"], sound, given)
            pairs.setdefault(key, []).extend(zip(words, (n.span for n in nodes), strict=True))
            for expand in (False, True):
                params = {"pad_s": pad_s, "fill": "silence", "bleep_hz": None, "expand_to_neighbors": expand}
                work = partial(_mask_words, found, words, audio.frames / audio.sampling_rate, params)
                parts = pool.map(work, [range(i, len(words), processes) for i in range(processes)])
                masked.setdefault(key, {}).setdefault(expand, []).extend(m for part in parts for m in part)
    first = _table(
        ("model", "sound, segments", "words", "without a time", "error of the start", "of the end"),
        [[model, f"{sound}, {given}", *times_row(p)] for (model, sound, given), p in pairs.items()],
    )
    second = _table(
        ("model", "sound, segments", "to the neighbors", "audible", "missed", "mask", "other words silenced"),
        [
            [model, f"{sound}, {given}", "yes" if expand else "no", *masks_row(m)]
            for (model, sound, given), by in masked.items()
            for expand, m in by.items()
        ],
    )
    return f"{first}\n\nMasks of one word, `pad_s` {pad_s:g}:\n\n{second}"


def _save_segments(out: Path, audio: Audio, segments: Segments, *, apart: bool) -> None:
    """Save the mono samples, the start and end of each segment and each word with its segment, in seconds."""
    numpy.savez(
        out,
        samples=series.samples_of(audio)[0],
        spans=numpy.array(spans(segments, audio.frames / audio.sampling_rate, apart=apart)),
        segment=numpy.repeat(numpy.arange(len(segments)), [len(s) for s in segments]),
        texts=numpy.array([w.text for s in segments for w in s]),
        times=numpy.array([(w.start, w.end) for s in segments for w in s]),
    )


def main(given: Sequence[str] | None = None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("fetch", help="download the meetings")
    placing = steps.add_parser("place", help="place the words")
    placing.add_argument("model", help="org/name@revision; you accept its license by naming it")
    placing.add_argument("--profile", type=Path, help="an execution profile file; else the packaged default")
    reporting = steps.add_parser("report", help="compare the saved transcripts")
    reporting.add_argument("saved", nargs="+", type=Path)
    reporting.add_argument("--pad", type=float, default=0.3, help="the `pad_s` of the masks, in seconds")
    reporting.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    steps.add_parser("segments", help="save the sound, the segments and the words for `qwen_aligner_times.py`")
    args = parser.parse_args(given)
    manifest = DataManifest.load(HERE / "manifests" / "ami-word-times.yaml")
    files = fetch(manifest, cache_root=default_cache_root(), verify="full", network=NETWORK[args.step])
    if args.step == "place":
        out = Path(f"word_masks-{args.model.replace('/', '--')}.jsonl")
        profile = ExecutionProfile.load(args.profile) if args.profile else None
        config = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset({args.model.partition("@")[0]})))
        with out.open("w", encoding="utf-8") as lines, sl.use(execution=profile, config=config):
            for case, _, way, audio, segments in recordings(files):
                placed = sl.audio.align(audio, transcript(segments, audio, apart=way == "stream"), model=args.model)
                row = {"model": args.model, "case": case, "transcript": wire_form(placed.outputs["transcript"])}
                print(json.dumps(row), file=lines, flush=True)
                print(case, flush=True)
        print(f"The transcripts are saved in {out}.")
    elif args.step == "segments":
        for case, _, way, audio, segments in recordings(files):
            _save_segments(Path(f"word_masks-{case.replace(', ', '-')}.npz"), audio, segments, apart=way == "stream")
    elif args.step == "report":
        saved = [json.loads(line) for path in args.saved for line in path.read_text(encoding="utf-8").splitlines()]
        print(report(saved, files, args.pad, args.processes))


if __name__ == "__main__":
    main()
