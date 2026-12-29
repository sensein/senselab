"""Compare tools that say when events happen, on 70 public videos with 198 annotated events (`event_times.yaml`).

1. Download the videos, about 1.1 GB, to the data cache:

    python benchmarks/event_times.py fetch

2. Write a file for each tool, such as my_tool.py, with a function `find`:

    def find(video, label):
        return [3.2, 14.0]

   `video` is a path; `label` says what to look for, such as "a person opens something". Return the seconds from the
   video's start at which events start, and an empty list when nothing is found. `Events` and `Intervals` of
   `senselab_core.kernel.results` will do too; the starts of intervals count, and times are in nanoseconds:

    Events(time_ns=numpy.array([3_200_000_000]), label=numpy.array(["opens"]), value=None, clock_id="video",
           time_step_ns=1)

3. Compare them:

    python benchmarks/event_times.py run my_tool.py other_tool.py

The answers are scored as given, without joining any. They are saved as they come, in a file of the current folder
that `run` takes in place of the tools.

The score, "less chance", is the share of events whose start has an answer of its own within a second (`TOLERANCE_S`),
paired closest first, less the share that as many evenly spaced answers get. Precision, the share of answers that are
such a start, is beside it.
Events come early in these videos and seldom at the end, so answers placed there without looking score above 0. Two
such blind tools are in every report, and "over blind" is a tool's score less that of the better one, with an
interval when the package gives one: a tool has to be clearly above 0 there.

A tool without an answer for a video is not scored on the rest; the report lists its videos and the reasons.
`--without FILE` leaves a video out for every tool, as when it is gone from its source, and the report says so.

People may be in several of the videos; the intervals take each video as its own.
"""

import argparse
import importlib.util
import io
import json
import statistics
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

import numpy
from senselab.metrics.tasks.event_detection import matched_pairs
from senselab_core.kernel.results import Events, Intervals, Metric
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.fetch import DataManifest, _https_opener, default_cache_root, fetch
from senselab_core.runtime.network import Offline

import senselab as sl

HERE = Path(__file__).resolve().parent
NS = 1_000_000_000
TOLERANCE_S = 1.0
PLACINGS = 60
"""The evenly spaced placings that a chance is the mean of."""
TIMEOUT_S = 60
"""How long a request may wait for bytes."""
READ_AHEAD = 1 << 22
"""The bytes that one request into an archive asks for."""
PARTIAL_CONTENT = 206

Video = Mapping[str, Any]
Tool = Callable[[Path, str], object]
Saved = Mapping[str, Mapping[str, Any]]
"""A tool's saved answers by video: the `seconds`, or the `error` it had."""

BLIND: Mapping[str, Callable[[float], Sequence[float]]] = {
    "one at 1.5 s, blind": lambda seconds: [1.5],
    "every 4 s, blind": lambda seconds: numpy.arange(1.0, max(seconds - 3, 1) + 1e-9, 4.0).tolist(),
}
"""Tools that know only a video's length."""


def videos(without: Collection[str] = ()) -> dict[str, Video]:
    """Return the table's videos by file, but those `without`, each with its `definition`.

    Raises:
        SystemExit: `without` names a file that is not in the table.
    """
    table = load_yaml(HERE / "event_times.yaml", "table of events")
    held = {v["file"]: {**v, "definition": table["definitions"][v["label"]]} for v in table["videos"]}
    if unknown := sorted(set(without) - held.keys()):
        raise SystemExit(f"not in the table: {', '.join(unknown)}")
    return {name: video for name, video in held.items() if name not in without}


class Ranged(io.RawIOBase):
    """The file at a URL, read by byte ranges, so one member of a large archive can be had alone."""

    def __init__(self, url: str) -> None:
        """Ask for the file's size."""
        self.url, self.at = url, 0
        with _https_opener().open(urllib.request.Request(url, method="HEAD"), timeout=TIMEOUT_S) as given:  # noqa: S310
            self.size = int(given.headers["Content-Length"])

    def readable(self) -> bool:
        """Return True."""
        return True

    def seekable(self) -> bool:
        """Return True."""
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to `offset` from the start, the place or the end, and return the place."""
        self.at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.size}[whence]
        return self.at

    def tell(self) -> int:
        """Return the place."""
        return self.at

    def readinto(self, buffer: Any) -> int:  # noqa: ANN401 - a writable buffer
        """Fill `buffer` from the place, and return how many bytes there were."""
        last = min(self.at + len(buffer), self.size) - 1
        if last < self.at:
            return 0
        asked = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{last}"})  # noqa: S310
        with _https_opener().open(asked, timeout=TIMEOUT_S) as given:
            if given.status != PARTIAL_CONTENT:
                raise OSError(f"{self.url} does not serve byte ranges")
            data = given.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


@cache
def _archive(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Ranged(url), READ_AHEAD))


def open_url(url: str) -> BinaryIO:
    """Open an https `url`; with a fragment, that member of the ZIP archive it names."""
    archive, member = urllib.parse.urldefrag(url)
    found = _archive(archive).open(member) if member else _https_opener().open(archive, timeout=TIMEOUT_S)
    return cast(BinaryIO, found)


def paths(asked: Collection[str], network: Literal["online", "offline"]) -> dict[str, Path]:
    """Return where each of the files `asked` is in the data cache, downloading what is missing when `online`."""
    found: dict[str, Path] = {}
    for name in sorted({file.split("/", 1)[0] for file in asked}):
        whole = DataManifest.load(HERE / "manifests" / f"{name}.yaml")
        some = whole.model_copy(update={"files": tuple(f for f in whole.files if f"{name}/{f.path}" in asked)})
        some = some.model_copy(update={"version": f"{whole.version}-{some.digest()[:12]}"})
        held = fetch(some, cache_root=default_cache_root(), opener=open_url, verify="full", network=network)
        found |= {f"{name}/{path}": place for path, place in held.items()}
    return found


def answered(given: object) -> Events | Intervals:
    """Return a tool's answer as `Events`, or as it is when it is that or `Intervals`.

    Raises:
        TypeError: it is neither those nor seconds.
    """
    if isinstance(given, Events | Intervals):
        return given
    try:
        seconds = numpy.asarray(given, dtype=float)
    except (TypeError, ValueError):
        seconds = numpy.asarray(numpy.nan)
    if seconds.ndim != 1 or not numpy.isfinite(seconds).all():
        raise TypeError(
            f"`find` returned {given!r:.80}, not `Events`, `Intervals` or "
            "a list of seconds, empty when nothing is found"
        )
    label = numpy.array(["event"] * len(seconds), dtype=str)
    times = numpy.rint(seconds * NS).astype(numpy.int64)
    return Events(time_ns=times, label=label, value=None, clock_id="video", time_step_ns=1)


def _times(found: Events | Intervals) -> numpy.ndarray:
    return found.start_ns if isinstance(found, Intervals) else found.time_ns


def _found(reference: Video, times: numpy.ndarray) -> int:
    """Return how many events have one of `times` of their own near their start."""
    starts = numpy.array([round(start * NS) for start, _ in reference["events"]])
    return matched_pairs(starts, times, round(TOLERANCE_S * NS))


def _ratio(name: str, over: float, under: int) -> Metric:
    return Metric(name=name, value=over / under if under else 0.0, unit="1", items=1, numerator=over, denominator=under)


def starts_found(reference: Video, output: Events | Intervals) -> Metric:
    """Return the share of the events whose start was found."""
    return _ratio("starts found", _found(reference, _times(output)), len(reference["events"]))


def starts_less_chance(reference: Video, output: Events | Intervals) -> Metric:
    """Return that share less the one of as many evenly spaced answers, the mean over where the first one is."""
    times = _times(output)
    step = reference["seconds"] * NS / max(len(times), 1)
    even = (((numpy.arange(len(times)) + i / PLACINGS) * step).astype(numpy.int64) for i in range(PLACINGS))
    less = _found(reference, times) - statistics.fmean(_found(reference, placed) for placed in even)
    return _ratio("starts found, less chance", less, len(reference["events"]))


def precision(reference: Video, output: Events | Intervals) -> Metric:
    """Return the share of the answers that are a found start."""
    return _ratio("precision", _found(reference, _times(output)), len(_times(output)))


def _asking(tool: str, find: Tool | Saved, save: Callable[[Mapping[str, object]], object]) -> Callable[..., object]:
    """Return a function of a recording that gives the answer of `find`, and passes what a tool said to `save`."""

    def ask(video: Path, label: str, name: str) -> Events | Intervals:
        if isinstance(find, Mapping):
            row = find.get(name, {"error": "no answer saved"})
            if "error" in row:
                raise RuntimeError(row["error"])
            return answered(row["seconds"])
        try:
            given = answered(find(Path(video), label))
        except Exception as error:
            save({"tool": tool, "video": name, "error": f"{type(error).__name__}: {error}"})
            raise
        save({"tool": tool, "video": name, "seconds": (_times(given) / NS).tolist()})
        return given

    return ask


def _table(
    result: sl.evaluation.Comparison,
    found: sl.evaluation.Comparison,
    right: sl.evaluation.Comparison,
    held: Mapping[str, Video],
) -> str:
    """Return the scores of `result`, of `starts_less_chance`, with those `found` and `right`, by kind of video."""
    kinds = {"all": set(held)}
    for key in ("shape", "split"):
        for name, video in held.items():
            if key in video:
                kinds.setdefault(video[key], set()).add(name)

    def share(of: sl.evaluation.Comparison, tool: str, names: Collection[str]) -> float | None:
        some = [r for r in of.items if r.tool == tool and r.item in names]
        under = sum(r.denominator or 0 for r in some)
        return 100 * sum(r.numerator or 0 for r in some) / under if under else None

    def over_blind(tool: str, names: Collection[str]) -> str:
        scores = {t: share(result, t, names) or 0.0 for t in (tool, *BLIND)}
        best = max(BLIND, key=scores.__getitem__)
        ends = [(p.low, p.high) for p in result.differences if (p.first, p.second) == (tool, best)]
        low, high = ends[0] if ends and len(names) == len(held) else (None, None)
        interval = "" if low is None or high is None else f" ({100 * low:.0f} to {100 * high:.0f})"
        return f"{round(scores[tool] - scores[best]):+d}{interval}"

    lines = ["| tool | videos | events | starts found | less chance | precision | over blind |", f"|{'---|' * 7}"]
    for tool in result.outputs:
        for kind, names in kinds.items():
            shares = [share(of, tool, names) for of in (found, result, right)]
            cells = ["-" if s is None else f"{s:.0f} %" for s in shares] + [over_blind(tool, names)]
            events = sum(len(held[n]["events"]) for n in names)
            lines.append(f"| {tool} | {kind}, {len(names)} | {events} | {' | '.join(cells)} |")
    return "\n".join(lines)


def compare(
    tools: Mapping[str, Tool | Saved],
    held: Mapping[str, Video],
    files: Mapping[str, Path],
    save: Callable[[Mapping[str, object]], object] = lambda row: None,
) -> str:
    """Return the report on `tools`, by name, over the videos `held`, whose paths are `files`.

    `save` gets each answer as it comes. A tool that has no answer for a video is listed with the reason, not scored.
    """
    recordings = from_mapping({n: {"video": files[n], "label": v["definition"], "name": n} for n, v in held.items()})

    def score(given: Mapping[str, Any], metric: Callable[..., Metric]) -> sl.evaluation.Comparison:
        return sl.evaluation.compare(given, recordings, metric, references=held, group=sl.evaluation.ONE_RECORDING_EACH)

    blind = {tool: {n: answered(times(v["seconds"])) for n, v in held.items()} for tool, times in BLIND.items()}
    main = score({tool: _asking(tool, find, save) for tool, find in tools.items()} | blind, starts_less_chance)
    refused: dict[tuple[str, str], list[str]] = {}
    for item in main.items:
        if item.outcome != "scored":
            refused.setdefault((item.tool, " ".join(item.message.split())), []).append(item.item)
    parts = [f"- {tool} on {len(n)} of {len(held)} videos: {why}: {', '.join(n)}" for (tool, why), n in refused.items()]
    if refused:
        parts = ["\n".join(["Not scored, as a tool has no answer for a video:", *parts])]
        out = {tool for tool, _ in refused}
        main = score({tool: given for tool, given in main.outputs.items() if tool not in out}, starts_less_chance)
    table = _table(main, score(main.outputs, starts_found), score(main.outputs, precision), held)
    return "\n\n".join([*parts, table, str(main)])


def _tool(path: Path) -> Tool:
    """Return the function `find` of the file at `path`, which may import the files beside it."""
    spec = importlib.util.spec_from_file_location(f"event_times_tool_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} is no Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    if (folder := str(path.resolve().parent)) not in sys.path:
        sys.path.insert(0, folder)
    spec.loader.exec_module(module)
    if not callable(find := getattr(module, "find", None)):
        raise SystemExit(f"{path} has no function `find(video, label)`")
    return cast(Tool, find)


def _saved(path: Path) -> dict[str, Saved]:
    """Return the answers in a file that a run saved, by tool."""
    found: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        found.setdefault(row["tool"], {})[row["video"]] = row
    return dict(found)


def main(given: Sequence[str] | None = None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "run"))
    parser.add_argument("tools", nargs="*", type=Path, help="the files of the tools, or of saved answers (.jsonl)")
    parser.add_argument(
        "--without", action="append", default=[], metavar="FILE", help="a video of the table to leave out"
    )
    args = parser.parse_intermixed_args(given)
    held, all_ = videos(args.without), videos()
    if args.step == "fetch":
        print(f"{len(paths(held, 'online'))} of {len(all_)} videos are in the data cache")
        return
    for path in args.tools:
        if not path.is_file():
            parser.error(f"{path}: no such file")
    scripts = [path for path in args.tools if path.suffix != ".jsonl"]
    if len({path.resolve().parent for path in scripts}) > 1:
        parser.error("tools in two folders: run each folder apart, then the files of saved answers together")
    old = [(tool, rows) for path in args.tools if path.suffix == ".jsonl" for tool, rows in _saved(path).items()]
    names = [*(path.stem for path in scripts), *(tool for tool, _ in old)]
    if not names:
        parser.error("give the file of a tool, or more")
    if twice := sorted({name for name in names if names.count(name) > 1}):
        parser.error(f"{', '.join(twice)}: two tools of this name")
    try:
        files = paths(held, "offline")
    except Offline as error:
        fetch_it = " ".join(["python benchmarks/event_times.py fetch", *(f"--without {n}" for n in args.without)])
        raise SystemExit(f"The videos are not in the data cache. Download them first: {fetch_it}") from error
    tools = {path.stem: _tool(path) for path in scripts} | dict(old)
    if scripts:
        start = f"event_times-{time.strftime('%Y%m%d-%H%M%S')}-"
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", prefix=start, suffix=".jsonl", dir=Path.cwd(), delete=False
        ) as out:
            print(f"The answers are saved in {Path(out.name).name}.", flush=True)
            report = compare(tools, held, files, lambda row: print(json.dumps(row), file=out, flush=True))
    else:
        report = compare(tools, held, files)
    print(f"{len(held)} of {len(all_)} videos.{f' Left out: {chr(44).join(args.without)}.' if args.without else ''}\n")
    print(report)


if __name__ == "__main__":
    main()
