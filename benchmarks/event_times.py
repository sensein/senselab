"""Compare tools that say when events happen, on 70 public videos with 198 annotated events (`event_times.yaml`).

1. Download the videos, about 1.1 GB, to the data cache: `python benchmarks/event_times.py fetch`
2. Write a file for each tool with a function `find(video, label)`. `video` is a path; `label` says what to look for,
   such as "a person opens something". Return `Events`, or `Intervals` of which the starts count, in nanoseconds from
   the video's start; empty when nothing is found. The answers are scored as given, without joining any.
3. Compare them: `python benchmarks/event_times.py run my_tool.py other_tool.py`

The score is the share of events whose start has an answer of its own within `TOLERANCE_S`, less the share that as many
evenly spaced answers get, so more answers alone do not raise it. Precision, the share of answers that are such a start,
is beside it. A tool without an answer for a video is refused, not scored on the rest. `--without FILE` leaves a video
out for every tool, as when it is gone from its source, and the report says so.

People may be in several of the videos; the intervals take each video as its own.
"""

import argparse
import importlib.util
import io
import statistics
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

import numpy
import yaml
from senselab.metrics.tasks.event_detection import matched_pairs
from senselab_core.kernel.results import Events, Intervals, Metric
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.fetch import DataManifest, _https_opener, default_cache_root, fetch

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
Tool = Callable[..., Events | Intervals]


def videos(without: Collection[str] = ()) -> dict[str, Video]:
    """Return the table's videos by file, but those `without`, each with its `definition`.

    Raises:
        SystemExit: `without` names a file that is not in the table.
    """
    table = yaml.safe_load((HERE / "event_times.yaml").read_text(encoding="utf-8"))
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


def compare(tools: Mapping[str, Tool], held: Mapping[str, Video], files: Mapping[str, Path]) -> str:
    """Return the report on `tools`, by name, over the videos `held`, whose paths are `files`.

    Raises:
        SystemExit: a tool has no answer, or none that can be scored, for a video.
    """
    recordings = from_mapping({n: {"video": files[n], "label": v["definition"]} for n, v in held.items()})

    def score(given: Mapping[str, Any], metric: Callable[..., Metric]) -> sl.evaluation.Comparison:
        return sl.evaluation.compare(given, recordings, metric, references=held, group=sl.evaluation.ONE_RECORDING_EACH)

    main = score(tools, starts_less_chance)
    if lacking := [f"{r.tool} on {r.item}: {r.outcome} {r.message}" for r in main.items if r.outcome != "scored"]:
        raise SystemExit("\n".join(["Not scored, as a tool has no answer for a video:", *lacking]))
    rows = {m: score(main.outputs, m).items for m in (starts_found, precision)} | {starts_less_chance: main.items}
    kinds = {
        f"{v[key]}": {n for n in held if held[n].get(key) == v[key]}
        for key in ("shape", "split")
        for v in held.values()
        if key in v
    }

    def share(metric: Callable[..., Metric], tool: str, names: Collection[str]) -> str:
        some = [r for r in rows[metric] if r.tool == tool and r.item in names]
        under = sum(r.denominator or 0 for r in some)
        return f"{100 * sum(r.numerator or 0 for r in some) / under:.0f} %" if under else "-"

    lines = ["| tool | videos | events | starts found | less chance | precision |", "|---|---|---|---|---|---|"]
    for tool in tools:
        for kind, names in {"all": held.keys(), **kinds}.items():
            shares = [share(m, tool, names) for m in (starts_found, starts_less_chance, precision)]
            events = sum(len(held[n]["events"]) for n in names)
            lines.append(f"| {tool} | {kind}, {len(names)} | {events} | {' | '.join(shares)} |")
    return "\n".join([*lines, "", str(main)])


def _tool(path: Path) -> Tool:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} is no Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(Tool, module.find)


def main(given: Sequence[str] | None = None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("step", choices=("fetch", "run"))
    parser.add_argument("tools", nargs="*", type=Path, help="files with a function `find(video, label)`")
    parser.add_argument(
        "--without", action="append", default=[], metavar="FILE", help="a video of the table to leave out"
    )
    args = parser.parse_args(given)
    held, all_ = videos(args.without), videos()
    if args.step == "fetch":
        print(f"{len(paths(held, 'online'))} of {len(all_)} videos are in the data cache")
        return
    tools = {path.stem: _tool(path) for path in args.tools}
    if len(tools) < max(len(args.tools), 1):
        parser.error("give one file or more, each with a name of its own")
    report = compare(tools, held, paths(held, "offline"))
    print(f"{len(held)} of {len(all_)} videos.{f' Left out: {chr(44).join(args.without)}.' if args.without else ''}\n")
    print(report)


if __name__ == "__main__":
    main()
