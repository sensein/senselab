"""Compare the backends of `text.pii_spans`: the labeled spans each one misses and the spans it marks falsely.

1. Download the two public sets to the data cache:

    python benchmarks/name_finders.py fetch

2. On a GPU, run each finder in a process of its own. A stopped run goes on after its last saved document:

    python benchmarks/name_finders.py run gemma --out DIR --profile FILE

   The documents go to the finder `--batch` at a time, and each row's seconds are its batch's time over its size.
   For the time of a text, run a sample into a directory of its own, with an empty `SENSELAB_CACHE`, on every finder:
   `run gemma --out TIMES --documents 300`, then `report --out TIMES --documents 300`.

3. Report on the saved spans, each finder alone and each pair of finders together:

    python benchmarks/name_finders.py report --out DIR

`sample` prints labeled spans of the synthetic set, to check the labels by reading them.

The sets are `gretel`, synthetic English finance documents whose labels a named-entity library made, and `ami`,
meetings of the AMI corpus whose named entities people marked. An AMI transcript has a line for each stretch of one
speaker, in pieces of about `PIECE_WORDS` words, and comes twice: as written (`ami`) and in lower case without
punctuation (`ami-plain`). A mention of a person counts only for its words that start with a capital and are no role
(`ROLE_WORDS`); `documents` prints the mentions this rule drops or trims.

The summary gives the share of the names, and of the other labeled details, that were found, and the share of
the marked letters and digits that no label holds. Its baseline marks each capitalized word and each number.

A labeled span is missed when the marks, of any category, leave one of its letters or digits uncovered. A mark is
false when it touches no labeled span. A document that failed has no marks. Intervals resample documents of `gretel`
and meetings of `ami`. The numbers are those of `senselab.evaluation.compare`.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
import statistics
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab.evaluation import compare
from senselab.text.tasks.pii_spans.clairic import FLASH_MODEL_ID, MODEL_ID, REVIEWED_COMMITS
from senselab_core.kernel.results import Metric
from senselab_core.kernel.signals import PlainText
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

HERE = Path(__file__).resolve().parent
TEXT_FAULTS = ("content", "resource")
"""The classes of a fault of one text: what the backend says of it, or the memory or time it needed."""
BATCH = 100
"""Documents a call holds: a stopped run asks at most this many again."""
BASELINE = "baseline: capitals and digits"
_BASELINE_MARK = re.compile(r"\b(?:[A-Z][\w']*|\w*\d\w*)")
FINDERS: dict[str, str | None] = {
    "gemma": None,
    "clairic": f"{MODEL_ID}@{min(REVIEWED_COMMITS[MODEL_ID])}",
    "clairic-flash": f"{FLASH_MODEL_ID}@{min(REVIEWED_COMMITS[FLASH_MODEL_ID])}",
}
"""The model of each finder; None is the task's default."""
GRETEL_DOCUMENTS = 500
AMI_MEETINGS, AMI_LEAST_NAMES = 30, 300
"""The meetings taken, by the digest of their ids; all of them if these hold fewer person mentions."""
PIECE_WORDS, PAUSE_S = 300, 0.5
GRETEL_CATEGORIES = {
    "PERSON": ("name", "first_name", "last_name"),
    "LOCATION": ("street_address", "local_latlng", "coordinate"),
    "DATE_TIME": ("date", "date_of_birth", "date_time", "time"),
    "CONTACT": ("email", "phone_number", "ipv4", "ipv6", "url"),
    "ORGANIZATION": ("company",),
}
"""Every other label of the set is an `ID`."""
AMI_TYPES = {
    **dict.fromkeys(("ne_111", "ne_1111", "ne_1112", "ne_1113", "ne_1114", "ne_112", "ne_113"), "PERSON"),
    "ne_13": "LOCATION",
    "ne_14": "ORGANIZATION",
    "ne_22": "DATE_TIME",
}
ROLE_WORDS = frozenset(
    "project manager user interface designer industrial marketing expert specialist coach coaches experimenter "
    "director boss researcher engineer executive mister missus mr mrs ms dr uid id ui pm me the our "
    "market design designers experts exper supervisor leader developer graphical interf technical product "
    "program ma secretary admin administrator professor assistant research programme manag pms uri interaction "
    "mom moms".split()
)
_NITE = "{http://nite.sourceforge.net/}"

Label = tuple[int, int, str]
Lines = list[list[tuple[str, bool]]]


@dataclass(frozen=True)
class Document:
    """One text with its labeled spans; documents of one `unit` are resampled together."""

    set: str
    id: str
    unit: str
    text: str
    labels: list[Label]


def name_words(tokens: Sequence[str]) -> tuple[int, int] | None:
    """Return the first and one past the last of `tokens` that names a person; None when the mention is a role."""
    named = [i for i, t in enumerate(tokens) if t[:1].isupper() and re.sub(r"[^a-z]", "", t.lower()) not in ROLE_WORDS]
    return (named[0], named[-1] + 1) if named else None


def render(lines: Lines, *, plain: bool) -> tuple[str, dict[tuple[int, int], tuple[int, int]]]:
    """Return the text of `lines` of `(word, is_punctuation)`, and the place of each word by its line and position."""
    text, places = "", {}
    for n, line in enumerate(lines):
        text += "\n" if text else ""
        for k, (word, punctuation) in enumerate(line):
            shown = word if not plain else "" if punctuation else re.sub(r"[^\w' ]", "", word.lower())
            if not shown:
                continue
            text += " " if not punctuation and text and not text.endswith("\n") else ""
            places[n, k] = (len(text), len(text) + len(shown))
            text += shown
    return text, places


def counts(text: str, labels: Sequence[Label], marks: Sequence[Label]) -> tuple[list[tuple[str, bool]], list[str]]:
    """Return, for one text, the category and missed flag of each label, and the category of each false mark."""
    covered = {i for start, end, _ in marks for i in range(start, end)}
    missed = [(c, any(text[i].isalnum() and i not in covered for i in range(s, e))) for s, e, c in labels]
    false = [c for start, end, c in marks if not any(start < e and s < end for s, e, _ in labels)]
    return missed, false


def saved_rows(path: Path) -> list[dict[str, Any]]:
    """Return the whole lines of `path`, and drop from the file a line that a stopped run left unfinished."""
    if not path.exists():
        return []
    whole = path.read_text(encoding="utf-8")
    kept = whole[: whole.rfind("\n") + 1]
    if kept != whole:
        path.write_text(kept, encoding="utf-8")
    return [json.loads(line) for line in kept.splitlines()]


def _by_digest(ids: Sequence[str]) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())


def _files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in ("gretel-synthetic-pii", "ami-name-labels"):
        manifest = DataManifest.load(HERE / "manifests" / f"{name}.yaml")
        found |= fetch(manifest, cache_root=default_cache_root(), verify="full", network="online")
    return found


def gretel(parquet: Path) -> list[Document]:
    """Return the English documents taken from the synthetic set."""
    import pyarrow.parquet  # noqa: PLC0415 - only this set needs it

    table = pyarrow.parquet.read_table(parquet, columns=["index", "language", "generated_text", "pii_spans"])
    rows = {str(r["index"]): r for r in table.to_pylist() if r["language"] == "English"}
    category = {label: c for c, labels in GRETEL_CATEGORIES.items() for label in labels}
    found = []
    for uid in _by_digest(list(rows))[:GRETEL_DOCUMENTS]:
        text, raw = rows[uid]["generated_text"], rows[uid]["pii_spans"]
        spans = [json.loads(s) if isinstance(s, str) else s for s in json.loads(raw)]
        labels = [
            (s["start"], s["end"], category.get(s["label"], "ID"))
            for s in spans
            if 0 <= s["start"] < s["end"] <= len(text)
        ]
        found.append(Document("gretel", uid, uid, text, labels))
    return found


@dataclass(frozen=True)
class _Word:
    id: str
    text: str
    punctuation: bool
    start: float


def _speakers(archive: zipfile.ZipFile, meeting: str) -> dict[str, list[list[_Word]]]:
    """Return the words of each speaker of `meeting`, cut where the speaker pauses."""
    found = {}
    for name in sorted(archive.namelist()):
        if not (name.startswith(f"words/{meeting}.") and name.endswith(".words.xml")):
            continue
        turns: list[list[_Word]] = []
        start, end = 0.0, -PAUSE_S
        for node in ET.fromstring(archive.read(name)):  # noqa: S314 - pinned
            if node.tag != "w" or not (node.text or "").strip():
                continue
            start = float(node.get("starttime") or start)
            if start - end >= PAUSE_S or not turns:
                turns.append([])
            text = node.text.strip().replace("_", "")
            turns[-1].append(_Word(node.get(f"{_NITE}id", ""), text, node.get("punc") == "true", start))
            end = float(node.get("endtime") or start)
        found[name.split("/")[1].removesuffix(".words.xml")] = turns
    return found


def _mentions(archive: zipfile.ZipFile, meeting: str) -> list[tuple[str, str, str, str]]:
    """Return the words file, the first and last word id, and the category of each labeled mention of `meeting`."""
    found = []
    for name in sorted(archive.namelist()):
        if not (name.startswith(f"namedEntities/{meeting}.") and name.endswith(".xml")):
            continue
        for entity in ET.fromstring(archive.read(name)):  # noqa: S314 - pinned
            kind = [re.findall(r"id\(([^)]+)\)", n.get("href", "")) for n in entity.findall(f"{_NITE}pointer")]
            for child in entity.findall(f"{_NITE}child"):
                file, _, ids = child.get("href", "").partition("#")
                ends = re.findall(r"id\(([^)]+)\)", ids)
                if kind and kind[0] and ends and kind[0][0] in AMI_TYPES:
                    speaker = file.removesuffix(".words.xml")
                    found.append((speaker, ends[0], ends[-1], AMI_TYPES[kind[0][0]]))
    return found


def meeting_lines(archive: zipfile.ZipFile, meeting: str, dropped: Counter[str]) -> tuple[Lines, list[Any]]:
    """Return the lines of `meeting` and its mentions as `(line, first, last, category)`; count in `dropped`."""
    speakers = _speakers(archive, meeting)
    order = sorted(((turn[0].start, s, turn) for s, turns in speakers.items() for turn in turns), key=lambda t: t[:2])
    at = {(s, w.id): (n, k) for n, (_, s, turn) in enumerate(order) for k, w in enumerate(turn)}
    lines = [[(w.text, w.punctuation) for w in turn] for _, _, turn in order]
    mentions = []
    for speaker, first, last, category in _mentions(archive, meeting):
        if (speaker, first) not in at or (speaker, last) not in at:
            continue
        (line, a), (end_line, b) = at[speaker, first], at[speaker, last]
        b = b if end_line == line else len(lines[line]) - 1
        if category == "PERSON":
            tokens = [w for w, _ in lines[line][a : b + 1]]
            keep = name_words(tokens)
            if keep != (0, len(tokens)):
                dropped[f"{' '.join(tokens)} -> {' '.join(tokens[slice(*keep)]) if keep else '(none)'}"] += 1
            if keep is None:
                continue
            a, b = a + keep[0], a + keep[1] - 1
        mentions.append((line, a, b, category))
    return lines, mentions


def _pieces(lines: Lines) -> list[range]:
    """Return runs of whole lines of about `PIECE_WORDS` words."""
    found, first, words = [], 0, 0
    for n, line in enumerate(lines):
        words += sum(not punctuation for _, punctuation in line)
        if words >= PIECE_WORDS or n == len(lines) - 1:
            found.append(range(first, n + 1))
            first, words = n + 1, 0
    return found


def pieces(meeting: str, lines: Lines, mentions: Sequence[Any]) -> list[Document]:
    """Return the documents of one meeting, as written and plain."""
    found = []
    for number, held in enumerate(_pieces(lines)):
        part = [lines[n] for n in held]
        for name, plain in (("ami", False), ("ami-plain", True)):
            text, places = render(part, plain=plain)
            labels = []
            for line, a, b, category in mentions:
                if line not in held:
                    continue
                spans = [places[line - held.start, k] for k in range(a, b + 1) if (line - held.start, k) in places]
                if spans:
                    labels.append((spans[0][0], spans[-1][1], category))
            found.append(Document(name, f"{meeting}-{number:03d}-{name}", meeting, text, sorted(labels)))
    return found


def ami(annotations: Path) -> tuple[list[Document], Counter[str]]:
    """Return the documents of the meetings taken, and what the person rule dropped or trimmed in them."""
    with zipfile.ZipFile(annotations) as archive:
        meetings = _by_digest(
            sorted({n.split("/")[1].split(".")[0] for n in archive.namelist() if re.match(r"namedEntities/.+xml", n)})
        )
        for taken in (meetings[:AMI_MEETINGS], meetings):
            dropped: Counter[str] = Counter()
            read = [(m, *meeting_lines(archive, m, dropped)) for m in sorted(taken)]
            names = sum(c == "PERSON" for _, _, mentions in read for *_, c in mentions)
            print(f"ami: {names} person names in {len(taken)} meetings")
            if names >= AMI_LEAST_NAMES:
                break
    return [d for m, lines, mentions in read for d in pieces(m, lines, mentions)], dropped


def documents(files: Mapping[str, Path]) -> list[Document]:
    """Return every document of both sets, and print their sizes and what the person rule changed."""
    [parquet] = [p for name, p in files.items() if name.endswith(".parquet")]
    meetings, dropped = ami(files["ami_public_manual_1.6.2.zip"])
    found = [*gretel(parquet), *meetings]
    for name in ("gretel", "ami", "ami-plain"):
        held = [d for d in found if d.set == name]
        labels = Counter(c for d in held for *_, c in d.labels)
        print(f"{name}: {len(held)} documents of {len({d.unit for d in held})} units, labels {dict(labels)}")
    print(f"person rule: {sum(dropped.values())} mentions dropped or trimmed: {dict(dropped.most_common())}")
    return found


def answered(ids: Sequence[str], find: Callable[[], Sequence[Any]]) -> list[dict[str, Any]]:
    """Return a row for each of the documents `ids` from what `find` gives for each: its spans, or its fault.

    Raises:
        RuntimeError: a document was not answered for a cause that is not its text's, so every later one would fail
            alike.
    """
    start = time.monotonic()
    given = find()
    seconds = round((time.monotonic() - start) / len(ids), 2)
    rows = []
    for document, made in zip(ids, given, strict=True):
        row: dict[str, Any] = {"id": document, "spans": []}
        if isinstance(made, FaultRecord) and made.fault in TEXT_FAULTS and not made.load:
            row["error"] = f"{made.fault}: {made.message}"[:300]
        elif isinstance(made, (FaultRecord, NotRun)):
            raise RuntimeError(f"{document} was not answered: {made}")
        else:
            row["spans"] = [[int(a), int(b), str(c)] for a, b, c in zip(made.start, made.end, made.label, strict=True)]
        rows.append({**row, "seconds": seconds})
    return rows


def _given(task: Any, batch: Sequence[Document]) -> list[Any]:  # noqa: ANN401 - a configured `text.pii_spans`
    """Return the spans `task` marks in each document of `batch`, or what it gave instead."""
    records = [{"id": d.id, "inputs": {"text": PlainText(content=d.text)}} for d in batch]
    found = {
        r.id: getattr(made, "outputs", {}).get("spans", made) for r, made in task.map(sl.Dataset.from_records(records))
    }
    return [found[d.id] for d in batch]


def run(
    finder: str, found: Sequence[Document], out: Path, profile: ExecutionProfile | None, *, batch: int = BATCH
) -> None:
    """Append to `out/finder.jsonl` the spans `finder` marks in each document that has none there yet."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{finder}.jsonl"
    done = {row["id"] for row in saved_rows(path)}
    pending = [d for d in found if d.id not in done]
    with path.open("a", encoding="utf-8") as lines, sl.use(execution=profile):
        task = sl.text.PiiSpans(model=FINDERS[finder])
        for first in range(0, len(pending), batch):
            held = pending[first : first + batch]
            rows = answered([d.id for d in held], lambda: _given(task, held))
            print("".join(json.dumps(row) + "\n" for row in rows), end="", file=lines, flush=True)
            failed = sum("error" in row for row in rows)
            print(finder, first + len(held), "of", len(pending), rows[0]["seconds"], "failed", failed, flush=True)


def sampled(found: Sequence[Document], count: int | None) -> list[Document]:
    """Return `count` of the documents, taken by the digest of their ids; all of them with None."""
    if count is None:
        return list(found)
    by_id = {d.id: d for d in found}
    return [by_id[i] for i in _by_digest(list(by_id))[:count]]


def _baseline(text: str) -> list[Label]:
    return [(m.start(), m.end(), "OTHER") for m in _BASELINE_MARK.finditer(text)]


def _found_share(*, names: bool) -> Callable[[Any, Any], Metric]:
    def metric(reference: Any, marks: Any) -> Metric:  # noqa: ANN401 - the values given to `compare`
        held = counts(reference["text"], reference["labels"], marks)[0]
        lost = [m for c, m in held if (c == "PERSON") is names]
        return _ratio(f"found_{names}", "fraction", len(lost) - sum(lost), len(lost))

    return metric


def _wrong_share(reference: Any, marks: Any) -> Metric:  # noqa: ANN401 - the values given to `compare`
    text = reference["text"]
    marked = {i for start, end, _ in marks for i in range(start, end) if text[i].isalnum()}
    labeled = {i for start, end, _ in reference["labels"] for i in range(start, end)}
    return _ratio("wrong", "fraction", len(marked - labeled), len(marked))


def missed(category: str) -> Callable[[Any, Any], Metric]:
    """Return the metric of the share of one text's labels of `category` that the marks miss."""

    def metric(reference: Any, marks: Any) -> Metric:  # noqa: ANN401 - the values given to `compare`
        lost = [m for c, m in counts(reference["text"], reference["labels"], marks)[0] if c == category]
        return _ratio(f"missed_{category}", "fraction", sum(lost), len(lost))

    return metric


def false_marks(category: str) -> Callable[[Any, Any], Metric]:
    """Return the metric of the false marks of `category` per 1,000 words of one text."""

    def metric(reference: Any, marks: Any) -> Metric:  # noqa: ANN401 - the values given to `compare`
        wrong = counts(reference["text"], reference["labels"], marks)[1].count(category)
        return _ratio(f"false_{category}", "per 1,000 words", wrong, len(reference["text"].split()) / 1000)

    return metric


def _ratio(name: str, unit: str, numerator: float, denominator: float) -> Metric:
    value = numerator / denominator if denominator else 0.0
    return Metric(name=name, unit=unit, value=value, items=1, numerator=numerator, denominator=denominator)


def _person_first(categories: set[str]) -> list[str]:
    return sorted(categories, key=lambda c: (c != "PERSON", c))


def table(found: Sequence[Document], saved: Mapping[str, Mapping[str, Mapping[str, Any]]], name: str) -> str:
    """Return the tables of one set: per category, the missed and the false marks of each finder and pair."""
    held = [d for d in found if d.set == name]
    ready = [f for f, rows in saved.items() if all(d.id in rows for d in held)]
    groups = [(f,) for f in ready] + list(itertools.combinations(ready, 2))
    tools = {" + ".join(g): {d.id: [mark for f in g for mark in saved[f][d.id]["spans"]] for d in held} for g in groups}
    records = sl.Dataset.from_records([{"id": d.id, "sidecar": {"unit": d.unit}} for d in held])
    references = {d.id: {"text": d.text, "labels": d.labels} for d in held}
    labels = _person_first({c for d in held for *_, c in d.labels})
    marks = _person_first({m[2] for t in tools.values() for spans in t.values() for m in spans})

    def scored(metric: Callable[[Any, Any], Metric]) -> dict[str, Any]:
        compared = compare(tools, records, metric, references, group="unit")
        return {row.tool: row.own for row in compared.scores}

    lost = {c: scored(missed(c)) for c in labels}
    false = {c: scored(false_marks(c)) for c in marks}
    first = lost.get("PERSON", {})
    order = sorted(tools, key=lambda t: first[t].value if t in first else 0.0)
    totals = Counter(c for d in held for *_, c in d.labels)
    lines = [f"## {name}: {len(held)} documents, {len({d.unit for d in held})} units", "", "Missed, % of labels:", ""]
    lines += [f"| finder | {' | '.join(labels)} |", "|---" * (len(labels) + 1) + "|"]
    for tool in order:
        cells = [_cell(lost[c][tool], 100, totals[c]) for c in labels]
        lines.append(f"| {tool} | {' | '.join(cells)} |")
    lines += ["", "False marks per 1,000 words:", "", f"| finder | {' | '.join(marks)} |"]
    lines.append("|---" * (len(marks) + 1) + "|")
    for tool in order:
        cells = [_cell(false[c][tool], 1) for c in marks]
        lines.append(f"| {tool} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def summary(found: Sequence[Document], saved: Mapping[str, Mapping[str, Mapping[str, Any]]], name: str) -> str:
    """Return the summary of one set: each finder with all its documents, and the baseline."""
    held = [d for d in found if d.set == name]
    tools = {
        f: {d.id: rows[d.id]["spans"] for d in held} for f, rows in saved.items() if all(d.id in rows for d in held)
    }
    tools[BASELINE] = {d.id: _baseline(d.text) for d in held}
    records = sl.Dataset.from_records([{"id": d.id, "sidecar": {"unit": d.unit}} for d in held])
    references = {d.id: {"text": d.text, "labels": d.labels} for d in held}
    scored = [
        {row.tool: row.own for row in compare(tools, records, metric, references, group="unit").scores}
        for metric in (_found_share(names=True), _found_share(names=False), _wrong_share)
    ]
    labels = Counter("names" if c == "PERSON" else "others" for d in held for *_, c in d.labels)
    lines = [
        f"## {name}: {len(held)} documents, {labels['names']} names, {labels['others']} other details",
        "",
        "| finder | names found % | other details found % | marked text that is wrong % |",
        "|---|---|---|---|",
    ]
    for tool in tools:
        cells = ["-" if s[tool].value is None else f"{100 * s[tool].value:.1f}" for s in scored]
        lines.append(f"| {tool} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _cell(estimate: Any, scale: float, total: int = 0) -> str:  # noqa: ANN401 - an `Estimate` of `compare`
    """Return a value of `compare`, the labels behind a share, and its interval if it has one."""
    if estimate.value is None:
        return "-"
    of = f" ({round(estimate.value * total)} of {total})" if total else ""
    held = "" if estimate.low is None else f" [{scale * estimate.low:.1f}, {scale * estimate.high:.1f}]"
    return f"{scale * estimate.value:.1f}{of}{held}"


def report(found: Sequence[Document], out: Path) -> str:
    """Return the tables of every set, and each finder's time, failures and peak GPU memory."""
    saved = {f: {r["id"]: r for r in saved_rows(out / f"{f}.jsonl")} for f in FINDERS}
    saved = {f: rows for f, rows in saved.items() if rows}
    names = [n for n in ("ami", "ami-plain", "gretel") if any(d.set == n for d in found)]
    parts = [summary(found, saved, name) for name in names] + [table(found, saved, name) for name in names]
    parts.append("| finder | documents | failed | seconds per document, median | hours | peak MiB |")
    parts.append("|---|---|---|---|---|---|")
    for finder, rows in saved.items():
        seconds = [r["seconds"] for r in rows.values()]
        memory = out / f"{finder}.mib"
        peak = memory.read_text(encoding="utf-8").strip() if memory.exists() else "-"
        failed = sum("error" in r for r in rows.values())
        median, hours = statistics.median(seconds), sum(seconds) / 3600
        parts.append(f"| {finder} | {len(rows)} | {failed} | {median:.1f} | {hours:.1f} | {peak} |")
    return "\n".join(parts)


def sample(found: Sequence[Document], count: int) -> str:
    """Return `count` labeled spans of the synthetic set drawn at random, each in its context."""
    held = [(d, label) for d in found if d.set == "gretel" for label in d.labels]
    drawn = random.Random(0).sample(held, count)
    return "\n".join(
        f"{n} {c}: {d.text[max(0, s - 60) : s]!r} [{d.text[s:e]}] {d.text[e : e + 40]!r}"
        for n, (d, (s, e, c)) in enumerate(drawn)
    )


def main(given: Sequence[str] | None = None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("fetch", help="download the sets and print their sizes")
    sampling = steps.add_parser("sample", help="print labeled spans of the synthetic set")
    sampling.add_argument("--count", type=int, default=200)
    running = steps.add_parser("run", help="mark the documents with one finder")
    running.add_argument("finder", choices=FINDERS)
    running.add_argument("--profile", type=Path, help="an execution profile file; else the packaged default")
    running.add_argument("--batch", type=int, default=BATCH, help="documents a call holds")
    reporting = steps.add_parser("report", help="compare the saved spans")
    for step in (running, reporting):
        step.add_argument("--out", type=Path, required=True)
        step.add_argument("--documents", type=int, help="a sample of this many documents; else all")
    args = parser.parse_args(given)
    found = documents(_files())
    if args.step == "run":
        profile = ExecutionProfile.load(args.profile) if args.profile else None
        run(args.finder, sampled(found, args.documents), args.out, profile, batch=args.batch)
    elif args.step == "report":
        print(report(sampled(found, args.documents), args.out))
    elif args.step == "sample":
        print(sample(found, args.count))


if __name__ == "__main__":
    main()
