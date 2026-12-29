"""Class the times that Qwen3-ForcedAligner gives words, and compare each class with the reference.

1. Save the meetings of `word_masks.py` with their segments, in the current folder:

    python benchmarks/word_masks.py segments

2. In the `qwen-asr` env, on a GPU:

    python benchmarks/qwen_aligner_times.py REVISION word_masks-*-table-stream.npz

The model gives each start and end of a word alone, on a grid of 80 ms. The library then changes those that are out of
order. The table has, for each class of words, the error of the start and of the end, the median and the 95th
percentile, and the share of its words wholly outside their time widened by 0.3 s (`REACH_S`).
"""

import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy

MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
RATE = 16_000
MARGIN_S = 0.5
"""The sound given on each side of a segment, as `audio.align` does."""
REACH_S = 0.3
"""The `pad_s` of `speech_pii`."""
CLASSES = {
    "own": "times of the model",
    "changed": "a time the library changed",
    "beside own": "beside a word of no length, both with the times of the model",
    "beside changed": "beside a word the library gave no length",
    "changed beside": "beside a word of no length, with a time the library changed",
    "zero own": "no length, from the model",
    "zero changed": "no length, from the library",
    "edge": "across the edge of the segment",
}
Row = tuple[float, float, float, float]
"""The start and end the word was given, and those of the reference, in seconds."""


def window(samples: numpy.ndarray, low: float, high: float) -> tuple[numpy.ndarray, float]:
    """Return the samples from `low` to `high` seconds with `MARGIN_S` on each side, and the second they start at."""
    first = max(0, round((low - MARGIN_S) * RATE))
    return samples[first : round((high + MARGIN_S) * RATE)], first / RATE


def classes(given: Sequence[float], times: Sequence[float], low: float, high: float) -> list[str]:
    """Return the class of each word of a segment from `low` to `high`.

    `given` has the start and the end of each word from the model, and `times` those from the library.
    """
    own = [a == b for a, b in zip(given, times, strict=True)]
    whole = [a and b for a, b in zip(own[::2], own[1::2], strict=True)]
    starts, ends = times[::2], times[1::2]
    empty = [b <= a for a, b in zip(starts, ends, strict=True)]
    found = []
    for i, mine in enumerate(whole):
        beside = [
            *([i - 1] if i and empty[i - 1] and ends[i - 1] == starts[i] else []),
            *([i + 1] if i + 1 < len(whole) and empty[i + 1] and starts[i + 1] == ends[i] else []),
        ]
        if empty[i]:
            name = "zero own" if mine else "zero changed"
        elif starts[i] < low or ends[i] > high:
            name = "edge"
        elif beside and mine:
            name = "beside own" if all(whole[j] for j in beside) else "beside changed"
        elif beside:
            name = "changed beside"
        else:
            name = "own" if mine else "changed"
        found.append(CLASSES[name])
    return found


def table(found: Mapping[str, Sequence[Row]]) -> str:
    """Return a row for each class that has words."""
    words = sum(len(rows) for rows in found.values())
    lines = ["| words | count | share | start | end | wholly outside |", "| --- | --- | --- | --- | --- | --- |"]
    for name in CLASSES.values():
        if not found.get(name):
            continue
        start, end, first, last = numpy.array(found[name]).T
        errors = (numpy.percentile(numpy.abs(e), [50, 95]) for e in (start - first, end - last))
        shown = [f"{median:.2f} / {most:.2f} s" for median, most in errors]
        outside = numpy.mean((last <= start - REACH_S) | (first >= end + REACH_S))
        cells = [name, str(start.size), f"{100 * start.size / words:.1f} %", *shown, f"{100 * outside:.1f} %"]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    """Place the words of each saved case and print the table over all of them."""
    import torch  # noqa: PLC0415 - loads after the arguments are read
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from qwen_asr import Qwen3ForcedAligner  # noqa: PLC0415

    revision, *cases = sys.argv[1:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = Qwen3ForcedAligner.from_pretrained(snapshot_download(MODEL, revision=revision), dtype=torch.float32)
    aligner.model = aligner.model.to(device).eval()
    processor = aligner.aligner_processor
    repair, seen = processor.fix_timestamp, []

    def watched(given: numpy.ndarray) -> list[int]:
        times: list[int] = repair(given)
        seen.append((given.tolist(), times))
        return times

    processor.fix_timestamp = watched
    found: dict[str, list[Row]] = defaultdict(list)
    for case in cases:
        with numpy.load(case) as saved:
            samples, spans, segment, texts, reference = (
                saved[k] for k in ("samples", "spans", "segment", "texts", "times")
            )
        for i, (low, high) in enumerate(spans.tolist()):
            cut, origin = window(samples, low, high)
            words = segment == i
            aligner.align((cut, RATE), " ".join(texts[words]), "English")
            given, times = ([origin + t / 1000 for t in at] for at in seen.pop())
            names = classes(given, times, low, high)
            for name, start, end, (first, last) in zip(names, times[::2], times[1::2], reference[words], strict=True):
                found[name].append((start, end, first, last))
        print(case, flush=True)
    print(table(found))


if __name__ == "__main__":
    main()
