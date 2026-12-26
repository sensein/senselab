"""Write the 1.x sentiment and emotion scores of LibriSpeech transcripts: the goldens `text.classify` meets.

Usage, in the environment of a synced 1.x checkout of alpha `156acfc2a3befcca4d38fb44d240e61bd89c0ca5`::

    python benchmarks/text_classify_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE

Each of the first `COUNT` chapters of the LibriSpeech tarball `ARCHIVE` is an item holding two texts, its first
utterance and its whole transcript, in lower case. 1.x scores both by `analyze_sentiment` for `KIND` `sentiment` and
by `classify_text_emotions` for `emotion`, with each `long_text` rule and an overlap of `OVERLAP` tokens, on `DEVICE`
(`cpu` or `cuda`). The model loads float32, as 2.x does, and the record names its dtype.
"""

import argparse
import json
import tarfile
from pathlib import Path

from golden_1x import float32_loads, loaded_dtype

OVERLAP = 64
RULES = ("window", "truncate")


def chapters(archive: Path, count: int) -> list[tuple[str, list[str]]]:
    """Return the first `count` chapters of the LibriSpeech `archive` as `(name, its utterances' texts)`.

    Raises:
        ValueError: the archive holds fewer chapters.
    """
    found: list[tuple[str, list[str]]] = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            handle = tar.extractfile(member) if member.name.endswith(".trans.txt") else None
            if handle is None:
                continue
            lines = handle.read().decode("utf-8").splitlines()
            found.append((Path(member.name).name, [line.split(" ", 1)[1].lower() for line in lines]))
            if len(found) == count:
                return found
    raise ValueError(f"{archive} holds {len(found)} chapters, not {count}")


def main(  # noqa: PLR0913 - the output, the archive and count, and what to score with and on
    out: Path, archive: Path, count: int, kind: str, model_id: str, revision: str, device: str
) -> None:
    """Score the texts of `count` chapters of `archive` with 1.x and write the records to `out`."""
    from transformers import AutoModelForSequenceClassification

    from senselab.text.tasks.sentiment_analysis import analyze_sentiment, classify_text_emotions
    from senselab.text.tasks.sentiment_analysis.huggingface import TextClassifierFactory
    from senselab.utils.data_structures import DeviceType, HFModel

    float32_loads(AutoModelForSequenceClassification)
    score = {"sentiment": analyze_sentiment, "emotion": classify_text_emotions}[kind]
    model = HFModel(path_or_uri=model_id, revision=revision)
    items = []
    for name, utterances in chapters(archive, count):
        texts = [utterances[0], " ".join(utterances)]
        results = {
            rule: score(texts, model=model, device=DeviceType(device), long_text=rule, window_stride=OVERLAP)
            for rule in RULES
        }
        items.append({"id": name, "texts": texts, **{r: [x.model_dump() for x in v] for r, v in results.items()}})
    record = {
        "kind": kind,
        "device": device,
        "overlap": OVERLAP,
        "dtype": loaded_dtype({str(k): v for k, v in TextClassifierFactory._models.items()}),
        "items": items,
    }
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("kind", choices=("sentiment", "emotion"))
    parser.add_argument("model_id")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    main(**vars(parser.parse_args()))
