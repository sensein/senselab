"""Score the ways of `text.judge_masking` on texts that no setting was chosen on.

1. Write the texts, with the prompt that the task gives a language model for each. `--ami` adds real meetings:

    python benchmarks/judge_masking.py texts --out DIR --ami

2. On a GPU, ask each model in a process of its own, a language model in an env that holds its vLLM:

    ENV/bin/python benchmarks/judge_masking.py ask gemma --out DIR
    python benchmarks/judge_masking.py decide clef --out DIR
    python benchmarks/judge_masking.py run vllm --out DIR --set short

3. Report on the saved answers:

    python benchmarks/judge_masking.py report --out DIR

`ask` sends the task's prompts to vLLM many at once, and `report` reads the replies as the task does. `decide` asks
`text.decide` the task's questions about pieces and about whole texts. `run` calls the task itself.

Every text with something left has a twin with nothing left, and the two are resampled together. The sets are `short`
(four sentences, one identifier), `several` (eight sentences, three to six), `long` (3,000 to 5,000 words, one or five),
`near` (twenty texts that hold ages, amounts, and vague times, and nothing left), and `ami` (about 2,500 words of a
meeting of the AMI corpus, whose labeled names, places, organizations, and dates are masked, but for three names in one
of the twins). A name of AMI is a labeled person none of whose words is ever written without a capital there.
`short-plain` and `several-plain` have no capitals and no punctuation.
"""

import argparse
import hashlib
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from left_identifiers import ASKED, DECIDERS, _load, _mapped, _save  # noqa: E402 - beside this file

SEED = 20261229
LONG_TEXTS, LONG_WORDS, NEAR_TEXTS = 24, (3000, 5000), 20
SEVERAL_TEXTS, SEVERAL_LEFT = 60, (3, 6)
AMI_TEXTS, AMI_WORDS, AMI_LEFT = 30, 2500, 3
AMI_TYPES = {
    **dict.fromkeys(("ne_111", "ne_1111", "ne_1112", "ne_1113", "ne_1114", "ne_112", "ne_113"), "PERSON"),
    "ne_13": "LOCATION",
    "ne_14": "ORGANIZATION",
    "ne_22": "DATE_TIME",
}
WHOLE = 10**6
"""More words than a text has: `decide` then asks about the whole text at once."""
_NITE = "{http://nite.sourceforge.net/}"
_PLACEHOLDER = re.compile(r"(\[[A-Z]+\])")

Part = tuple[str, str | None]
"""A stretch of a text, and its kind if it is something left."""


def parts_of(template: str, value: str, kind: str | None) -> list[Part]:
    """Return the parts of a sentence whose `{}` is `value`, left there when `kind` says of what kind it is."""
    before, _, after = template.partition("{}")
    return [(before, None), (value, kind), (after, None)] if "{}" in template else [(template, None)]


def plain(said: str) -> str:
    """Return `said` as a speech recognizer may write it: no capitals and no punctuation, but its placeholders."""
    bare = (re.sub(r"[.,?!:;]+(?=\s|$)", "", part) for part in _PLACEHOLDER.split(said))
    return "".join(part if _PLACEHOLDER.fullmatch(part) else part.lower() for part in bare)


def text_row(name: str, pair: str, parts: Sequence[Part], *, bare: bool = False) -> dict[str, Any]:
    """Return the text of `parts` with the place and kind of everything left in it; `bare` writes it as `plain`."""
    text, left = "", []
    for said, kind in parts:
        shown = plain(said) if bare else said
        if kind:
            left.append((len(text), len(text) + len(shown), kind))
        text += shown
    side = "left" if left else "clean"
    return {"id": f"{pair}-{side}", "set": name, "pair": pair, "text": text, "left": left}


def joined(sentences: Sequence[Sequence[Part]]) -> list[Part]:
    """Return the parts of `sentences` with a space between them."""
    found: list[Part] = []
    for sentence in sentences:
        found += [*([(" ", None)] if found else []), *sentence]
    return found


class Source:
    """The made-up sentences: each identifier and each wording is given in turn, in a shuffled order."""

    def __init__(self, held: Mapping[str, Any], rng: random.Random) -> None:
        """Shuffle the parts of `held`, the content of `judge_masking_texts.yaml`."""
        self.held, self.rng, self.at = held, rng, defaultdict(int)
        self.values = {kind: rng.sample(v := one["values"].split("|"), len(v)) for kind, one in held["kinds"].items()}

    def twins(self, kind: str) -> tuple[list[Part], list[Part]]:
        """Return a sentence with the next identifier of `kind` left, and the same with a placeholder or without."""
        number, one = self.at[kind], self.held["kinds"][kind]
        self.at[kind] += 1
        template, without = one["sentences"][number % len(one["sentences"])]
        values = self.values[kind]
        tag = self.rng.choice([*one["tags"], "REDACTED"])
        clean = parts_of(template, f"[{tag}]", None) if self.rng.random() < 0.5 else [(without, None)]  # noqa: PLR2004
        return parts_of(template, values[number % len(values)], kind), clean

    def other(self) -> list[Part]:
        """Return a sentence with nothing left: every second one has a placeholder."""
        return [(self.rng.choice(self.held["others"])[self.rng.randrange(2)], None)]

    def near(self) -> list[Part]:
        """Return a sentence that holds something that looks like an identifier."""
        return [(self.rng.choice(self.held["near"]), None)]

    def filler(self) -> list[Part]:
        """Return a sentence of a long text; one in ten is of `other` and one in twenty of `near`."""
        dice, parts = self.rng.random(), self.held["filler"]
        if dice < 0.15:  # noqa: PLR2004
            return self.other() if dice < 0.1 else self.near()  # noqa: PLR2004
        start, who, did, how, end = (self.rng.choice(parts[name]) for name in ("starts", "who", "did", "how", "ends"))
        return [(f"{start}, {who} {did} {how}, {end}.", None)]


def _pair(name: str, pair: str, around: Sequence[Sequence[Part]], left: Sequence[Any], rng: random.Random) -> Any:  # noqa: ANN401
    """Return the twins of `around` with the sentences `left` at random places among them."""
    places = sorted(rng.sample(range(len(around) + len(left)), len(left)))
    sides = []
    for side in (0, 1):
        said, rest = iter(left), iter(around)
        order = [next(said)[side] if n in places else next(rest) for n in range(len(around) + len(left))]
        sides.append(joined(order))
    bare = [text_row(f"{name}-plain", f"{pair}-plain", side, bare=True) for side in sides] if name != "long" else []
    return [*(text_row(name, pair, side) for side in sides), *bare]


def made_up(held: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the texts that are made up here."""
    rng = random.Random(SEED)
    source, kinds, found = Source(held, rng), list(held["kinds"]), []
    for kind in kinds:
        for n in range(len(source.values[kind])):
            found += _pair("short", f"{kind}-{n}", [source.other() for _ in range(3)], [source.twins(kind)], rng)
    for n in range(SEVERAL_TEXTS):
        left = [source.twins(rng.choice(kinds)) for _ in range(rng.randint(*SEVERAL_LEFT))]
        found += _pair("several", f"several-{n}", [source.other() for _ in range(8 - len(left))], left, rng)
    for n in range(LONG_TEXTS):
        around, words = [], rng.randint(*LONG_WORDS)
        while sum(len(said.split()) for one in around for said, _ in one) < words:
            around.append(source.filler())
        left = [source.twins(rng.choice(kinds)) for _ in range(1 if n % 2 else 5)]
        found += _pair("long", f"long-{n}", around, left, rng)
    near = [joined([source.near() for _ in range(4)]) for _ in range(NEAR_TEXTS)]
    return [*found, *(text_row("near", f"near-{n}", parts) for n, parts in enumerate(near))]


def _turns(archive: zipfile.ZipFile, meeting: str) -> list[list[tuple[str, bool, str]]]:
    """Return the turns of `meeting` by start, each a list of words: the text, whether it is punctuation, and the id."""
    turns = []
    for name in archive.namelist():
        if not (name.startswith(f"words/{meeting}.") and name.endswith(".words.xml")):
            continue
        last, speaker = None, name.split("/")[1].removesuffix(".words.xml")
        for node in ET.fromstring(archive.read(name)):  # noqa: S314 - pinned
            if node.tag != "w" or not (node.text or "").strip():
                continue
            start = float(node.get("starttime") or last or 0)
            if last is None or start - last > 0.5:  # noqa: PLR2004 - a pause
                turns.append((start, []))
            word = (
                node.text.strip().replace("_", ""),
                node.get("punc") == "true",
                f"{speaker}#{node.get(_NITE + 'id')}",
            )
            turns[-1][1].append(word)
            last = float(node.get("endtime") or start)
    return [words for _, words in sorted(turns, key=lambda turn: turn[0])]


def _mentions(archive: zipfile.ZipFile, meeting: str) -> Iterator[tuple[str, str, str]]:
    """Yield the first and the last word and the kind of each labeled mention of `meeting`."""
    for name in archive.namelist():
        if not (name.startswith(f"namedEntities/{meeting}.") and name.endswith(".xml")):
            continue
        for entity in ET.fromstring(archive.read(name)):  # noqa: S314 - pinned
            types = [re.findall(r"id\(([^)]+)\)", n.get("href", "")) for n in entity.findall(f"{_NITE}pointer")]
            for child in entity.findall(f"{_NITE}child"):
                file, _, ids = child.get("href", "").partition("#")
                ends = re.findall(r"id\(([^)]+)\)", ids)
                if types and types[0] and ends and types[0][0] in AMI_TYPES:
                    speaker = file.removesuffix(".words.xml")
                    yield f"{speaker}#{ends[0]}", f"{speaker}#{ends[-1]}", AMI_TYPES[types[0][0]]


def _masked(turns: Sequence[Any], spans: Mapping[str, tuple[str, str]], kept: Sequence[str]) -> list[Part]:
    """Return the parts of `turns` with the mention that starts at each word of `spans` masked, but for `kept`."""
    parts: list[Part] = []
    for turn in turns:
        parts.append(("\n" if parts else "", None))
        words, n = list(turn), 0
        while n < len(words):
            said, punctuation, key = words[n]
            space = "" if punctuation or parts[-1][0] in ("", "\n") else " "
            if key in spans:
                last, kind = spans[key]
                end = next((k for k in range(n, len(words)) if words[k][2] == last), n)
                said = " ".join(word for word, mark, _ in words[n : end + 1] if not mark)
                n = end
                parts += [(space, None), (said, kind) if key in kept else (f"[{kind.split('_')[0]}]", None)]
            else:
                parts.append((space + said, None))
            n += 1
    return parts


def ami(path: Path) -> list[dict[str, Any]]:
    """Return pieces of the meetings in the archive `path`, two a meeting at most, their labeled mentions masked."""
    rng, found = random.Random(SEED), []
    with zipfile.ZipFile(path) as archive:
        meetings = sorted(
            {
                n.split("/")[1].split(".")[0]
                for n in archive.namelist()
                if n.startswith("namedEntities/") and ".xml" in n
            },
            key=lambda m: hashlib.sha256(m.encode()).hexdigest(),
        )
        read = {meeting: _turns(archive, meeting) for meeting in meetings}
        small = {word for turns in read.values() for turn in turns for word, _, _ in turn if word[:1].islower()}
        for meeting in meetings:
            said = [word for turn in read[meeting] for word in turn]
            at = {key: n for n, (_, _, key) in enumerate(said)}
            spans = {}
            for first, last, kind in _mentions(archive, meeting):
                name = [word for word, mark, _ in said[at.get(first, 0) : at.get(last, -1) + 1] if not mark]
                if kind != "PERSON" or name and all(w[:1].isupper() and w.lower() not in small for w in name):
                    spans[first] = (last, kind)
            pieces: list[list[Any]] = [[]]
            for turn in read[meeting]:
                if sum(map(len, pieces[-1])) >= AMI_WORDS:
                    pieces.append([])
                pieces[-1].append(turn)
            for number, piece in enumerate(pieces[:2]):
                names = [key for turn in piece for _, _, key in turn if spans.get(key, ("", ""))[1] == "PERSON"]
                if len(names) < AMI_LEFT:
                    continue
                for kept in (rng.sample(names, AMI_LEFT), []):
                    found.append(text_row("ami", f"ami-{meeting}-{number}", _masked(piece, spans, kept)))
                if len(found) >= 2 * AMI_TEXTS:
                    return found
    return found


def texts(out: Path, *, meetings: bool) -> None:
    """Save every text with the task's prompt for it, and print how many there are."""
    import yaml  # noqa: PLC0415 - the env of a language model may have none
    from senselab.text.tasks.judge_masking.engine import build_prompt  # noqa: PLC0415 - as below
    from senselab.text.tasks.judge_masking.settings import packaged  # noqa: PLC0415 - as below
    from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch  # noqa: PLC0415 - as below

    held = yaml.safe_load((HERE / "judge_masking_texts.yaml").read_text("utf-8"))
    rows = made_up(held)
    if meetings:
        manifest = DataManifest.load(HERE / "manifests" / "ami-name-labels.yaml")
        [archive] = fetch(manifest, cache_root=default_cache_root(), verify="full", network="online").values()
        rows += ami(archive)
    task = packaged()["task"]
    out.mkdir(parents=True, exist_ok=True)
    _save(out, "texts", [{**r, "prompt": build_prompt(task["instruction"], task["kinds"], r["text"])} for r in rows])
    for name in dict.fromkeys(r["set"] for r in rows):
        own = [r for r in rows if r["set"] == name]
        words = [len(r["text"].split()) for r in own]
        print(
            f"{name}: {len(own)} texts of {min(words)} to {max(words)} words, {sum(len(r['left']) for r in own)} left"
        )


def ask(name: str, out: Path) -> None:
    """Save the reply of the language model `name` to each prompt, in vLLM, by the likeliest token."""
    from transformers import AutoTokenizer, GenerationConfig  # noqa: PLC0415 - in the model's env alone
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - as above

    held, how = _load(out / "texts.jsonl"), ASKED[name]
    pinned = {"revision": how["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(how["model"], **pinned)
    ends = GenerationConfig.from_pretrained(how["model"], **pinned).eos_token_id
    engine = LLM(
        model=how["model"], **pinned, tokenizer_revision=how["revision"], seed=0, dtype="bfloat16",
        max_model_len=32768 if name == "glimmer" else 16384, max_num_seqs=32, gpu_memory_utilization=0.9,
        generation_config="vllm", limit_mm_per_prompt={"image": 0}, enable_prefix_caching=False,
    )  # fmt: skip
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], add_generation_prompt=True, **how.get("template", {}),
            return_dict=False,
        )
        for row in held
    ]  # fmt: skip
    sampling = SamplingParams(
        temperature=0, max_tokens=16384 if name == "glimmer" else 4096, skip_special_tokens=False,
        stop_token_ids=ends if isinstance(ends, list) else [ends],
    )  # fmt: skip
    answers = [a.outputs[0] for a in engine.generate([{"prompt_token_ids": p} for p in prompts], sampling)]
    rows = [
        {"id": r["id"], "reply": a.text, "ended": a.finish_reason == "stop", "tokens": [len(p), len(a.token_ids)]}
        for r, a, p in zip(held, answers, prompts, strict=True)
    ]
    _save(out, f"ask-{name}", rows)


def decide(name: str, out: Path) -> None:
    """Save the probability of each kind in each piece, and in each whole text, that `text.decide` on `name` gives."""
    from senselab.text.tasks.judge_masking.engine import neutral, pieces  # noqa: PLC0415 - as below
    from senselab.text.tasks.judge_masking.settings import packaged  # noqa: PLC0415 - as below

    import senselab as sl  # noqa: PLC0415 - the env of a language model has no senselab

    held, given = _load(out / "texts.jsonl"), packaged()
    asked = [{"name": k["name"], "type": "noul", "instructions": k["question"]} for k in given["task"]["kinds"]]
    policy = sl.LicensePolicy(accept=frozenset({DECIDERS[name].split("@")[0]}))
    for words in (given["clef"]["piece_words"], WHOLE):
        at, read = {}, {}
        for row in held:
            for start, end in pieces(row["text"], words):
                key = f"{row['id']}.{start}"
                at[key] = (row["id"], start, end)
                stand = (given["task"]["placeholder"], given["clef"]["stand_ins"], given["clef"]["other_stand_in"])
                read[key] = neutral(row["text"][start:end], *stand)
        rows: dict[str, list[Any] | None] = {row["id"]: [] for row in held}
        with sl.use(config=sl.RunConfig(licenses=policy)):
            for key, outputs in _mapped(sl.text.Decide(questions=asked, model=DECIDERS[name]), "texts", read).items():
                own, start, end = at[key]
                if outputs is None or rows[own] is None:
                    rows[own] = None
                    continue
                said = outputs["probabilities"]
                for kind, option, chance in zip(said.question, said.option, said.probability, strict=True):
                    if option == "true":
                        rows[own].append([start, end, str(kind), float(chance)])
        _save(
            out,
            f"decide-{name}-{'whole' if words == WHOLE else 'pieces'}",
            [{"id": k, "rows": v} for k, v in rows.items()],
        )


def run(backend: str, out: Path, name: str) -> None:
    """Save what `text.judge_masking` itself gives on `backend` for the texts of set `name`."""
    import senselab as sl  # noqa: PLC0415 - as above

    models = {
        "vllm": None,
        "glimmer": f"{ASKED['glimmer']['model']}@{ASKED['glimmer']['revision']}",
        "clef": DECIDERS["clef"],
    }
    accept = frozenset({models[backend].split("@")[0]} if models[backend] else ())
    rows = []
    with sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=accept))):
        read = {row["id"]: row["text"] for row in _load(out / "texts.jsonl") if row["set"] == name}
        for key, outputs in _mapped(sl.text.JudgeMasking(model=models[backend]), "text", read).items():
            left = outputs and outputs["left"]
            chance = [1.0] * len(left.start) if left and left.score is None else left and left.score.tolist()
            found = left and [
                list(r) for r in zip(left.start.tolist(), left.end.tolist(), left.label.tolist(), chance, strict=True)
            ]
            rows.append({"id": key, "rows": found})
    _save(out, f"run-{backend}-{name}", rows)


def scored(row: Mapping[str, Any], rows: Sequence[Sequence[Any]] | None, *, pieces: bool) -> dict[str, float]:
    """Return how many of what is left in `row` the `rows` found and named rightly, and how many rows are of nothing.

    A row finds what it touches; one of `pieces` finds only what is of its kind. A text without an answer has found
    nothing, and flagged nothing.
    """
    rows = rows or []

    def touches(one: Sequence[Any], left: Sequence[Any]) -> bool:
        return one[0] < left[1] and left[0] < one[1] and (not pieces or one[2] == left[2])

    found = [[one for one in rows if touches(one, left)] for left in row["left"]]
    return {
        "left": len(row["left"]),
        "found": sum(map(bool, found)),
        "named": sum(any(one[2] == left[2] for one in own) for own, left in zip(found, row["left"], strict=True)),
        "false": sum(not any(touches(one, left) for left in row["left"]) for one in rows),
        "flagged": float(bool(rows)),
        "words": len(row["text"].split()),
    }


def _answers(out: Path, texts: Mapping[str, dict[str, Any]], cut: float) -> dict[str, dict[str, list[Any] | None]]:
    """Return the rows of each way by text, None for a text that was not judged, and print why those were not."""
    from senselab.text.tasks.judge_masking.engine import read_answer  # noqa: PLC0415 - as below
    from senselab.text.tasks.judge_masking.settings import packaged  # noqa: PLC0415 - as below
    from senselab_worker.faults import ContentFault  # noqa: PLC0415 - as below

    given, ways = packaged(), {}
    kinds = [kind["name"] for kind in given["task"]["kinds"]]
    for path in sorted(out.glob("*-*.jsonl")):
        ways[path.stem] = found = {}
        for answer in _load(path):
            if "reply" not in answer:
                rows = answer["rows"]
                found[answer["id"]] = rows if rows is None else [r for r in rows if r[3] >= cut]
                continue
            opens = given["glimmer"]["answer_opens"] if path.stem == "ask-glimmer" else None
            found[answer["id"]] = None
            try:
                if not answer["ended"]:
                    raise ContentFault("the answer was cut off")
                text = texts[answer["id"]]["text"]
                found[answer["id"]] = read_answer(
                    answer["reply"], text, kinds, given["task"]["placeholder"], opens=opens
                )
            except ContentFault as fault:
                print(f"{path.stem}, {answer['id']}: {fault}")
    return ways


def report(out: Path, cut: float) -> None:
    """Print, for each set and way, the shares found and wrongly flagged with their intervals, and the false rows."""
    from senselab.evaluation import ONE_RECORDING_EACH, compare  # noqa: PLC0415 - as above

    import senselab as sl  # noqa: PLC0415 - as above

    held = {row["id"]: row for row in _load(out / "texts.jsonl")}
    ways = _answers(out, held, cut)
    for name in dict.fromkeys(row["set"] for row in held.values()):
        own = {key: row for key, row in held.items() if row["set"] == name}
        print(
            f"\n{name}\n| way | found, % | of the right kind, % | clean texts flagged, % "
            "| false rows per 1,000 words | not judged |"
        )
        print("|---|---|---|---|---|---|")
        for way, answers in ways.items():
            if not own.keys() <= answers.keys():
                continue
            marks = {
                k: scored(row, answers[k], pieces=way.startswith(("decide", "run-clef"))) for k, row in own.items()
            }
            left = {held[k]["pair"]: m for k, m in marks.items() if m["left"]}
            clean = {held[k]["pair"]: m for k, m in marks.items() if not m["left"]}
            cells = []
            for side, shares in (
                (left, {"found": lambda m: m["found"] / m["left"], "named": lambda m: m["named"] / m["left"]}),
                (clean, {"flagged": lambda m: m["flagged"]}),
            ):
                for part, share in shares.items():
                    if not side:
                        cells.append("-")
                        continue
                    records = sl.Dataset.from_records([{"id": pair, "sidecar": {}} for pair in side])
                    given = {way: {pair: float(share(m)) for pair, m in side.items()}}
                    [row] = compare(
                        given, records, lambda _, x: x, dict.fromkeys(side, 1.0), group=ONE_RECORDING_EACH
                    ).scores
                    total = sum(m["left"] for m in side.values()) if side is left else len(side)
                    cells.append(_cell(row.own, sum(int(m[part]) for m in side.values()), total))
            false = 1000 * sum(m["false"] for m in marks.values()) / sum(m["words"] for m in marks.values())
            print(f"| {way} | {' | '.join(cells)} | {false:.2f} | {sum(answers[k] is None for k in own)} |")


def _cell(share: Any, count: int, total: int) -> str:  # noqa: ANN401 - an `Estimate` of `compare`
    said = f"{100 * share.value:.1f} ({count} of {total})"
    return said if share.low is None else f"{said} [{100 * share.low:.1f}, {100 * share.high:.1f}]"


def main() -> None:
    """Run the command given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("texts", "ask", "decide", "run", "report"))
    parser.add_argument("model", nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ami", action="store_true", help="add the meetings of the AMI corpus")
    parser.add_argument("--set", default="short", help="the texts that `run` reads")
    parser.add_argument("--cut", type=float, default=0.1, help="the probability from which a kind is left")
    given = parser.parse_args()
    if given.command == "texts":
        texts(given.out, meetings=given.ami)
    elif given.command == "report":
        report(given.out, given.cut)
    elif given.command == "run":
        run(given.model, given.out, given.set)
    else:
        {"ask": ask, "decide": decide}[given.command](given.model, given.out)


if __name__ == "__main__":
    main()
