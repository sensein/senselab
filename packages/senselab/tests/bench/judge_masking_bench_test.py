"""`benchmarks/judge_masking.py`: the places it says something is left at, and the scores."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    """Return the benchmark as a module."""
    spec = importlib.util.spec_from_file_location("judge_masking_bench", BENCHMARKS / "judge_masking.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_text_with_something_left_says_where_and_has_a_twin_without_it(bench: ModuleType) -> None:
    """An identifier is at its place in its text, whole, and nowhere in the twin."""
    held = yaml.safe_load((BENCHMARKS / "judge_masking_texts.yaml").read_text("utf-8"))
    sentences = [s for one in held["kinds"].values() for s in one["sentences"]] + held["others"]
    assert all(len(both) == 2 for both in sentences)
    rows = bench.made_up(held)
    values = {v for one in held["kinds"].values() for v in one["values"].split("|")}
    known = values | {bench.plain(v) for v in values}
    pairs: dict[str, dict[bool, dict[str, object]]] = {}
    for row in rows:
        assert {row["text"][a:b] for a, b, _ in row["left"]} <= known
        pairs.setdefault(row["pair"], {})[bool(row["left"])] = row
    assert all(len(sides) == 2 for pair, sides in pairs.items() if not pair.startswith("near"))
    long = [len(row["text"].split()) for row in rows if row["set"] == "long"]
    assert min(long) >= 3000 and len(long) == 2 * bench.LONG_TEXTS
    old = json.dumps(bench.sys.modules["left_identifiers"].LEFT, ensure_ascii=False)
    assert not [v for v in values if v in old]


def test_a_piece_finds_only_what_is_of_its_kind(bench: ModuleType) -> None:
    """A row of a piece holds everything in it, so its kind says what it found; a quote finds what it touches."""
    row = {"left": [[0, 3, "PERSON"], [9, 12, "ID"]], "text": "Zoe said 123"}
    rows = [[0, 12, "PERSON", 0.9], [0, 12, "DATE_TIME", 0.4]]
    piece, quote = bench.scored(row, rows, pieces=True), bench.scored(row, [[0, 5, "ID", 1.0]], pieces=False)
    assert (piece["found"], piece["named"], piece["false"]) == (1, 1, 1)
    assert (quote["found"], quote["named"], quote["false"]) == (1, 0, 0)
    assert bench.scored(row, None, pieces=False)["found"] == 0
