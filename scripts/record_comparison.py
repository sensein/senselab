"""Save a comparison of tools for the "Comparisons" page of the docs site.

Usage, from a checkout::

    uv run python scripts/record_comparison.py NAME DATA=FILE [DATA=FILE ...]

First write `docs_site/comparison_records/NAME.yaml`, what no program knows of the data and the tools; the README there
says how. `DATA` is a name under its `data`, and `FILE` the comparison over that data: `Comparison.to_dict()` as JSON,
or for one that a script scored `{"senselab": VERSION, "tools": [...], "table": {...}}` with the fields of `Ran` and
`Table` of `senselab.reference._comparisons`. It writes `NAME.json` with the numbers, and without the recordings, the
people and the messages. Data without a public license is refused, and nothing is written.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from senselab.reference import _comparisons as records

ROOT = Path(__file__).resolve().parents[1]


def record(files: Sequence[tuple[str, Path]]) -> records.Record:
    """Return the record of the comparisons in `files`, each with the name of its data.

    Raises:
        ValueError: some are scored by a script and others not, or a tool or senselab is not the same in all.
    """
    given = [(data, json.loads(path.read_text("utf-8"))) for data, path in files]
    by_script = {"table" in held for _, held in given}
    versions = {held["senselab"] if "table" in held else held["versions"]["senselab"] for _, held in given}
    ran: dict[str, records.Ran] = {}
    for _, held in given:
        for row in held["tools"]:
            tool = records.Ran.model_validate(row) if "table" in held else records.ran_of(row)
            if ran.setdefault(tool.tool, tool) != tool:
                raise ValueError(f"{tool.tool} was not run alike on all data")
    if len(by_script) > 1 or len(versions) > 1:
        raise ValueError("one record is of one version of senselab, and scored in one way")
    return records.Record(
        format="comparison-record@1.0",
        scored_by="script" if by_script.pop() else "compare",
        senselab=versions.pop(),
        tools=tuple(ran.values()),
        tables=tuple(
            records.Table.model_validate({**held["table"], "data": data})
            if "table" in held
            else records.table_of(held, data)
            for data, held in given
        ),
    )


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    """Write the record of the comparison named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("files", nargs="+", metavar="DATA=FILE")
    asked = parser.parse_args(argv)
    facts = records.read_facts(root, asked.name)
    pairs = [part.partition("=") for part in asked.files]
    made = record([(data, Path(path)) for data, _, path in pairs])
    records.check(asked.name, made, facts)
    path = root / records.RECORDS / f"{asked.name}.json"
    path.write_text(json.dumps(made.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", "utf-8")
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
