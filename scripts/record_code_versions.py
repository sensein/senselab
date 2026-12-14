"""Record each senselab task's and backend's version and implementation digests in ``data/code_versions.json``.

Removed and version-bumped declarations are recorded as they are. Everything else needs a flag naming it: a new
declaration ``--new``; one whose implementation changed at an unchanged version ``--output-unchanged``, or
``--output-unchanged-from MODULE`` when only that module (or data file) moved in it. Anything a flag does not cover is
refused and nothing is written. ``--attested-against BASE`` writes nothing and prints each entry the record
re-recorded at an unchanged version since the record ``BASE``.

Usage::

    uv run python scripts/record_code_versions.py [--new NAME ...] [--output-unchanged NAME ...]
        [--output-unchanged-from SOURCE ...]
    uv run python scripts/record_code_versions.py --attested-against BASE
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from senselab._api.packaged import register
from senselab_core.kernel.declare import Registry
from senselab_core.testing.code_versions import Refused, attested, declared, read_record, rerecord, write_record

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "packages" / "senselab" / "src" / "senselab" / "data" / "code_versions.json"
COMMAND = "uv run python scripts/record_code_versions.py"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    for flag, metavar, meaning in (
        ("--new", "NAME", "a task (<task>) or backend (<task>/<backend>) not yet recorded"),
        ("--output-unchanged", "NAME", "a declaration whose code changed but whose output did not"),
        ("--output-unchanged-from", "SOURCE", "a module or data file that alone moved declarations whose output did not"),
    ):
        parser.add_argument(flag, nargs="+", default=[], metavar=metavar, help=meaning)
    parser.add_argument("--attested-against", type=Path, metavar="BASE", help="print what changed since record BASE")
    return parser


def main(argv: list[str] | None = None, *, registry: Registry | None = None, record: Path = RECORD) -> int:
    """Update `record` from `registry` (senselab's declarations by default); return 1, writing nothing, if refused."""
    args = _parser().parse_args(argv)
    try:
        if args.attested_against is not None:
            for line in attested(read_record(args.attested_against), read_record(record)):
                print(line)
            return 0
        if registry is None:
            registry = Registry()
            register(registry)
        updated = rerecord(
            read_record(record),
            declared(registry),
            output_unchanged=args.output_unchanged,
            unchanged_from=args.output_unchanged_from,
            new=args.new,
        )
    except (Refused, FileNotFoundError) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    write_record(record, updated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
