"""Record each senselab task's and backend's version and implementation digest in ``data/code_versions.json``.

New, removed and version-bumped declarations are recorded as they are. A declaration whose implementation changed
at an unchanged version is refused unless ``--output-unchanged`` names it, which re-records it at that version.

Usage::

    uv run python scripts/record_code_versions.py [--output-unchanged NAME ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from senselab._api.packaged import register
from senselab_core.kernel.declare import Registry
from senselab_core.testing.code_versions import Refused, declared, read_record, rerecord, write_record

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "packages" / "senselab" / "src" / "senselab" / "data" / "code_versions.json"
COMMAND = "uv run python scripts/record_code_versions.py"


def main(argv: list[str] | None = None, *, registry: Registry | None = None, record: Path = RECORD) -> int:
    """Update `record` from `registry` (senselab's declarations by default); return 1, writing nothing, if refused."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-unchanged",
        nargs="+",
        default=[],
        metavar="NAME",
        help="a task (<task>) or backend (<task>/<backend>) whose code changed but whose output did not",
    )
    args = parser.parse_args(argv)
    if registry is None:
        registry = Registry()
        register(registry)
    try:
        updated = rerecord(read_record(record), declared(registry), args.output_unchanged)
    except Refused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    write_record(record, updated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
