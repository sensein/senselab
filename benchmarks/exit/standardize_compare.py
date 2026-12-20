"""Compare the output digests two or more `step-standardize.sh` CPU jobs wrote: equal for every clip on differing CPUs.

Usage::

    python benchmarks/exit/standardize_compare.py A/digests.json B/digests.json [...]

Each file is `{"libx264": {"cpu": <model>, "digests": {<clip>: <sha256>}}}`. Exit 0 and a JSON verdict line when the
files name different CPU models, hold the same clips, and every clip's digest is equal in all of them; else exit 1.
"""

import json
import sys
from pathlib import Path


def compare(documents: list[dict[str, dict[str, object]]]) -> dict[str, object]:
    """Return the verdict on `documents`: the CPU models, the clips compared and each clip that differs."""
    runs = [d["libx264"] for d in documents]
    models = [str(r["cpu"]) for r in runs]
    digests: list[dict[str, str]] = [dict(r["digests"]) for r in runs]  # type: ignore[call-overload]
    clips = sorted(set.intersection(*(set(d) for d in digests)))
    missing = sorted(set.union(*(set(d) for d in digests)) - set(clips))
    differing = [c for c in clips if len({d[c] for d in digests}) != 1]
    failed = [
        *([f"the files name one CPU model: {models}"] if len(set(models)) < len(models) else []),
        *([f"clips not in every file: {missing}"] if missing else []),
        *([f"digests differ for {differing}"] if differing else []),
        *(["no clip compared"] if not clips else []),
    ]
    return {"pass": not failed, "failed": failed, "cpu_models": models, "clips": clips, "differing": differing}


def main(argv: list[str]) -> int:
    """Read the digest files named in `argv` and print the verdict."""
    verdict = compare([json.loads(Path(p).read_text()) for p in argv])
    print(json.dumps(verdict, sort_keys=True))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
