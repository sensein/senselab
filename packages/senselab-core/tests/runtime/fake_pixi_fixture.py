"""A stand-in `pixi`: run as `python fake_pixi_fixture.py <pixi args>`; builds no real env, downloads nothing.

`install --locked --manifest-path M` makes the prefix `.pixi/envs/default` beside `M`: an interpreter, a site-packages
directory and a `conda-meta/<name>-<version>-<build>.json` per package of the lock beside `M`. `FAKE_PIXI_LOG` appends
each call's argv as a JSON line; `FAKE_PIXI_FAIL` makes `install` fail.
"""

import json
import os
import re
import sys
from pathlib import Path


def _install(args: list[str]) -> int:
    if os.environ.get("FAKE_PIXI_FAIL"):
        sys.stderr.write("error: the lock file is not up to date with the manifest\n")
        return 1
    manifest = Path(args[args.index("--manifest-path") + 1])
    prefix = manifest.parent / ".pixi" / "envs" / "default"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").symlink_to(sys.executable)
    (prefix / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
    (prefix / "lib" / "python3").symlink_to("python3.12")
    (prefix / "conda-meta").mkdir()
    for url in re.findall(r"- conda: (\S+)", (manifest.parent / "pixi.lock").read_text()):
        (prefix / "conda-meta" / (Path(url).name.removesuffix(".conda") + ".json")).write_text("{}")
    return 0


def main(args: list[str]) -> int:
    """Act as `pixi <args>` for the commands the env builder runs."""
    log = os.environ.get("FAKE_PIXI_LOG")
    if log:
        with open(log, "a") as out:
            out.write(json.dumps(args) + "\n")
    if args[:1] == ["install"]:
        return _install(args)
    sys.stderr.write(f"fake pixi: unsupported {args}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
