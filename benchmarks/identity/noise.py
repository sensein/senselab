"""Task 4b-3 Step 0: whether shipped backends' outputs differ across hardware, and whether `close` absorbs it.

`noise.py produce --work DIR --profile P --out FILE [--devices cpu]` runs every shipped backend on the fixtures of
`noise.yaml` on this host and writes, per output port, its wire form and its `bytes` and `close` identities, and the
`close` digests of a seeded set of values (`stored`). `noise.py table A B` reads two such files, one per hardware class,
and prints per kernel type whether outputs differ under `bytes`, the largest difference per field against its
tolerance, and the fraction equal under `close` (the share reuse gets); a type over its tolerance is marked `FLAG`.
The last row compares the `stored` digests.
"""

import argparse
import functools
import hashlib
import json
import platform
import random
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import content_identity, input_identity, source_identity
from senselab_core.kernel.identity import (
    RELATIVE_FLOOR,
    TIME_STEP_FIELD,
    Grid,
    IdentityPolicy,
    bucket_edge,
    buckets,
    index_free,
)
from senselab_core.kernel.wire import WIRE_FORMATS, type_tag, wire_form
from senselab_core.runtime.call import RunConfig, TaskCall, packaged
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.identity_policies import identity_policy
from senselab_core.runtime.licenses import ALL, LicensePolicy
from senselab_core.runtime.profiles import ExecutionProfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "benchmarks" / "scale")]
import bids_tree  # noqa: E402 - beside the scale ladder

CONFIG = HERE / "noise.yaml"
CONFIG_FORMAT = "identity-noise@1.0"
OUTPUTS_FORMAT = "identity-noise-outputs@1.0"
ARRAY = "__array__"
"""The key of an encoded array: its values as a list, beside `dtype` and `shape`."""


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    """Return the noise config at `path`.

    Raises:
        ValueError: the file is not of `CONFIG_FORMAT`.
    """
    raw: dict[str, Any] = load_yaml(path.read_text("utf-8"), str(path))
    if raw.get("format") != CONFIG_FORMAT:
        raise ValueError(f"{path} is not {CONFIG_FORMAT}")
    return raw


def encode(node: object) -> object:
    """Return a wire form as JSON: each array as `{__array__: values, dtype, shape}`."""
    if isinstance(node, numpy.ndarray):
        return {ARRAY: node.reshape(-1).tolist(), "dtype": node.dtype.str, "shape": list(node.shape)}
    if isinstance(node, Mapping):
        return {str(k): encode(v) for k, v in node.items()}
    if isinstance(node, list | tuple):
        return [encode(v) for v in node]
    return node.item() if isinstance(node, numpy.generic) else node


def decode(node: object) -> object:
    """Return the wire form `encode` gave."""
    if isinstance(node, Mapping) and ARRAY in node:
        return numpy.asarray(node[ARRAY], dtype=numpy.dtype(node["dtype"])).reshape(node["shape"])
    if isinstance(node, Mapping):
        return {k: decode(v) for k, v in node.items()}
    if isinstance(node, list):
        return [decode(v) for v in node]
    return node


def _type_of(tag: str) -> type[Frozen]:
    return next(cls for cls in WIRE_FORMATS.values() if type_tag(cls) == tag)


def _samples(name: str) -> list[Frozen]:
    from senselab_core.testing.values import samples_of  # noqa: PLC0415 - fixtures of the metric tasks only

    return list(samples_of(next(c for c in WIRE_FORMATS.values() if c.__name__ == name)))


def fixtures(task: str, config: Mapping[str, Any], wavs: Sequence[Path]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield each fixture of `task` as (id, inputs): an utterance, a text, or a pair of kernel samples."""
    spec = packaged().registry.spec(task)
    kinds = sorted(set(spec.inputs.values()))
    if kinds in (["Audio"], ["RegularSeries"]):
        for wav in wavs:
            yield wav.stem, {port: wav for port in spec.inputs}
    elif kinds == ["Text"]:
        for i, text in enumerate(config["texts"]):
            yield f"text-{i}", {port: text for port in spec.inputs}
    else:
        [kind] = kinds
        held = _samples(kind) if kind != "RegularSeries" else []
        if set(spec.inputs) == {"reference", "hypothesis"}:
            for i, (a, b) in enumerate(zip(held, held[1:] + held[:1], strict=True)):
                yield f"{kind}-{i}", {"reference": a, "hypothesis": b}
        else:
            for i, value in enumerate(held):
                yield f"{kind}-{i}", dict.fromkeys(spec.inputs, value)


def _params(task: str, config: Mapping[str, Any]) -> dict[str, Any]:
    return {"target_rate": int(config["target_rate"])} if task == "signal.resample" else {}


def run_backends(
    profile_src: str, config: Mapping[str, Any], wavs: Sequence[Path], devices: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """Return one record per output port of every fixture of every shipped backend, or the backend's failure.

    `devices` restricts the profile's devices; none keeps them.
    """
    close = identity_policy("close")
    registry = packaged().registry
    accepting = RunConfig(licenses=LicensePolicy(accept=frozenset({ALL})))
    records: list[dict[str, Any]] = []
    for task in sorted(t.name for t in registry.tasks()):
        for backend in registry.backends(task):
            override: dict[str, Any] = {"stack_preferences": {task: [backend.stack]}}
            profile = ExecutionProfile.load(profile_src, override | ({"devices": list(devices)} if devices else {}))
            where = {"task": task, "backend": backend.name}
            for fixture, inputs in fixtures(task, config, wavs):
                given = TaskCall.model_validate({"task": task, "inputs": inputs, "params": _params(task, config)})
                try:
                    result = call(given, config=accepting, profile=profile)
                except Exception as error:  # noqa: BLE001 - recorded per backend and fixture
                    records.append({**where, "fixture": fixture, "error": f"{type(error).__name__}: {error}"})
                    continue
                for port, value in sorted(result.outputs.items()):
                    if not isinstance(value, Frozen) or type_tag(type(value)) is None:
                        continue
                    records.append(
                        {
                            **where,
                            "fixture": fixture,
                            "port": port,
                            "device": result.placement.device,
                            "type": type_tag(type(value)),
                            "bytes": input_identity(value),
                            "close": content_identity(value, close).identity,
                            "form": encode(wire_form(value)),
                        }
                    )
    return records


def edge_values(grid: Grid, seed: int, count: int, decades: float) -> numpy.ndarray:
    """Return the floats either side of `count` seeded bucket edges of `grid`, a value at each edge's either side.

    The edges lie in the linear region and, for a grid with a `relative`, up to `decades` decades above its seam.
    """
    rng = random.Random(seed)
    seam = grid.step / (grid.relative or RELATIVE_FLOOR)
    top = seam * 10**decades if grid.relative else seam
    near = [rng.uniform(0, seam) if i % 2 else seam * (top / seam) ** rng.random() for i in range(count)]
    return numpy.array([v for x in near for v in bucket_edge(grid, x)])


def cpu_features() -> dict[str, Any]:
    """Return this host's machine and the CPU features numpy dispatches on."""
    from numpy._core._multiarray_umath import __cpu_features__  # noqa: PLC0415 - numpy's dispatch table

    return {"machine": platform.machine(), "features": sorted(k for k, on in __cpu_features__.items() if on)}


def stored_digests(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the `close` digest of each seeded value set: per grid its edge values' buckets, per type its samples.

    A frame grid's buckets are integer division at the value's own step, so its edges are left to the samples; a
    file-backed sample is left out, as its bytes are written on each host afresh.
    """
    close = identity_policy("close")
    found: dict[str, str] = {}
    for tag, hasher in sorted(close.types.items()):
        for field, grid in sorted(hasher.precision.items()):
            if not isinstance(grid, Grid):
                continue
            held = edge_values(grid, int(config["seed"]), int(config["edges_per_grid"]), float(config["decades"]))
            found[f"{tag}:{field}"] = hashlib.sha256(buckets(held, grid).astype("<i8").tobytes()).hexdigest()
        for i, value in enumerate(_samples(_type_of(tag).__name__)):
            if source_identity(value) is None:
                found[f"{tag}:sample-{i}"] = content_identity(value, close).identity
    return found


def produce(work: Path, profile_src: str, out: Path, config: Mapping[str, Any], devices: Sequence[str] = ()) -> None:
    """Write this host's records and stored digests to `out`."""
    manifest = ROOT / "benchmarks" / "manifests" / f"{config['manifest']}.yaml"
    tree = bids_tree.from_librispeech(work / "data" / "librispeech", manifest, int(config["items"]))
    wavs = sorted(tree.rglob("*.flac")) + sorted(tree.rglob("*.wav"))
    document = {
        "format": OUTPUTS_FORMAT,
        "profile": ExecutionProfile.load(profile_src).name,
        "cpu": cpu_features(),
        "records": run_backends(profile_src, config, wavs, devices),
        "stored": stored_digests(config),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")


def _leaves(node: object, path: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, node


@functools.cache
def _tolerances() -> IdentityPolicy:
    """Return the policy whose precision of every type is its comparison tolerances, `close` or not."""
    types = {
        t: {"canonical": "quantised"} for t, c in COMPARISONS.items() if any(r.kind == "close" for _, r in c.fields)
    }
    document = {"identity": {"policy": "tolerances", "policies": {"tolerances": types}}}
    return RunConfig(config=RunConfigFile.load(document)).identity_policy


def differences(left: object, right: object, tag: str) -> tuple[dict[str, float], bool, bool]:
    """Return the largest difference per numeric field, whether any exceeds its comparison tolerance, and structure.

    The structure differs when the leaves' paths, a non-numeric leaf or an array's shape differ. A frame tolerance is
    taken at the left value's `time_step_ns`.
    """
    hasher = _tolerances().hasher(tag)
    left_form = decode(left)
    step = left_form.get(TIME_STEP_FIELD) if isinstance(left_form, Mapping) else None
    a, b = dict(_leaves(left_form)), dict(_leaves(decode(right)))
    largest: dict[str, float] = defaultdict(float)
    exceeds, structure = False, set(a) != set(b)
    for path in sorted(set(a) & set(b)):
        x, y = numpy.asarray(a[path]), numpy.asarray(b[path])
        if x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf" or x.shape != y.shape:
            structure = structure or not numpy.array_equal(x, y)
            continue
        gap = numpy.abs(x.astype(numpy.float64) - y.astype(numpy.float64))
        field = index_free(path)
        largest[field] = max(largest[field], float(gap.max(initial=0.0)))
        grid = hasher.grid(path, step)
        if grid is not None:
            exceeds = exceeds or bool((gap > grid.step + grid.relative * numpy.abs(y)).any())
        elif gap.any():
            exceeds = True
    return dict(largest), exceeds, structure


def table(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    """Return the markdown table of two hosts' outputs, one row per kernel type, then the failures and stored row."""
    key = ("task", "backend", "fixture", "port")
    held = {tuple(r[k] for k in key): r for r in right["records"] if "error" not in r}
    rows: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "bytes": 0, "close": 0, "fields": {}, "flag": False})
    for record in (r for r in left["records"] if "error" not in r):
        other = held.get(tuple(record[k] for k in key))
        if other is None:
            continue
        row = rows[record["type"]]
        largest, exceeds, structure = differences(record["form"], other["form"], record["type"])
        row["n"] += 1
        row["bytes"] += record["bytes"] != other["bytes"]
        row["close"] += record["close"] == other["close"]
        row["flag"] = row["flag"] or exceeds or structure
        row["structure"] = row.get("structure", False) or structure
        for field, gap in largest.items():
            row["fields"][field] = max(row["fields"].get(field, 0.0), gap)
    lines = [
        "| type | outputs | differ under bytes | close digest share (reuse) | largest difference per field | flag |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for tag, row in sorted(rows.items()):
        fields = ", ".join(f"{f}: {g:.3g}" for f, g in sorted(row["fields"].items()) if g) or "none"
        fields += "; structure differs" if row.get("structure") else ""
        flag = "FLAG" if row["flag"] else ""
        lines.append(f"| {tag} | {row['n']} | {row['bytes']} | {row['close'] / row['n']:.3f} | {fields} | {flag} |")
    failed = sorted(
        {
            (r["task"], r["backend"], side, r["error"].split(":")[0])
            for side, doc in (("A", left), ("B", right))
            for r in doc["records"]
            if "error" in r
        }
    )
    lines += [f"| {task} / {backend} failed on {side} | {why} | | | | |" for task, backend, side, why in failed]
    keys = sorted(set(left["stored"]) | set(right["stored"]))
    same = sum(left["stored"].get(k) == right["stored"].get(k) for k in keys)
    share = f"{same / len(keys):.3f}" if keys else "none"
    flag = "" if keys and same == len(keys) else "FLAG"
    lines.append(f"| stored bytes, close digests (relative region included) | {len(keys)} | | {share} | | {flag} |")
    lines.append(
        "FLAG marks a type over its comparison tolerance. A time shifted by one frame is within tolerance for"
        " comparison but a miss for reuse, never a wrong hit."
    )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("produce")
    made.add_argument("--work", type=Path, required=True)
    made.add_argument("--profile", required=True)
    made.add_argument("--out", type=Path, required=True)
    made.add_argument("--config", type=Path, default=CONFIG)
    made.add_argument("--devices", default="", help="comma-separated devices the profile is restricted to")
    read = commands.add_parser("table")
    read.add_argument("left", type=Path)
    read.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    if args.command == "produce":
        devices = [d for d in args.devices.split(",") if d]
        produce(args.work, args.profile, args.out, load_config(args.config), devices)
        return 0
    left, right = (json.loads(p.read_text("utf-8")) for p in (args.left, args.right))
    for side, doc, path in (("A", left, args.left), ("B", right, args.right)):
        cpu = doc.get("cpu", {})
        print(f"{side}: {doc['profile']} ({path}); {cpu.get('machine')}: {' '.join(cpu.get('features', []))}")
    print("\n".join(table(left, right)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
