"""Held-out parity of 2.x with 1.x: export the items, convert 1.x outputs, run 2.x, and compare them.

Subcommands, in the order a campaign runs them:
`items` (2.x env, no model) writes the held-out items, task and backend params and model pin for
`parity_reference_1x.py`;
`convert` turns that script's output files into `parity-reference@1.0`;
`run` runs a 2.x backend over the same items, under the backend params of that `items` file, and writes
`parity-outputs@3.0`; a backend the profile cannot place on this node is recorded as `not_placeable` with no outputs,
never run;
`resample-items` and `resample-run` do the same for `signal.resample` over the audio of an `audio.embeddings` items
file at `--target-rate`, the 1.x reference being `resample_audios`;
`compare` writes `parity-comparison@1.1`: a run's outputs against the 1.x reference, or alone against one request,
by each kernel type's comparison (`runtime.compare`) under the thresholds of `--config`, a run config merged over the
packaged one (`RunConfigFile.load`), whose digest the record carries. `packages/senselab/tests/parity` asserts the same.
Calibration items are refused everywhere.
"""

import argparse
import importlib.util
import itertools
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
from senselab.audio.tasks.speaker_diarization.pyannote import EXPECTED_RATE, SEGMENTATION_STEP_SAMPLES, frame_step_ns
from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.formats import (
    PARITY_COMPARISON_FORMAT,
    PARITY_OUTPUTS_FORMAT,
    PARITY_REFERENCE_FORMAT,
    FormatTag,
    Formatted,
)
from senselab_core.kernel.results import Embedding, Intervals, Transcript
from senselab_core.runtime.compare import (
    COMPARISONS,
    FLATTEN_VERSION,
    Fields,
    RunConfigFile,
    Thresholds,
    Value,
    compare_fields,
    flatten,
    frame_defaults,
    frames_of,
    index_free,
    stale_flatten,
)
from senselab_core.runtime.config import load_yaml
from senselab_worker.digest import npy_digest

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = "heldout"
SINGLE, MANY = "1", "N"
NS = 1e9
BROADBAND = ROOT / "benchmarks" / "data" / "parity_broadband.yaml"
RESAMPLE = "signal.resample"
ARRAYS = "arrays"
ARRAY_REF = "npy@1:"
RESAMPLE_BACKEND = "numpy-sinc"
REGULAR_GROUP = "regular-group@3.0"
TURN_STEP_NS = frame_step_ns(SEGMENTATION_STEP_SAMPLES, EXPECTED_RATE)
"""The frame step of 1.x's pyannote turns: its segmentation model is the SincNet the `pyannote` backend runs."""


class ParityError(ValueError):
    """A held-out rule broken, or a 1.x output file that is not one the converter reads."""


class ReferenceItem(Frozen):
    """A held-out item and the 1.x output fields, keyed as the 2.x output flattens."""

    id: NonEmptyStr
    split: NonEmptyStr
    fields: Fields


class ParityReference(Formatted):
    """The 1.x outputs of one backend's held-out items, from the `alpha` commit `alpha_sha`."""

    format: FormatTag = PARITY_REFERENCE_FORMAT
    flatten: NonEmptyStr
    task: NonEmptyStr
    backend: NonEmptyStr
    alpha_sha: NonEmptyStr
    job: NonEmptyStr
    items: tuple[ReferenceItem, ...]


class OutputItem(Frozen):
    """A held-out item and the 2.x output fields per batch shape (`1`: alone, `N`: every item in one request)."""

    id: NonEmptyStr
    split: NonEmptyStr
    batches: dict[str, Fields]


class ParityOutputs(Formatted):
    """The 2.x outputs of one backend's held-out items on one stack and device, from `model` (None: model-free).

    `not_placeable` is why the profile could not place the backend on this node, when it could not: no items were
    run and the record says nothing about parity on `device`.
    """

    format: FormatTag = PARITY_OUTPUTS_FORMAT
    flatten: NonEmptyStr
    task: NonEmptyStr
    backend: NonEmptyStr
    stack: NonEmptyStr
    device: NonEmptyStr
    model: NonEmptyStr | None
    sha: NonEmptyStr
    job: NonEmptyStr
    claims_batch_invariance: bool = False
    not_placeable: str | None = None
    items: tuple[OutputItem, ...]


class ParityComparison(Formatted):
    """One parity decision: a run's differences per item `against` the 1.x `reference` or its alone `batch`.

    `thresholds` is the canonical digest of the thresholds the decision was made under, and `frames` the frames each
    kernel type with a frames rule was judged within.
    """

    format: FormatTag = PARITY_COMPARISON_FORMAT
    task: NonEmptyStr
    backend: NonEmptyStr
    stack: NonEmptyStr
    device: NonEmptyStr
    against: NonEmptyStr
    thresholds: NonEmptyStr
    frames: dict[str, int]
    mismatches: dict[str, list[str]]

    @property
    def agree(self) -> bool:
        """Whether no item differs."""
        return not self.mismatches


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def harness() -> ModuleType:
    """Return `benchmarks/harness.py`, the owner of the suites, the adapters and the item split."""
    return sys.modules.get("benchmark_harness") or _load("benchmark_harness", ROOT / "benchmarks" / "harness.py")


def split_of(item_id: str) -> str:
    """Return `calibration` or `heldout` as the harness splits ids."""
    return str(harness().split_of(item_id))


def resolve(task: str, backend_name: str) -> tuple[Any, Any]:
    """Return (task spec, backend spec) of the packaged declarations."""
    from senselab_core.runtime.call import packaged  # noqa: PLC0415 - needs the runtime

    backend = next(b for b in packaged().registry.backends(task) if b.name == backend_name)
    return packaged().registry.spec(task), backend


def load_items(suite: Path, benchmark: str, data_cache: Path, work: Path, split: str) -> tuple[Any, list[Any]]:
    """Return (benchmark, its adapter items of `split`), the data fetched into `data_cache`, files under `work`."""
    from senselab_core.runtime.fetch import DataManifest, fetch  # noqa: PLC0415 - only a real run needs the runtime

    [bench] = [b for b in harness().Suite.load(suite).benchmarks if b.name == benchmark]
    files = (
        {}
        if bench.manifest is None
        else fetch(
            DataManifest.load(ROOT / "benchmarks" / "manifests" / f"{bench.manifest}.yaml"), cache_root=data_cache
        )
    )
    items = harness().ADAPTERS[bench.adapter]().items(files, bench.items, work, bench.max_seconds)
    return bench, [i for i in items if i.split == split]


def _wired(port: str, port_type: str, value: object) -> object:
    """Return the wire form of an item input as the call path binds it."""
    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415 - only a real run needs the runtime
    from senselab_core.runtime.audio_io import READER  # noqa: PLC0415
    from senselab_core.runtime.call import bind_input  # noqa: PLC0415

    bound = bind_input(port, port_type, value)[1]
    return wire_form(bound, READER) if isinstance(bound, Frozen) else bound


def prepare(  # noqa: PLR0913 - what picks one benchmark's items and params
    suite: Path,
    benchmark: str,
    backend_name: str,
    backend_params: Mapping[str, Any],
    data_cache: Path,
    work: Path,
    split: str,
) -> tuple[Any, Any, dict[str, dict[str, object]], dict[str, Any]]:
    """Return (benchmark, backend spec, wired inputs of the `split` items by id, call params) for one benchmark."""
    bench, items = load_items(suite, benchmark, data_cache, work, split)
    spec, backend = resolve(bench.task, backend_name)
    wired = {i.id: {p: _wired(p, spec.inputs[p], v) for p, v in i.inputs.items()} for i in items}
    params = {
        **spec.params.model_validate(bench.params).model_dump(mode="json"),
        "backend_params": backend.params.model_validate(backend_params).model_dump(mode="json"),
    }
    return bench, backend, wired, params


def unit_of_benchmark(suite: Path, benchmark: str) -> Callable[[str], str]:
    """Return the benchmark's adapter's `unit_of`: the split unit an item id belongs to."""
    [bench] = [b for b in harness().Suite.load(suite).benchmarks if b.name == benchmark]
    return harness().ADAPTERS[bench.adapter]().unit_of  # type: ignore[no-any-return]


def require_heldout(ids: Sequence[str], unit_of: Callable[[str], str]) -> None:
    """Raise ParityError if the split unit (`unit_of(id)`) of any of `ids` is not held out."""
    other = sorted(i for i in ids if split_of(unit_of(i)) != HELDOUT)
    if other:
        raise ParityError(f"parity runs on held-out items only; not held out: {other}")


def _tag(kind: type[Formatted]) -> str:
    return str(kind.model_fields["format"].default)


def _turns(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    turns = sorted((round(float(ln["start"]) * NS), round(float(ln["end"]) * NS), str(ln["speaker"])) for ln in lines)
    return {
        "turns": {
            "format": _tag(Intervals),
            "start_ns": [s for s, _, _ in turns],
            "end_ns": [max(s, e) for s, e, _ in turns],
            "label": [label for _, _, label in turns],
            "time_step_ns": TURN_STEP_NS,
        }
    }


def _transcript(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    text = " ".join(str(ln["text"]).strip() for ln in lines).strip()
    if not text:
        return {"transcript": {"format": _tag(Transcript), "segments": []}}
    segment: dict[str, Any] = {"text": text}
    logprob = lines[0].get("avg_logprob") if len(lines) == 1 else None
    if logprob is not None:
        segment["confidence"] = min(1.0, math.exp(float(logprob)))
    return {"transcript": {"format": _tag(Transcript), "segments": [segment]}}


def _embedding(vector: Sequence[Any]) -> dict[str, Any]:
    return {"embedding": {"format": _tag(Embedding), "vector": numpy.asarray(vector, dtype=float).ravel().tolist()}}


def _series(samples: Sequence[Any], rate: float) -> dict[str, Any]:
    data = numpy.asarray(samples, dtype=float).tolist()
    return {"series": {"format": REGULAR_GROUP, "data": data, "sampling_rate": rate}}


def held_groups(outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return `outputs` with each recording of one regular group replaced by that group, as a 1.x series is."""
    out: dict[str, Any] = {}
    for port, form in outputs.items():
        groups = form.get("groups") if isinstance(form, Mapping) else None
        out[port] = {**next(iter(groups.values())), "format": REGULAR_GROUP} if groups and len(groups) == 1 else form
    return out


def project(record: Mapping[str, Any]) -> Fields:
    """Return the 2.x-keyed output fields of one 1.x output record.

    A record is `{"task": ..., "lines" | "vector" | "samples" with "sampling_rate": ...}`.
    """
    task = record.get("task")
    if task == "audio.speech_to_text" and "lines" in record:
        shaped = _transcript(record["lines"])
    elif task == "audio.diarize" and "lines" in record:
        shaped = _turns(record["lines"])
    elif task == "audio.embeddings" and "vector" in record:
        shaped = _embedding(record["vector"])
    elif task == RESAMPLE and {"samples", "sampling_rate"} <= record.keys():
        shaped = _series(record["samples"], float(record["sampling_rate"]))
    else:
        raise ParityError(
            f"a 1.x output record of task {task!r} with keys {sorted(record)} is not one the converter reads"
        )
    return flatten(shaped)


def convert(  # noqa: PLR0913 - what one 1.x record directory is converted under
    directory: Path,
    *,
    task: str,
    backend: str,
    alpha_sha: str,
    job: str,
    unit_of: Callable[[str], str],
    checkout: Path,
    arrays: Path | None = None,
) -> ParityReference:
    """Read the `<id>.json` files `parity_reference_1x.py` wrote under `directory`, made by the 1.x at `checkout`.

    Raises:
        ParityError: a file holds a calibration item or a record of another task, or its `senselab` was imported
            from outside `checkout`.
    """
    records = {p.stem: json.loads(p.read_text("utf-8")) for p in sorted(directory.glob("*.json"))}
    require_heldout(list(records), unit_of)
    root = checkout.resolve() / "src"
    outside = sorted(i for i, r in records.items() if not _within(r.get("senselab_file"), root))
    if outside:
        raise ParityError(f"records whose senselab is not under the 1.x checkout's src {checkout}: {outside}")
    wrong = sorted(i for i, r in records.items() if r.get("task") != task)
    if wrong:
        raise ParityError(f"records of another task than {task!r}: {wrong}")
    held = {i: project(r) for i, r in records.items()}
    if arrays is not None:
        held = {i: externalize(f, arrays) for i, f in held.items()}
    items = tuple(ReferenceItem(id=i, split=HELDOUT, fields=f) for i, f in held.items())
    return ParityReference(
        flatten=FLATTEN_VERSION, task=task, backend=backend, alpha_sha=alpha_sha, job=job, items=items
    )


def _within(file: object, root: Path) -> bool:
    return isinstance(file, str) and Path(file).resolve().is_relative_to(root)


def load_reference(path: Path) -> ParityReference:
    """Read a 1.x reference file of the current format and flatten.

    Raises:
        ParityError: it is of another format or flatten; it names the file.
    """
    return ParityReference.model_validate(_current(path, PARITY_REFERENCE_FORMAT))


def load_outputs(path: Path) -> ParityOutputs:
    """Read a 2.x outputs file of the current format and flatten.

    Raises:
        ParityError: it is of another format or flatten; it names the file.
    """
    return ParityOutputs.model_validate(_current(path, PARITY_OUTPUTS_FORMAT))


def _current(path: Path, fmt: str) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(path.read_text("utf-8"))
    if (stale := stale_flatten(raw, fmt)) is not None:
        raise ParityError(f"{path}: {stale}; regenerate it")
    return raw


def _later_minor(tag: object, than: object) -> bool:
    """Whether the format leaf `tag` is `than` or a later minor of it: a field added since gives the outputs one."""
    (major, minor), (held, least) = (str(t).strip('"').partition(".")[::2] for t in (tag, than))
    return major == held and minor.isdigit() and least.isdigit() and int(minor) >= int(least)


def compare(expected: Mapping[str, Value], actual: Mapping[str, Value], thresholds: Thresholds) -> list[str]:
    """Return how `actual` differs from `expected` (`compare_fields`), as `<path>: <detail> (<rule>)` lines.

    Only the leaves of `actual` whose index-free path `expected` holds are compared: a field 1.x never wrote is not
    judged, nor is the later minor format it brings, and an extra segment or turn still is.
    """
    held = {index_free(p) for p in expected}
    given = {p: v for p, v in actual.items() if index_free(p) in held}
    tags = {p: v for p, v in given.items() if p.endswith(".format") and _later_minor(v, expected.get(p))}
    found = compare_fields({**expected, **tags}, given, thresholds)
    return [f"{d.path}: {d.detail} ({d.rule}{f' {d.threshold}' if d.threshold else ''})" for d in found.differences]


def require_recorded_heldout(items: Iterable[ReferenceItem | OutputItem]) -> None:
    """Raise ParityError if any of `items` records a split other than held out."""
    other = sorted(i.id for i in items if i.split != HELDOUT)
    if other:
        raise ParityError(f"parity runs on held-out items only; not held out: {other}")


def externalize(fields: Fields, directory: Path) -> Fields:
    """Return `fields` with each leaf of several values written to `directory/<digest>.npy`, named `npy@1:<digest>`."""
    stored: Fields = {}
    for path, value in fields.items():
        if isinstance(value, list) and len(value) > 1:
            array = numpy.asarray([numpy.nan if x is None else x for x in value], dtype=numpy.float64)
            digest = npy_digest("npy@1", array)
            directory.mkdir(parents=True, exist_ok=True)
            numpy.save(directory / f"{digest}.npy", array)
            stored[path] = f"{ARRAY_REF}{digest}"
        else:
            stored[path] = value
    return stored


def internalize(fields: Fields, directories: Sequence[Path]) -> Fields:
    """Return `fields` with each `npy@1:<digest>` leaf read from the first of `directories` that holds it.

    Raises:
        ParityError: a leaf's file is in none of them, or its array is not the one its digest names.
    """
    held: Fields = {}
    for path, value in fields.items():
        if not (isinstance(value, str) and value.startswith(ARRAY_REF)):
            held[path] = value
            continue
        digest = value.removeprefix(ARRAY_REF)
        found = next((d / f"{digest}.npy" for d in directories if (d / f"{digest}.npy").is_file()), None)
        if found is None:
            raise ParityError(f"{path}: no stored array {digest} under {[str(d) for d in directories]}")
        array = numpy.load(found, allow_pickle=False)
        if npy_digest("npy@1", array) != digest:
            raise ParityError(f"{found} is not the array its digest {digest} names")
        held[path] = [None if math.isnan(x) else x for x in array.tolist()]
    return held


def compare_items(
    expected: Mapping[str, Fields],
    actual: Mapping[str, Fields],
    thresholds: Thresholds,
    arrays: Sequence[Path] = (),
) -> dict[str, list[str]]:
    """Return per-item differences of the items of `expected`; an item `actual` lacks is a difference.

    Leaves held as files (`externalize`) are read from `arrays`, one item at a time.
    """
    return {
        i: found
        for i in expected
        if (
            found := compare(internalize(expected[i], arrays), internalize(actual[i], arrays), thresholds)
            if i in actual
            else ["item has no output"]
        )
    }


def compare_stacks(
    a: ParityOutputs, b: ParityOutputs, thresholds: Thresholds, arrays: Sequence[Path] = ()
) -> dict[str, list[str]]:
    """Return the differences of the alone-per-item outputs of `a` against `b`.

    Raises:
        ParityError: an item of either is not a held-out item.
    """
    require_recorded_heldout([*a.items, *b.items])
    alone = [{i.id: i.batches["1"] for i in o.items if "1" in i.batches} for o in (a, b)]
    return compare_items(alone[0], alone[1], thresholds, arrays)


def decide(
    outputs: ParityOutputs, reference: ParityReference | None, thresholds: Thresholds, arrays: Sequence[Path] = ()
) -> ParityComparison:
    """Return the parity decision on `outputs`: alone against `reference`, or with none, one request against alone.

    Raises:
        ParityError: `outputs` is a backend that was not placeable, or an item is not a held-out item.
    """
    if outputs.not_placeable is not None:
        raise ParityError(f"{outputs.backend} was not run on {outputs.device}: {outputs.not_placeable}")
    require_recorded_heldout([*outputs.items, *(reference.items if reference else ())])
    alone = {i.id: i.batches["1"] for i in outputs.items if "1" in i.batches}
    if reference is not None:
        held = {i.id: i.fields for i in reference.items}
        against, found = "reference", compare_items(held, alone, thresholds, arrays)
    else:
        together = {i.id: i.batches["N"] for i in outputs.items if "N" in i.batches}
        against, found = "batch", compare_items(alone, together, thresholds, arrays)
    return ParityComparison(
        task=outputs.task,
        backend=outputs.backend,
        stack=outputs.stack,
        device=outputs.device,
        against=against,
        thresholds=thresholds.canonical_digest(),
        frames={t: frames_of(thresholds, t) for t in frame_defaults(COMPARISONS)},
        mismatches=found,
    )


def placement_gap(task: str, model: Any, backend: Any, profile: Any) -> str | None:  # noqa: ANN401
    """Return why `profile` cannot place `backend` of `task` on `model` on this node, or None when it can.

    The same check the harness reports as "not placeable" (`placement_of`), with `profile`'s stack preference for
    `task` narrowed to the backend's stack; a placement on a different backend is a gap too.
    """
    from senselab_core.runtime.call import TaskCall, placement_of  # noqa: PLC0415 - needs the runtime
    from senselab_core.runtime.profiles import NoBackend, NoDevice  # noqa: PLC0415

    narrowed = profile.model_copy(update={"stack_preferences": {**profile.stack_preferences, task: (backend.stack,)}})
    try:
        placed = placement_of(task, TaskCall.parse_model(model), narrowed)
    except (NoDevice, NoBackend) as err:
        return " ".join(str(err).split())
    return None if placed.backend.name == backend.name else f"the profile places {task!r} on {placed.backend.name!r}"


def model_of(bench_model: str | None, backend: Any, catalogue: Any) -> Any:  # noqa: ANN401
    """Return the pinned `ModelRef` `backend` runs: the benchmark's when the backend serves it, else its own entry's."""
    from senselab_core.runtime.call import TaskCall  # noqa: PLC0415 - needs the runtime

    ref = TaskCall.parse_model(bench_model)
    if ref is not None and (not backend.models or ref.id in backend.models):
        return ref
    entry = catalogue.backend_entry(backend)
    return None if entry is None else entry.ref


def reference_path(parity_dir: Path, task: str, backend: str) -> Path:
    """Return where the 1.x reference of `backend` for `task` lives under a campaign directory."""
    return parity_dir / "reference" / task / f"{backend}.json"


def same_model_pairs(outputs: Sequence[ParityOutputs]) -> list[tuple[ParityOutputs, ParityOutputs]]:
    """Return the pairs of runs of one task and model on different stacks and one device, whatever the backends."""
    return [
        (a, b)
        for a, b in combinations(outputs, 2)
        if (a.task, a.model, a.device) == (b.task, b.model, b.device) and a.stack != b.stack
    ]


def run(  # noqa: PLR0913 - what one 2.x parity run fixes
    worker: Any,  # noqa: ANN401
    items: Mapping[str, Mapping[str, Any]],
    params: dict[str, Any],
    *,
    unit_of: Callable[[str], str],
    task: str,
    backend: str,
    stack: str,
    device: str,
    model: str | None,
    sha: str,
    job: str,
    claims_batch_invariance: bool = False,
    arrays: Path | None = None,
) -> ParityOutputs:
    """Run each held-out item alone and all in one request; an item the worker fails on has no output.

    With `arrays`, each output leaf of more than one value is written there as a file (`externalize`).

    Raises:
        ParityError: `items` holds a calibration item.
    """
    require_heldout(list(items), unit_of)
    seen: dict[str, dict[str, Fields]] = {i: {} for i in items}
    for batch, groups in ((SINGLE, [[i] for i in items]), (MANY, [list(items)])):
        for group in groups:
            for result in worker.run([{"id": i, "inputs": items[i]} for i in group], params):
                if "outputs" in result:
                    fields = flatten(held_groups(result["outputs"]))
                    seen[result["id"]][batch] = fields if arrays is None else externalize(fields, arrays)
    return ParityOutputs(
        flatten=FLATTEN_VERSION,
        task=task,
        backend=backend,
        stack=stack,
        device=device,
        model=model,
        sha=sha,
        job=job,
        claims_batch_invariance=claims_batch_invariance,
        items=tuple(OutputItem(id=i, split=HELDOUT, batches=b) for i, b in seen.items() if b),
    )


def recorded_backend_params(document: Mapping[str, Any], benchmark: str, backend: str) -> Any:  # noqa: ANN401
    """Return the backend params an `items` document records, for a run of `backend` on `benchmark`.

    Raises:
        ParityError: the document is of another benchmark or backend.
    """
    for key, value in (("benchmark", benchmark), ("backend", backend)):
        if document.get(key) != value:
            raise ParityError(f"the items file is of {key} {document.get(key)!r}; this run is of {value!r}")
    return document["backend_params"]


def require_recorded_items(document: Mapping[str, Any], ids: Sequence[str]) -> None:
    """Raise ParityError unless the `items` document holds exactly the items `ids`."""
    if sorted(document["items"]) != sorted(ids):
        raise ParityError(f"the items file holds {sorted(document['items'])}; this run holds {sorted(ids)}")


def _items_cli(args: argparse.Namespace) -> None:
    """Write the held-out items (inputs as strings), the task and backend params, and the pin of `args.backend`."""
    from senselab_core.runtime.call import packaged  # noqa: PLC0415 - only a real export needs the runtime

    bench, items = load_items(args.suite, args.benchmark, args.data_cache, args.work, HELDOUT)
    spec, backend = resolve(bench.task, args.backend)
    entry = packaged().catalogue.backend_entry(backend)
    document = {
        "benchmark": bench.name,
        "backend": args.backend,
        "task": bench.task,
        "params": spec.params.model_validate(bench.params).model_dump(mode="json"),
        "backend_params": backend.params.model_validate(args.backend_params).model_dump(mode="json"),
        "model": None if entry is None else {"id": entry.id, "revision": entry.revision},
        "items": {i.id: {k: str(v) for k, v in i.inputs.items()} for i in items},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True), "utf-8")


def _convert_cli(args: argparse.Namespace) -> None:
    reference = convert(
        args.records,
        task=args.task,
        backend=args.backend,
        alpha_sha=args.alpha_sha,
        job=args.job,
        unit_of=unit_of_benchmark(args.suite, args.benchmark),
        checkout=args.checkout_1x,
        arrays=reference_path(args.parity_dir, args.task, args.backend).parent / ARRAYS,
    )
    out = reference_path(args.parity_dir, args.task, args.backend)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(reference.model_dump_json(indent=1), "utf-8")


def resample_items(embeddings: Mapping[str, Any], target_rate: int) -> dict[str, Any]:
    """Return the `items` document of `signal.resample` at `target_rate` over the audio of an `audio.embeddings` one."""
    return {
        "benchmark": embeddings["benchmark"],
        "backend": RESAMPLE_BACKEND,
        "task": RESAMPLE,
        "params": {"target_rate": target_rate},
        "backend_params": {},
        "model": None,
        "items": {i: {"audio": spec["audio"]} for i, spec in embeddings["items"].items()},
    }


def derive_sources(
    items: Mapping[str, Mapping[str, str]], source_rate: int, directory: Path
) -> dict[str, dict[str, str]]:
    """Return `items` with each audio at `source_rate`: a file of another rate becomes a float WAV in `directory`."""
    import soundfile  # noqa: PLC0415 - only a real run needs the audio stack
    from senselab.signal.tasks.resample import resample_array  # noqa: PLC0415

    directory.mkdir(parents=True, exist_ok=True)
    derived = {}
    for item_id, spec in items.items():
        samples, rate = soundfile.read(spec["audio"], dtype="float64", always_2d=True)
        if rate == source_rate:
            derived[item_id] = {"audio": spec["audio"]}
            continue
        path = directory / f"{item_id}.wav"
        soundfile.write(path, resample_array(samples.T, int(rate), source_rate).T, source_rate, subtype="FLOAT")
        derived[item_id] = {"audio": str(path)}
    return derived


def broadband_items(source_rate: int, directory: Path) -> dict[str, dict[str, str]]:
    """Return held-out items of seeded noise and a chirp to the Nyquist frequency, written at `source_rate`."""
    from senselab_core.testing import synth  # noqa: PLC0415 - only a real run needs the audio stack

    design = load_yaml(BROADBAND, "parity_broadband.yaml")
    unit = next(u for u in (f"{design['unit_prefix']}{k}" for k in itertools.count()) if split_of(u) == HELDOUT)
    seconds = float(design["duration_s"])
    clips = {
        "noise": synth.noise(duration_s=seconds, sampling_rate=source_rate, seed=int(design["seed"])),
        "chirp": synth.chirp(
            float(design["chirp_start_hz"]),
            float(design["chirp_stop_fraction"]) * source_rate / 2,
            duration_s=seconds,
            sampling_rate=source_rate,
        ),
    }
    directory.mkdir(parents=True, exist_ok=True)
    return {
        f"{unit}-{kind}-{source_rate}": {
            "audio": str(synth.write_wav(audio, directory / f"{unit}-{kind}-{source_rate}.wav"))
        }
        for kind, audio in clips.items()
    }


def _resample_items_cli(args: argparse.Namespace) -> None:
    document = resample_items(json.loads(args.items.read_text("utf-8")), args.target_rate)
    if args.source_rate is not None:
        if args.audio_dir is None:
            raise ParityError("--source-rate needs --audio-dir")
        derived = derive_sources(document["items"], args.source_rate, args.audio_dir)
        if derived != document["items"]:
            derived |= broadband_items(args.source_rate, args.audio_dir)
        document["items"] = derived
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True), "utf-8")


def _resample_prepared(document: Mapping[str, Any]) -> tuple[Any, dict[str, dict[str, object]], dict[str, Any]]:
    """Return (backend spec, wired `series` inputs by id, call params) of a `resample-items` document."""
    spec, backend = resolve(RESAMPLE, document["backend"])
    wired = {i: {"series": _wired("series", spec.inputs["series"], f["audio"])} for i, f in document["items"].items()}
    params = {
        **spec.params.model_validate(document["params"]).model_dump(mode="json"),
        "backend_params": backend.params.model_validate(document["backend_params"]).model_dump(mode="json"),
    }
    return backend, wired, params


def _resample_run_cli(args: argparse.Namespace) -> None:
    document = json.loads(args.items.read_text("utf-8"))
    if document["task"] != RESAMPLE:
        raise ParityError(f"the items file is of task {document['task']!r}; this run is of {RESAMPLE!r}")
    backend, wired, params = _resample_prepared(document)
    _execute(args, RESAMPLE, backend, wired, params, document["backend_params"], None, document["benchmark"])


def _run_cli(args: argparse.Namespace) -> None:
    document = json.loads(args.items.read_text("utf-8"))
    tuning = recorded_backend_params(document, args.benchmark, args.backend)
    bench, backend, wired, params = prepare(
        args.suite, args.benchmark, args.backend, tuning, args.data_cache, args.work, HELDOUT
    )
    require_recorded_items(document, list(wired))
    _execute(args, bench.task, backend, wired, params, tuning, bench.model, args.benchmark)


def _execute(  # noqa: PLR0913 - what one 2.x parity run over prepared items fixes
    args: argparse.Namespace,
    task: str,
    backend: Any,  # noqa: ANN401
    wired: Mapping[str, Mapping[str, Any]],
    params: dict[str, Any],
    tuning: Mapping[str, Any],
    bench_model: str | None,
    benchmark: str,
) -> None:
    """Run `backend` of `task` over `wired` under `args.execution` and write its `parity-outputs@3.0` to `args.out`."""
    from senselab_core.runtime.call import packaged  # noqa: PLC0415 - only a real run needs the runtime
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415

    profile = ExecutionProfile.load(args.execution)
    workers = RealWorkers(profile)
    stack = backend.stack + "".join(f" {k}={v}" for k, v in sorted(tuning.items()))
    ref = model_of(bench_model, backend, packaged().catalogue)
    model = None if ref is None else str(ref)
    gap = placement_gap(task, ref, backend, profile)
    try:
        if gap is not None:
            outputs = ParityOutputs(
                flatten=FLATTEN_VERSION,
                task=task,
                backend=backend.name,
                stack=stack,
                device=workers.device,
                model=model,
                sha=args.sha,
                job=args.job,
                not_placeable=gap,
                items=(),
            )
        else:
            outputs = run(
                workers(task, backend.name),
                wired,
                params,
                task=task,
                backend=backend.name,
                stack=stack,
                device=workers.device,
                model=model,
                sha=args.sha,
                job=args.job,
                claims_batch_invariance=args.claim_batch_invariance,
                unit_of=unit_of_benchmark(args.suite, benchmark),
                arrays=args.out.parent / ARRAYS,
            )
    finally:
        workers.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(outputs.model_dump_json(indent=1), "utf-8")


def _compare_cli(args: argparse.Namespace) -> None:
    reference = None if args.reference is None else load_reference(args.reference)
    stores = [args.outputs.parent / ARRAYS] + ([] if args.reference is None else [args.reference.parent / ARRAYS])
    decision = decide(load_outputs(args.outputs), reference, RunConfigFile.load(args.config).thresholds, stores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(decision.model_dump_json(indent=1), "utf-8")


def _add_resample_commands(sub: Any) -> None:  # noqa: ANN401 - argparse's private subparsers type
    ri = sub.add_parser("resample-items")
    ri.add_argument("items", type=Path, help="the `audio.embeddings` items file whose audio is resampled")
    ri.add_argument("--target-rate", type=int, required=True)
    ri.add_argument(
        "--source-rate", type=int, help="the rate the items are resampled from; files of another rate are derived"
    )
    ri.add_argument("--audio-dir", type=Path, help="where derived files are written; required with --source-rate")
    ri.add_argument("--out", type=Path, required=True)
    ri.set_defaults(func=_resample_items_cli)
    rr = sub.add_parser("resample-run")
    rr.add_argument("items", type=Path, help="the `resample-items` file; its benchmark, backend and rate are the run's")
    rr.add_argument("--suite", type=Path, default=ROOT / "benchmarks" / "suites" / "smoke.yaml")
    rr.add_argument("--out", type=Path, required=True)
    rr.add_argument("--execution", required=True, help="a packaged execution profile, or a profile file")
    rr.add_argument("--claim-batch-invariance", action="store_true")
    rr.add_argument("--sha", required=True)
    rr.add_argument("--job", required=True)
    rr.set_defaults(func=_resample_run_cli)


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: `items`, `convert`, `run`, `compare`."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--suite", type=Path, default=ROOT / "benchmarks" / "suites" / "smoke.yaml")
        p.add_argument("--benchmark", required=True)
        p.add_argument("--backend", required=True)
        p.add_argument("--data-cache", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)

    i = sub.add_parser("items")
    common(i)
    i.add_argument("--backend-params", type=json.loads, default={})
    i.set_defaults(func=_items_cli)
    c = sub.add_parser("convert")
    c.add_argument("records", type=Path)
    c.add_argument("--suite", type=Path, default=ROOT / "benchmarks" / "suites" / "smoke.yaml")
    c.add_argument("--benchmark", required=True)
    c.add_argument("--task", required=True)
    c.add_argument("--backend", required=True)
    c.add_argument("--checkout-1x", type=Path, required=True, help="the 1.x checkout the records' `senselab` is under")
    c.add_argument("--alpha-sha", required=True)
    c.add_argument("--job", required=True)
    c.add_argument(
        "--parity-dir", type=Path, required=True, help="the campaign directory; writes reference/<task>/<backend>.json"
    )
    c.set_defaults(func=_convert_cli)
    r = sub.add_parser("run")
    common(r)
    r.add_argument("--execution", required=True, help="a packaged execution profile, or a profile file")
    r.add_argument("--items", type=Path, required=True, help="the `items` file; its backend params are the run's")
    r.add_argument("--claim-batch-invariance", action="store_true")
    r.add_argument("--sha", required=True)
    r.add_argument("--job", required=True)
    r.set_defaults(func=_run_cli)
    _add_resample_commands(sub)
    m = sub.add_parser("compare")
    m.add_argument("outputs", type=Path)
    m.add_argument("--reference", type=Path)
    m.add_argument("--config", type=Path, help="a run config YAML whose thresholds are merged over the packaged ones")
    m.add_argument("--out", type=Path, required=True)
    m.set_defaults(func=_compare_cli)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
