"""Pitch-tracker benchmark against laryngograph reference pitch (PTDB-TUG, Keele).

Usage (from this directory's environment, built from requirements.txt)::

    python bench.py tasks TIER                                  # the (tracker, device) pairs of a job tier
    python bench.py run --dataset D --tracker T --device X --data-root R --out RUNS [--shard I --shards N]
    python bench.py lx --dataset D --data-root R --out RUNS     # Praat on the laryngograph: locates the reference
    python bench.py selfcheck --tracker T --device X --out RUNS # frame-time lag on a synthetic glide
    python bench.py aggregate --data-root R --runs RUNS --out RESULTS

TIER is `cpu-light` (Praat, pYIN), `cpu-neural` (neural trackers on CPU), `gpu` (neural trackers on CUDA) or
`fcpe-study` (FCPE on CPU, for fcpe_study.py).
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corpora  # noqa: E402
import metrics  # noqa: E402
import trackers  # noqa: E402

SETTINGS = yaml.safe_load((HERE / "settings.yaml").read_text())
TIERS = {
    "cpu-light": [(n, "cpu") for n, s in trackers.TRACKERS.items() if s.devices == ("cpu",) and n != "swiftf0"],
    "cpu-neural": [(n, "cpu") for n, s in trackers.TRACKERS.items() if "cuda" in s.devices or n == "swiftf0"],
    "gpu": [(n, "cuda") for n, s in trackers.TRACKERS.items() if "cuda" in s.devices],
    "fcpe-study": [("fcpe", "cpu")],
}


def _resample(samples: numpy.ndarray, rate: int) -> numpy.ndarray:
    import soxr

    target = int(SETTINGS["audio"]["rate_hz"])
    if rate == target:
        return samples.astype(numpy.float32)
    return soxr.resample(samples, rate, target, quality="VHQ").astype(numpy.float32)


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _device_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "machine": platform.machine()}
    if device == "cuda":
        import torch

        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    return info


def _shard(items: list[corpora.Item], shard: int, shards: int) -> list[corpora.Item]:
    speakers = sorted({i.speaker for i in items})
    mine = set(speakers[shard::shards])
    return [i for i in items if i.speaker in mine]


def _gpu_peak(device: str) -> int | None:
    if device != "cuda":
        return None
    import torch

    return int(torch.cuda.max_memory_allocated())


def cmd_run(args: argparse.Namespace) -> None:
    """Run one tracker over one dataset shard; write its tracks and its timing."""
    items = _shard(corpora.items(args.dataset, Path(args.data_root)), args.shard, args.shards)
    if args.per_speaker:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for item in items:
            if seen[item.speaker] < args.per_speaker:
                kept.append(item)
                seen[item.speaker] += 1
        items = kept
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out) / args.dataset / f"{args.tracker}-{args.device}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    track, versions = trackers.build(args.tracker, args.device, SETTINGS)
    build_s = time.perf_counter() - started
    warm = _resample(*items[0].read_audio())[: int(SETTINGS["audio"]["rate_hz"])]
    track(warm)
    arrays: dict[str, numpy.ndarray] = {}
    seconds = audio_s = 0.0
    failures: dict[str, str] = {}
    for item in items:
        samples = _resample(*item.read_audio())
        audio_s += samples.size / SETTINGS["audio"]["rate_hz"]
        t0 = time.perf_counter()
        try:
            result = track(samples)
        except Exception as error:  # noqa: BLE001 - a failing recording is recorded and scored as unvoiced
            failures[item.key] = f"{type(error).__name__}: {error}"
            continue
        seconds += time.perf_counter() - t0
        for field in ("times", "f0", "voiced", "confidence"):
            arrays[f"{item.key}|{field}"] = numpy.asarray(getattr(result, field))
    numpy.savez_compressed(out / f"tracks-{args.shard}.npz", **arrays)
    meta = {
        "dataset": args.dataset,
        "tracker": args.tracker,
        "device": args.device,
        "shard": [args.shard, args.shards],
        "recordings": len(items),
        "keys": [i.key for i in items],
        "failures": failures,
        "audio_s": audio_s,
        "track_s": seconds,
        "build_s": build_s,
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_gpu_bytes": _gpu_peak(args.device),
        "versions": versions,
        "licence": trackers.TRACKERS[args.tracker].licence,
        "host": _device_info(args.device),
    }
    (out / f"meta-{args.shard}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("dataset", "tracker", "device", "recordings", "audio_s", "track_s")}))


def cmd_lx(args: argparse.Namespace) -> None:
    """Track the laryngograph channel of every recording (Praat ac), to locate the reference frame times."""
    out = Path(args.out) / args.dataset / "lx"
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    items = corpora.items(args.dataset, Path(args.data_root))
    for item in items[: args.limit or None]:
        samples, rate = item.read_lx()
        result = trackers.lx_track(samples, rate, SETTINGS)
        arrays[f"{item.key}|times"], arrays[f"{item.key}|f0"] = result.times, result.f0
    numpy.savez_compressed(out / "tracks.npz", **arrays)
    print(json.dumps({"dataset": args.dataset, "lx_recordings": len(arrays) // 2}))


def glide(rate: int, seconds: float, low: float, high: float) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """An exponential glide from `low` to `high` and back, as a 12-harmonic sawtooth-like voice: samples, times, f0."""
    t = numpy.arange(int(rate * seconds)) / rate
    f0 = low * (high / low) ** (1 - numpy.abs(2 * t / seconds - 1))
    phase = 2 * numpy.pi * numpy.cumsum(f0) / rate
    harmonics = numpy.arange(1, 13)
    samples = (numpy.sin(numpy.outer(phase, harmonics)) / harmonics).sum(axis=1)
    return (0.3 * samples / numpy.abs(samples).max()).astype(numpy.float32), t, f0


def cmd_selfcheck(args: argparse.Namespace) -> None:
    """Measure a tracker's frame-time lag on a synthetic glide: the shift minimising its median cents error."""
    rate = int(SETTINGS["audio"]["rate_hz"])
    samples, t, truth = glide(rate, 2.0, 100.0, 400.0)
    track, _ = trackers.build(args.tracker, args.device, SETTINGS)
    result = track(samples)
    at = numpy.arange(0.1, 1.9, SETTINGS["audio"]["hop_s"])
    scores = {}
    for shift in numpy.round(numpy.arange(-0.03, 0.0305, 0.001), 6):
        est = metrics.align(result.times + shift, result.f0, result.voiced, result.confidence, at)
        ref = numpy.interp(at, t, truth)
        cents = numpy.abs(1200 * numpy.log2(est.f0[est.voiced] / ref[est.voiced]))
        scores[float(shift)] = float(numpy.median(cents)) if cents.size else numpy.inf
    lag = min(scores, key=lambda s: scores[s])
    record = {"tracker": args.tracker, "device": args.device, "lag_s": -lag, "median_cents_at_lag": scores[lag]}
    record["median_cents_unshifted"] = scores[0.0]
    out = Path(args.out) / "selfcheck"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tracker}-{args.device}.json").write_text(json.dumps(record))
    print(json.dumps(record))


def _load_tracks(path: Path) -> dict[str, dict[str, numpy.ndarray]]:
    tracks: dict[str, dict[str, numpy.ndarray]] = defaultdict(dict)
    for npz in sorted(path.glob("tracks*.npz")):
        with numpy.load(npz) as data:
            for name in data.files:
                key, field = name.split("|")
                tracks[key][field] = data[name]
    return tracks


def _offset(dataset: str, items: list[corpora.Item], runs: Path) -> tuple[float, dict[float, float]]:
    lx = _load_tracks(runs / dataset / "lx")
    pairs = [(i.ref_f0, i.ref_times, lx[i.key]["times"], lx[i.key]["f0"]) for i in items if i.key in lx]
    return metrics.best_offset(pairs, SETTINGS) if pairs else (0.0, {})


def _per_speaker(
    items: list[corpora.Item], tracks: Mapping[str, Mapping[str, numpy.ndarray]], offset: float, threshold: float | None
) -> dict[str, dict[str, float]]:
    """Summed counts per speaker; a recording without a track (a failure) is scored as all unvoiced."""
    totals: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(metrics.COUNTS, 0.0))
    for item in items:
        at = item.ref_times + offset
        t = tracks.get(item.key)
        if t is None:
            est = metrics.Aligned(
                numpy.zeros(at.size), numpy.zeros(at.size, dtype=bool), numpy.full(at.size, numpy.nan)
            )
        else:
            voiced = t["voiced"] if threshold is None else t["confidence"] >= threshold
            est = metrics.align(t["times"], t["f0"], voiced, t["confidence"], at)
        for k, v in metrics.counts(item.ref_f0, est, _excursions(item), SETTINGS).items():
            totals[item.speaker][k] += v
    return totals


_EXCURSIONS: dict[str, numpy.ndarray] = {}


def _excursions(item: corpora.Item) -> numpy.ndarray:
    if item.key not in _EXCURSIONS:
        m = SETTINGS["metrics"]
        _EXCURSIONS[item.key] = metrics.excursion_mask(
            item.ref_f0, corpora.REF_HOP_S, m["excursion_ratio"], m["excursion_window_s"]
        )
    return _EXCURSIONS[item.key]


def _rows(dataset: str, run: str, per_speaker: Mapping[str, Mapping[str, float]], sexes: Mapping[str, str]) -> list:
    rows = []
    for sex in ("all", "F", "M"):
        group = {s: c for s, c in per_speaker.items() if sex in ("all", sexes[s])}
        if not group:
            continue
        frames = int(sum(c["frames"] for c in group.values()))
        for metric, (value, lo, hi) in metrics.bootstrap(group, sexes, SETTINGS).items():
            rows.append([dataset, run, sex, metric, value, lo, hi, len(group), frames])
    return rows


def _timing(run_dir: Path) -> dict[str, Any]:
    metas = [json.loads(p.read_text()) for p in sorted(run_dir.glob("meta-*.json"))]
    audio = sum(m["audio_s"] for m in metas)
    gpu = [m["peak_gpu_bytes"] for m in metas if m["peak_gpu_bytes"] is not None]
    return {
        "recordings": sum(m["recordings"] for m in metas),
        "keys": {k for m in metas for k in m["keys"]},
        "failures": sum(len(m["failures"]) for m in metas),
        "audio_s": audio,
        "s_per_audio_s": sum(m["track_s"] for m in metas) / audio if audio else numpy.nan,
        "build_s": max(m["build_s"] for m in metas),
        "peak_rss_mb": max(m["peak_rss_bytes"] for m in metas) / 2**20,
        "peak_gpu_mb": max(gpu) / 2**20 if gpu else None,
        "versions": metas[0]["versions"],
        "licence": metas[0]["licence"],
        "host": metas[0]["host"],
    }


def cmd_aggregate(args: argparse.Namespace) -> None:
    """Score every run against the reference; write results.csv and results.md."""
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, timing, offsets, oracle = [], {}, {}, {}
    for dataset in sorted(p.name for p in runs.iterdir() if p.is_dir() and p.name in corpora.READERS):
        items = corpora.items(dataset, Path(args.data_root) / dataset)
        sexes = {i.speaker: i.sex for i in items}
        offsets[dataset], _ = _offset(dataset, items, runs)
        _EXCURSIONS.clear()
        for run_dir in sorted(p for p in (runs / dataset).iterdir() if p.is_dir() and p.name != "lx"):
            tracks = _load_tracks(run_dir)
            timing[(dataset, run_dir.name)] = _timing(run_dir)
            attempted = [i for i in items if i.key in timing[(dataset, run_dir.name)]["keys"]]
            rows += _rows(dataset, run_dir.name, _per_speaker(attempted, tracks, offsets[dataset], None), sexes)
            if tracks and not numpy.isnan(next(iter(tracks.values()))["confidence"]).all():
                sweep = {}
                for threshold in SETTINGS["voicing"]["sweep"]:
                    group = _per_speaker(attempted, tracks, offsets[dataset], float(threshold))
                    totals = {k: numpy.array(sum(c[k] for c in group.values())) for k in metrics.COUNTS}
                    sweep[float(threshold)] = float(metrics.ratio(totals, "vde"))
                oracle[(dataset, run_dir.name)] = min(sweep.items(), key=lambda kv: kv[1])
    _write(out, {"rows": rows, "timing": timing, "offsets": offsets, "oracle": oracle}, runs)


def _write(out: Path, report: Mapping[str, Any], runs: Path) -> None:
    import csv

    rows, timing, offsets, oracle = (report[k] for k in ("rows", "timing", "offsets", "oracle"))

    header = ["dataset", "run", "sex", "metric", "value", "ci_low", "ci_high", "speakers", "frames"]
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    selfchecks = [json.loads(p.read_text()) for p in sorted((runs / "selfcheck").glob("*.json"))]
    lines = ["# Pitch-tracker benchmark results", ""]
    lines += [f"Reference time offset (s), from Praat on the laryngograph: {json.dumps(offsets)}", ""]
    for dataset in sorted({r[0] for r in rows}):
        for sex in ("all", "F", "M"):
            lines += [f"## {dataset}, {sex}", "", "| run | " + " | ".join(metrics.METRICS) + " |"]
            lines += ["|---" * (len(metrics.METRICS) + 1) + "|"]
            for run in sorted({r[1] for r in rows if r[0] == dataset}):
                cells = {r[3]: r for r in rows if r[0] == dataset and r[1] == run and r[2] == sex}
                if cells:
                    lines.append(
                        f"| {run} | "
                        + " | ".join(
                            f"{cells[k][4]:.4g} [{cells[k][5]:.3g}, {cells[k][6]:.3g}]" for k in metrics.METRICS
                        )
                        + " |"
                    )
            lines.append("")
    lines += [
        "## Cost",
        "",
        "| dataset | run | recordings | failures | audio s | s per audio s | build s | peak RSS MB | peak GPU MB |",
    ]
    lines += ["|---|---|---|---|---|---|---|---|---|"]
    for (dataset, run), t in sorted(timing.items()):
        lines.append(
            f"| {dataset} | {run} | {t['recordings']} | {t['failures']} | {t['audio_s']:.0f} "
            f"| {t['s_per_audio_s']:.4g} | {t['build_s']:.1f} | {t['peak_rss_mb']:.0f} | {t['peak_gpu_mb'] or '-'} |"
        )
    lines += ["", "## Voicing error at the best swept threshold (oracle)", "", "| dataset | run | threshold | vde |"]
    lines += ["|---|---|---|---|"] + [f"| {d} | {r} | {t} | {v:.4g} |" for (d, r), (t, v) in sorted(oracle.items())]
    lines += ["", "## Frame-time self-check (synthetic glide)", "", "```", *map(json.dumps, selfchecks), "```"]
    lines += ["", "## Versions, licences, hosts", "", "```"]
    lines += [
        json.dumps({"run": f"{d}/{r}", **{k: t[k] for k in ("versions", "licence", "host")}})
        for (d, r), t in sorted(timing.items())
    ]
    lines += ["```", ""]
    (out / "results.md").write_text("\n".join(lines))
    print(f"wrote {out / 'results.csv'} and {out / 'results.md'}")


def main() -> None:
    """Parse the command line and run one subcommand."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = sub.add_parser("tasks")
    tasks.add_argument("tier", choices=sorted(TIERS))
    run = sub.add_parser("run")
    lx = sub.add_parser("lx")
    for p in (run, lx):
        p.add_argument("--dataset", required=True, choices=sorted(corpora.READERS))
        p.add_argument("--data-root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--limit", type=int, default=0)
    run.add_argument("--tracker", required=True, choices=sorted(trackers.TRACKERS))
    run.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    run.add_argument("--shard", type=int, default=0)
    run.add_argument("--shards", type=int, default=1)
    run.add_argument("--per-speaker", type=int, default=0, help="only the first N recordings of each speaker")
    check = sub.add_parser("selfcheck")
    check.add_argument("--tracker", required=True, choices=sorted(trackers.TRACKERS))
    check.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    check.add_argument("--out", required=True)
    agg = sub.add_parser("aggregate")
    agg.add_argument("--data-root", required=True)
    agg.add_argument("--runs", required=True)
    agg.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "tasks":
        print("\n".join(f"{n} {d}" for n, d in TIERS[args.tier]))
    else:
        {"run": cmd_run, "lx": cmd_lx, "selfcheck": cmd_selfcheck, "aggregate": cmd_aggregate}[args.command](args)


if __name__ == "__main__":
    main()
