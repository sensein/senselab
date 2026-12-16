"""FCPE studies: its voicing threshold (train PTDB-TUG, test Keele) and a Praat range taken from FCPE's voiced f0.

Reads the full-corpus FCPE runs (`bench.py run --tracker fcpe --device cpu`) and the laryngograph runs
(`bench.py lx`) under RUNS. Usage::

    python fcpe_study.py threshold --data-root R --runs RUNS --out OUT
    python fcpe_study.py praat --dataset D --rule RULE --data-root R --runs RUNS --out OUT   # RULE: 1x or fcpe_m<m>
    python fcpe_study.py report --data-root R --runs RUNS --out OUT
    python fcpe_study.py rules                              # the RULE names, one per line

`threshold` writes OUT/fcpe-threshold.{json,csv,md}; `praat` writes RUNS/D/praat-<RULE>/; `report` writes
OUT/praat-ranges.{json,csv,md}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402
import corpora  # noqa: E402
import metrics  # noqa: E402
import trackers  # noqa: E402

SETTINGS = bench.SETTINGS
STUDY = SETTINGS["fcpe_study"]
FCPE_RUN = "fcpe-cpu"
COLUMNS = ("gpe", "vde", "false_voiced", "false_unvoiced", "exc_gpe", "exc_false_unvoiced")
MEASURES = ("jitter_local", "shimmer_local", "hnr_db")
RULES = ["1x"] + [f"fcpe_m{m:g}" for m in STUDY["margins"]]
"""Praat range rules: 1.x narrowing, and FCPE's voiced p1 / m to p99 * m for each margin m."""


def _thresholded(tracks: Mapping[str, Mapping[str, numpy.ndarray]], t: float) -> dict[str, dict[str, numpy.ndarray]]:
    return {k: {**v, "voiced": v["confidence"] > t} for k, v in tracks.items()}


def _attempted(dataset: str, root: Path, run_dir: Path) -> list[corpora.Item]:
    keys = bench._timing(run_dir)["keys"]
    return [i for i in corpora.items(dataset, root / dataset) if i.key in keys]


def _vde(items: list[corpora.Item], tracks: Mapping[str, Any], offset: float) -> float:
    group = bench._per_speaker(items, tracks, offset, None)
    totals = {k: numpy.array(sum(c[k] for c in group.values())) for k in metrics.COUNTS}
    return float(metrics.ratio(totals, "vde"))


def _table(rows: list, title: str) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| corpus | run | sex | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 3) + "|",
    ]
    keyed = {(r[0], r[1], r[2], r[3]): r for r in rows}
    for corpus, run, sex in sorted({(r[0], r[1], r[2]) for r in rows}):
        cells = [keyed.get((corpus, run, sex, m)) for m in COLUMNS]
        lines.append(
            f"| {corpus} | {run} | {sex} | "
            + " | ".join(f"{c[4]:.4g} [{c[5]:.3g}, {c[6]:.3g}]" if c else "-" for c in cells)
            + " |"
        )
    return [*lines, ""]


def _write_csv(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "run", "sex", "metric", "value", "ci_low", "ci_high", "speakers", "frames"])
        writer.writerows(rows)


def cmd_threshold(args: argparse.Namespace) -> None:
    """Choose FCPE's threshold by voicing error on the training corpus; score it and the default on both corpora."""
    runs, root, out = Path(args.runs), Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    default = float(SETTINGS["voicing"]["fcpe_threshold"])
    data, offsets = {}, {}
    for ds in (STUDY["train"], STUDY["test"]):
        offsets[ds], _ = bench._offset(ds, corpora.items(ds, root / ds), runs)
        data[ds] = (_attempted(ds, root, runs / ds / FCPE_RUN), bench._load_tracks(runs / ds / FCPE_RUN))
    items, tracks = data[STUDY["train"]]
    sweep = {
        float(t): _vde(items, _thresholded(tracks, float(t)), offsets[STUDY["train"]]) for t in STUDY["thresholds"]
    }
    chosen = min(sweep, key=lambda t: sweep[t])
    rows = []
    for ds, (items, tracks) in data.items():
        sexes = {i.speaker: i.sex for i in items}
        for label, t in (("chosen", chosen), ("default", default)):
            per = bench._per_speaker(items, _thresholded(tracks, t), offsets[ds], None)
            rows += bench._rows(ds, f"fcpe@{t:g} ({label})", per, sexes)
    record = {"chosen": chosen, "default": default, "train": STUDY["train"], "sweep_vde": sweep, "offsets": offsets}
    (out / "fcpe-threshold.json").write_text(json.dumps(record, indent=1))
    _write_csv(out / "fcpe-threshold.csv", rows)
    lines = [
        "# FCPE voicing threshold",
        "",
        f"Chosen on {STUDY['train']} by minimum VDE: {chosen:g} (default {default:g}).",
        "",
    ]
    lines += ["| threshold | train VDE |", "|---|---|"] + [f"| {t:g} | {v:.4g} |" for t, v in sweep.items()] + [""]
    lines += _table(rows, "Scores (95% speaker bootstrap, resampled within sex)")
    (out / "fcpe-threshold.md").write_text("\n".join(lines))
    print(json.dumps({"chosen": chosen, "default": default}))


def _voice_measures(snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401 - a parselmouth Sound
    """1.x local jitter, local shimmer and mean HNR at the range; NaN where Praat has no value."""
    import parselmouth

    v = SETTINGS["voice_measures"]
    call = parselmouth.praat.call
    args = (0, 0, v["period_floor_s"], v["period_ceiling_s"], v["max_period_factor"])
    out = dict.fromkeys(MEASURES, numpy.nan)
    try:
        points = call(snd, "To PointProcess (periodic, cc)", floor, ceiling)
        out["jitter_local"] = call(points, "Get jitter (local)", *args)
        out["shimmer_local"] = call([snd, points], "Get shimmer (local)", *args, v["max_amplitude_factor"])
    except parselmouth.PraatError:
        pass
    try:
        hnr = snd.to_harmonicity_cc(
            time_step=float(SETTINGS["praat"]["time_step_s"]),
            minimum_pitch=floor,
            silence_threshold=v["hnr_silence_threshold"],
            periods_per_window=v["hnr_periods_per_window"],
        )
        out["hnr_db"] = call(hnr, "Get mean", 0, 0)
    except parselmouth.PraatError:
        pass
    return {k: float(x) for k, x in out.items()}


def _range(rule: str, snd: Any, fcpe: Mapping[str, numpy.ndarray] | None, threshold: float) -> tuple[float, float, str]:  # noqa: ANN401
    """The (floor, ceiling) of `rule` and its source: `narrow`, `fell_back`, `search`, `fcpe` or `fcpe_none`."""
    search = SETTINGS["search"]
    floor, ceiling = float(search["floor_hz"]), float(search["ceiling_hz"])
    if rule.startswith("fcpe_m") and fcpe is not None:
        voiced = fcpe["f0"][(fcpe["confidence"] > threshold) & (fcpe["f0"] > 0)]
        if voiced.size:
            margin = float(rule.removeprefix("fcpe_m"))
            low, high = numpy.percentile(voiced, SETTINGS["praat"]["robust_percentiles"])
            return max(floor, float(low) / margin), min(ceiling, float(high) * margin), "fcpe"
    source = "fcpe_none" if rule.startswith("fcpe_m") else "narrow"
    wide = snd.to_pitch_ac(time_step=float(SETTINGS["praat"]["time_step_s"]), pitch_floor=floor, pitch_ceiling=ceiling)
    voiced = wide.selected_array["frequency"]
    voiced = voiced[voiced > 0]
    if voiced.size == 0:
        return floor, ceiling, "search"
    low, high, fell_back = trackers.narrowed_range(voiced, SETTINGS["praat"]["narrow"], floor, ceiling)
    return low, high, "fell_back" if fell_back else source


def cmd_praat(args: argparse.Namespace) -> None:
    """Praat's pitch track and voice measures for every recording of a corpus at the range `rule` gives."""
    import parselmouth

    runs, root = Path(args.runs), Path(args.data_root)
    threshold = float(json.loads((Path(args.out) / "fcpe-threshold.json").read_text())["chosen"])
    fcpe = bench._load_tracks(runs / args.dataset / FCPE_RUN) if args.rule != "1x" else {}
    out = runs / args.dataset / f"praat-{args.rule}"
    out.mkdir(parents=True, exist_ok=True)
    rate = float(SETTINGS["audio"]["rate_hz"])
    arrays, measures, failures = {}, {}, {}
    items = corpora.items(args.dataset, root / args.dataset)[: args.limit or None]
    started, audio_s = time.perf_counter(), 0.0
    for item in items:
        samples = bench._resample(*item.read_audio())
        audio_s += samples.size / rate
        snd = parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=rate)
        floor, ceiling, source = _range(args.rule, snd, fcpe.get(item.key), threshold)
        measures[item.key] = {"floor": floor, "ceiling": ceiling, "source": source}
        try:
            pitch = snd.to_pitch_ac(
                time_step=float(SETTINGS["praat"]["time_step_s"]), pitch_floor=floor, pitch_ceiling=ceiling
            )
        except parselmouth.PraatError as error:
            failures[item.key] = str(error).splitlines()[0]
            measures[item.key] |= dict.fromkeys(MEASURES, numpy.nan)
            continue
        f0 = numpy.asarray(pitch.selected_array["frequency"], dtype=numpy.float64)
        for field, value in (("times", pitch.xs()), ("f0", f0), ("voiced", f0 > 0), ("confidence", numpy.nan * f0)):
            arrays[f"{item.key}|{field}"] = numpy.asarray(value)
        measures[item.key] |= _voice_measures(snd, floor, ceiling)
    numpy.savez_compressed(out / "tracks-0.npz", **arrays)
    (out / "measures.json").write_text(json.dumps(measures))
    meta = {
        "recordings": len(items),
        "keys": [i.key for i in items],
        "failures": failures,
        "audio_s": audio_s,
        "track_s": time.perf_counter() - started,
        "build_s": 0.0,
        "peak_rss_bytes": bench._peak_rss_bytes(),
        "peak_gpu_bytes": None,
        "versions": {"parselmouth": parselmouth.VERSION, "fcpe_threshold": str(threshold)},
        "licence": trackers.TRACKERS["praat_1x"].licence,
        "host": bench._device_info("cpu"),
    }
    (out / "meta-0.json").write_text(json.dumps(meta))
    print(json.dumps({"dataset": args.dataset, "rule": args.rule, "recordings": len(items), "failures": len(failures)}))


def _change(base: Mapping[str, Mapping], other: Mapping[str, Mapping], measure: str) -> dict[str, float]:
    keys = [k for k in base if k in other]
    a = numpy.array([base[k][measure] for k in keys], dtype=float)
    b = numpy.array([other[k][measure] for k in keys], dtype=float)
    ok = numpy.isfinite(a) & numpy.isfinite(b) & (a != 0)
    rel = numpy.abs(b[ok] - a[ok]) / numpy.abs(a[ok])
    absolute = numpy.abs(b[ok] - a[ok])
    return {
        "n": int(ok.sum()),
        "nan_in_base": int((~numpy.isfinite(a)).sum()),
        "nan_in_other": int((~numpy.isfinite(b)).sum()),
        "median_rel": float(numpy.median(rel)) if rel.size else numpy.nan,
        "p90_rel": float(numpy.percentile(rel, 90)) if rel.size else numpy.nan,
        "over_ratio": int((rel > float(STUDY["change_ratio"])).sum()),
        "median_abs": float(numpy.median(absolute)) if absolute.size else numpy.nan,
        "p90_abs": float(numpy.percentile(absolute, 90)) if absolute.size else numpy.nan,
    }


def cmd_report(args: argparse.Namespace) -> None:
    """Praat's f0 accuracy under each range, the margin chosen on the training corpus, and the voice-measure change."""
    runs, root, out = Path(args.runs), Path(args.data_root), Path(args.out)
    offsets = json.loads((out / "fcpe-threshold.json").read_text())["offsets"]
    rules = RULES
    rows, changes, sources = [], {}, {}
    measures: dict[str, dict[str, Any]] = {}
    for ds in (STUDY["train"], STUDY["test"]):
        for rule in rules:
            run_dir = runs / ds / f"praat-{rule}"
            items = _attempted(ds, root, run_dir)
            per = bench._per_speaker(items, bench._load_tracks(run_dir), float(offsets[ds]), None)
            rows += bench._rows(ds, f"praat-{rule}", per, {i.speaker: i.sex for i in items})
            measures[f"{ds}/{rule}"] = json.loads((run_dir / "measures.json").read_text())
            found = [m["source"] for m in measures[f"{ds}/{rule}"].values()]
            sources[f"{ds}/{rule}"] = {s: found.count(s) for s in sorted(set(found))}
        for rule in rules[1:]:
            for measure in MEASURES:
                changes[f"{ds}/{rule}/{measure}"] = _change(measures[f"{ds}/1x"], measures[f"{ds}/{rule}"], measure)
    train_gpe = {r[1]: r[4] for r in rows if r[0] == STUDY["train"] and r[2] == "all" and r[3] == "gpe"}
    margin = min(rules[1:], key=lambda r: train_gpe[f"praat-{r}"])
    record = {"chosen_rule": margin, "train_gpe": train_gpe, "changes": changes, "range_sources": sources}
    (out / "praat-ranges.json").write_text(json.dumps(record, indent=1))
    _write_csv(out / "praat-ranges.csv", rows)
    lines = ["# Praat range from FCPE", "", f"Margin chosen on {STUDY['train']} by minimum Praat GPE: {margin}.", ""]
    lines += _table(rows, "Praat f0 against the laryngograph (95% speaker bootstrap)")
    lines += [
        "## Change from the 1.x range",
        "",
        "| corpus/rule/measure | n | median rel | p90 rel | > ratio | median abs | p90 abs |",
    ]
    lines += ["|---|---|---|---|---|---|---|"]
    lines += [
        f"| {k} | {c['n']} | {c['median_rel']:.4g} | {c['p90_rel']:.4g} | {c['over_ratio']} "
        f"| {c['median_abs']:.4g} | {c['p90_abs']:.4g} |"
        for k, c in changes.items()
    ]
    lines += ["", "## Range sources", "", "```", json.dumps(sources, indent=1), "```", ""]
    (out / "praat-ranges.md").write_text("\n".join(lines))
    print(json.dumps({"chosen_rule": margin}))


def main() -> None:
    """Parse the command line and run one subcommand."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rules")
    parsers = {name: sub.add_parser(name) for name in ("threshold", "praat", "report")}
    for p in parsers.values():
        p.add_argument("--data-root", required=True)
        p.add_argument("--runs", required=True)
        p.add_argument("--out", required=True)
    parsers["praat"].add_argument("--dataset", required=True, choices=sorted(corpora.READERS))
    parsers["praat"].add_argument("--rule", required=True, choices=RULES)
    parsers["praat"].add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.command == "rules":
        print("\n".join(RULES))
        return
    {"threshold": cmd_threshold, "praat": cmd_praat, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
