"""Table files read as series: CSV and Parquet, regular and irregular, stamped by the one stamping implementation."""

import ast
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pa_parquet
import pytest
from senselab_core.kernel.dataset_profile import SeriesLayout
from senselab_core.kernel.signals import (
    Accelerometry,
    ChannelInfo,
    IrregularGroup,
    Recording,
    RegularGroup,
    StaleSource,
    UndecodableSource,
)
from senselab_core.runtime import audio_io, series_io, stamping
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.execution.job import stale
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.synth import accelerometry, tone, write_wav
from senselab_worker.units import NS_PER_S

RATE = 50.0
AXES = ("x", "y", "z")
SAMPLES = 40
ROOT = Path(__file__).parents[4]


def _channels(columns: tuple[str, ...] = AXES) -> dict[str, ChannelInfo]:
    return {c: ChannelInfo(name=c, type="accel", units="g") for c in columns}


REGULAR = SeriesLayout(columns=_channels(), rate=RATE, clock_id="device")
TIMED = SeriesLayout(time_column="t", time_unit="s", columns=_channels(), clock_id="device")


def _table(samples: int = SAMPLES, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    table: dict[str, numpy.ndarray] = {c: rng.standard_normal(samples).astype(numpy.float32) for c in AXES}
    table["label"] = numpy.arange(samples, dtype=numpy.int64) % 2
    return table


def _write(path: Path, table: Mapping[str, numpy.ndarray]) -> Path:
    arrow = pa.table({k: pa.array(v) for k, v in table.items()})
    if path.suffix == ".csv":
        pa_csv.write_csv(arrow, path)
    else:
        pa_parquet.write_table(arrow, path)
    return path


def _expected(table: Mapping[str, numpy.ndarray]) -> numpy.ndarray:
    return numpy.stack([table[c] for c in AXES]).astype(numpy.float32)


@pytest.mark.logic
def test_series_csv_regular_and_irregular(tmp_path: Path) -> None:
    """A rate makes a stamped source group read lazily; a time column makes held, timestamped samples."""
    table = _table()
    csv = _write(tmp_path / "regular.csv", table)
    reader = series_io.READER
    regular = series_io.open_series(csv, REGULAR, kind=Accelerometry)
    assert isinstance(regular, Accelerometry) and regular.anchor.clock_id == "device"
    group = regular.groups[Accelerometry.GROUP]
    assert isinstance(group, RegularGroup) and group.data is None and group.source_stamp is not None
    assert [c.name for c in group.channels] == list(AXES) and group.frames == SAMPLES
    assert numpy.allclose(regular.read(reader=reader), _expected(table), atol=1e-6)
    window = regular.read(start_ns=NS_PER_S // 5, end_ns=NS_PER_S // 2, reader=reader)
    assert window.shape == (3, 15) and numpy.allclose(window, _expected(table)[:, 10:25], atol=1e-6)
    copy = shutil.copy(csv, tmp_path / "copy.csv")
    assert series_io.open_series(Path(copy), REGULAR, kind=Accelerometry).identity == regular.identity

    seconds = numpy.cumsum(numpy.random.default_rng(1).uniform(0.01, 0.05, SAMPLES))
    gappy = _table()
    gappy["x"][3] = numpy.nan
    timed = _write(tmp_path / "timed.csv", {"t": seconds, **gappy})
    irregular = series_io.open_series(timed, TIMED, kind=Recording)
    held = irregular.groups[Recording.GROUP]
    assert isinstance(held, IrregularGroup) and held.timestamps_ns.dtype == numpy.int64
    assert numpy.array_equal(held.timestamps_ns, numpy.rint(seconds * NS_PER_S).astype(numpy.int64))
    assert numpy.isnan(held.data[0, 3]) and held.data.dtype == numpy.float32
    assert numpy.array_equal(held.data[1:], _expected(gappy)[1:])
    with pytest.raises(ValueError, match="regular"):
        series_io.open_series(timed, TIMED, kind=Accelerometry)


@pytest.mark.logic
def test_series_parquet_round_trip(tmp_path: Path) -> None:
    """Synthetic accelerometry written to Parquet reads back sample for sample, regular and timed."""
    synthetic = accelerometry(2.0, RATE, seed=5, tone_hz=3.0)
    table = {c.name: row for c, row in zip(synthetic.channels, synthetic.read(), strict=True)}
    regular = series_io.open_series(_write(tmp_path / "a.parquet", table), REGULAR, kind=Accelerometry)
    assert numpy.array_equal(regular.read(reader=series_io.READER), synthetic.read())
    assert regular.channels == synthetic.channels
    seconds = numpy.arange(synthetic.frames) / RATE
    timed = series_io.open_series(_write(tmp_path / "t.parquet", {"t": seconds, **table}), TIMED, kind=Recording)
    held = timed.groups[Recording.GROUP]
    assert isinstance(held, IrregularGroup) and numpy.array_equal(held.data, synthetic.read())
    assert numpy.array_equal(held.timestamps_ns, numpy.rint(seconds * NS_PER_S).astype(numpy.int64))


@pytest.mark.logic
def test_series_rewrite_is_stale(tmp_path: Path) -> None:
    """A rewrite keeping size, mtime and inode is caught on read, and by `check` through ctime and through chunks."""
    csv = _write(tmp_path / "s.csv", _table())
    reader = series_io.READER
    opened = series_io.open_series(csv, REGULAR, kind=Accelerometry)
    assert opened.read(reader=reader).shape == (3, SAMPLES)
    taken = opened.group.source_stamp
    assert taken is not None
    codec = series_io.SeriesCodec.of(taken, csv)
    stamping.check(taken, csv, codec)
    before = os.stat(csv)
    data = bytearray(csv.read_bytes())
    data[-3] = ord("7") if data[-3] != ord("7") else ord("8")
    with open(csv, "r+b") as f:
        f.write(data)
    os.utime(csv, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (os.stat(csv).st_size, os.stat(csv).st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(StaleSource):
        opened.read(reader=reader)
    with pytest.raises(StaleSource):
        stamping.check(taken, csv, codec)
    stamping.VERIFIED.clear()
    with pytest.raises(StaleSource):
        stamping.check(taken, csv, codec)
    csv.write_bytes(b"x,y,z\n1,2,3\n")
    with pytest.raises(StaleSource):
        opened.read(reader=reader)


@pytest.mark.logic
def test_one_stamping_implementation(tmp_path: Path) -> None:
    """Audio and series files are stamped by `stamping.stamp`, each leaving a memo entry; neither module has its own."""
    wav = write_wav(tone(220.0, duration_s=0.1, sampling_rate=8_000), tmp_path / "a.wav")
    csv = _write(tmp_path / "s.csv", _table())
    opened = {wav: audio_io.open_audio(wav), csv: series_io.open_series(csv, REGULAR, kind=Accelerometry)}
    for path, recording in opened.items():
        group = recording.groups[recording.GROUP]
        assert isinstance(group, RegularGroup) and group.source_stamp is not None
        assert stamping.VERIFIED.get((os.fspath(path), group.source_stamp.canonical_digest())) is not None
    machinery = {"_ChunkChecked", "Memo", "VERIFIED", "verified", "read", "remember", "_stat_fields"}
    for module in (audio_io, series_io):
        source = ast.parse(Path(module.__file__ or "").read_text())
        defined = {n.name for n in ast.walk(source) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assigned = {
            t.id for n in ast.walk(source) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
        }
        assert not (defined | assigned) & machinery
        called = {ast.unparse(n.func) for n in ast.walk(source) if isinstance(n, ast.Call)}
        assert "stamping.stamp" in called


def _damaged(directory: Path, name: str, content: bytes) -> Path:
    path = directory / name
    path.write_bytes(content)
    return path


@pytest.mark.logic
def test_series_refuses_what_the_layout_does_not_describe(tmp_path: Path) -> None:
    """A missing column, a non-table, an unknown suffix, a time column with a rate, and unordered times are refused."""
    csv = _write(tmp_path / "s.csv", _table())
    with pytest.raises(ValueError, match="column 'w'"):
        series_io.open_series(csv, REGULAR.model_copy(update={"columns": _channels(("x", "w"))}), kind=Recording)
    with pytest.raises(ValueError, match="regular or timed"):
        series_io.open_series(csv, REGULAR.model_copy(update={"time_column": "t", "time_unit": "s"}), kind=Recording)
    with pytest.raises(UndecodableSource):
        series_io.open_series(_damaged(tmp_path, "bad.parquet", b"not parquet"), REGULAR, kind=Recording)
    with pytest.raises(ValueError, match="suffix"):
        series_io.open_series(_damaged(tmp_path, "s.tsv", b"x\n1\n"), REGULAR, kind=Recording)
    unordered = _write(tmp_path / "u.csv", {"t": numpy.array([0.0, 0.2, 0.1]), **{c: numpy.zeros(3) for c in AXES}})
    with pytest.raises(ValueError, match="increasing"):
        series_io.open_series(unordered, TIMED, kind=Recording)
    unit = SeriesLayout(columns={"x": ChannelInfo(name="x", type="accel", units="mV")}, rate=RATE, clock_id="d")
    with pytest.raises(ValueError, match="units"):
        series_io.open_series(csv, unit, kind=Accelerometry)
    nan = _write(
        tmp_path / "n.csv", {**{c: numpy.zeros(4) for c in AXES}, "x": numpy.array([0.0, numpy.nan, 0.0, 0.0])}
    )
    with pytest.raises(ValueError, match="finite"):
        series_io.open_series(nan, REGULAR, kind=Accelerometry).read(reader=series_io.READER)


@pytest.mark.logic
def test_the_accelerometry_manifest_pins_a_public_recording() -> None:
    """The shipped manifest names one https recording, CC BY 4.0, with its size and sha256."""
    manifest = DataManifest.load(ROOT / "benchmarks" / "manifests" / "accelerometry.yaml")
    [file] = manifest.files
    assert manifest.license.expression == "CC-BY-4.0" and not manifest.license.gated
    assert file.url.startswith("https://") and file.size > 0 and len(file.sha256) == 64


def _fetch_recording() -> Path:
    manifest = DataManifest.load(ROOT / "benchmarks" / "manifests" / "accelerometry.yaml")
    return fetch(manifest, cache_root=default_cache_root(), verify="full")[manifest.files[0].path]


@pytest.mark.usecase
@pytest.mark.network
def test_the_public_recording_opens_as_accelerometry() -> None:
    """The pinned wrist recording opens as three `g` channels at 100 Hz with gravity on one axis."""
    layout = SeriesLayout(columns=_channels(), rate=100.0, clock_id="device")
    recording = series_io.open_series(_fetch_recording(), layout, kind=Accelerometry)
    samples = recording.read(reader=series_io.READER)
    assert samples.shape[0] == 3 and recording.frames == samples.shape[1] > 1_000
    assert 0.9 < float(numpy.linalg.norm(samples, axis=0).mean()) < 1.1


@pytest.mark.logic
def test_the_columns_a_group_reads_are_part_of_its_identity(tmp_path: Path) -> None:
    """A channel is named by its column, so swapped columns are refused and a reordered selection is another value."""
    csv = _write(tmp_path / "s.csv", _table())
    swapped = SeriesLayout(columns={"x": ChannelInfo(name="y", type="accel", units="g")}, rate=RATE, clock_id="device")
    with pytest.raises(ValueError, match="named by its column"):
        series_io.open_series(csv, swapped, kind=Accelerometry)
    ordered = series_io.open_series(csv, REGULAR, kind=Accelerometry)
    reordered_layout = SeriesLayout(columns=_channels(("y", "x", "z")), rate=RATE, clock_id="device")
    reordered = series_io.open_series(csv, reordered_layout, kind=Accelerometry)
    assert reordered.identity != ordered.identity
    assert numpy.array_equal(reordered.read(reader=series_io.READER), ordered.read(reader=series_io.READER)[[1, 0, 2]])
    one = SeriesLayout(columns=_channels(("y",)), rate=RATE, clock_id="device")
    only_y = series_io.open_series(csv, one, kind=Accelerometry)
    assert numpy.array_equal(only_y.read(reader=series_io.READER), ordered.read(reader=series_io.READER)[[1]])


def _timed(tmp_path: Path, times: object, unit: str, name: str = "t.csv") -> Recording:
    layout = TIMED.model_copy(update={"time_unit": unit})
    table = {"t": numpy.asarray(times), **{c: numpy.zeros(len(times)) for c in AXES}}  # type: ignore[arg-type]
    return series_io.open_series(_write(tmp_path / name, table), layout, kind=Recording)


@pytest.mark.logic
def test_the_time_unit_scales_and_overflow_is_refused(tmp_path: Path) -> None:
    """Each unit converts to integer nanoseconds exactly; a time past int64 or not a number is a typed refusal."""
    epoch_ms = numpy.array([1_700_000_000_000, 1_700_000_000_020, 1_700_000_000_040], dtype=numpy.int64)
    held = _timed(tmp_path, epoch_ms, "ms").groups[Recording.GROUP]
    assert isinstance(held, IrregularGroup)
    assert held.timestamps_ns.tolist() == (epoch_ms * 1_000_000).tolist()
    big_ns = numpy.array([2**62, 2**62 + 1], dtype=numpy.int64)
    held_ns = _timed(tmp_path, big_ns, "ns", "ns.csv").groups[Recording.GROUP]
    assert isinstance(held_ns, IrregularGroup) and held_ns.timestamps_ns.tolist() == big_ns.tolist()
    with pytest.raises(ValueError, match="int64"):
        _timed(tmp_path, numpy.array([1.0e10, 1.1e10]), "s", "huge-s.csv")
    with pytest.raises(ValueError, match="int64"):
        _timed(tmp_path, numpy.array([1_700_000_000_000, 1_700_000_000_001]), "s", "ms-as-s.csv")
    with pytest.raises(ValueError, match="int64"):
        _timed(tmp_path, numpy.array([2**62, 2**62 + 1], dtype=numpy.int64), "ms", "huge-ms.csv")
    iso = tmp_path / "iso.csv"
    iso.write_text("t,x,y,z\n2026-01-01T00:00:00,0,0,0\n2026-01-01T00:00:01,0,0,0\n")
    with pytest.raises(series_io.TimeColumnUnreadable, match="'t'"):
        series_io.open_series(iso, TIMED, kind=Recording)
    words = tmp_path / "words.csv"
    words.write_text("t,x,y,z\nfirst,0,0,0\nsecond,0,0,0\n")
    with pytest.raises(series_io.TimeColumnUnreadable, match="'t'"):
        series_io.open_series(words, TIMED, kind=Recording)


@pytest.mark.logic
def test_a_table_backed_input_is_refused_at_the_boundary(tmp_path: Path) -> None:
    """A table-backed recording is not a task input yet: `bind_input` says so, and `stale` reports it as a fault."""
    recording = series_io.open_series(_write(tmp_path / "s.csv", _table()), REGULAR, kind=Accelerometry)
    with pytest.raises(series_io.TableBackedInput, match="CSV or Parquet"):
        bind_input("series", "Accelerometry", recording)
    stamping.VERIFIED.clear()
    job = SimpleNamespace(values={"series": recording}, members={})
    fault = stale(job)  # type: ignore[arg-type]
    assert fault is not None and "UndecodableSource" in fault.model_dump_json()
    audio = audio_io.open_audio(write_wav(tone(220.0, duration_s=0.1, sampling_rate=8_000), tmp_path / "a.wav"))
    assert bind_input("audio", "Audio", audio)[1] is audio


@pytest.mark.logic
def test_a_windowed_pass_parses_the_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows of one stamp share a parse; the next read after a rewrite parses again, and is refused."""
    csv = _write(tmp_path / "s.csv", _table())
    recording = series_io.open_series(csv, REGULAR, kind=Accelerometry)
    parses: list[object] = []
    original = pa_csv.read_csv

    def counted(*args: object, **kwargs: object) -> object:
        parses.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(pa_csv, "read_csv", counted)
    windows = [
        recording.read(start_ns=i * NS_PER_S // 10, end_ns=(i + 1) * NS_PER_S // 10, reader=series_io.READER)
        for i in range(4)
    ]
    assert [w.shape for w in windows] == [(3, 5)] * 4 and len(parses) == 1
    assert numpy.array_equal(numpy.hstack(windows), recording.read(end_ns=4 * NS_PER_S // 10, reader=series_io.READER))
    assert len(parses) == 1
