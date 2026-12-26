"""`benchmarks/identity/noise.py`: the cross-hardware table, its flag and the stored-bytes row."""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab_core.kernel.content import content_identity, input_identity, source_identity
from senselab_core.kernel.identity import Grid, buckets
from senselab_core.kernel.results import Embedding, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import WIRE_FORMATS, type_tag, wire_form
from senselab_core.runtime.identity_policies import identity_policy

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "benchmarks" / "identity" / "noise.py"
FRAME_NS = 20_000_000  # invariant: one Whisper frame, the step of the transcripts the table compares


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("identity_noise", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spans_record(noise: Any, score: float) -> dict[str, Any]:  # noqa: ANN401 - the module
    held = TextSpans(
        text="content:" + "0" * 64,
        length=4,
        start=numpy.array([0]),
        end=numpy.array([4]),
        label=numpy.array(["l"]),
        score=numpy.array([score]),
    )
    return {
        "task": "text.pii_spans",
        "backend": "b",
        "fixture": "u1",
        "port": "spans",
        "device": "cpu",
        "type": "text-spans@1",
        "bytes": input_identity(held),
        "close": content_identity(held, identity_policy("close")).identity,
        "form": noise.encode(wire_form(held)),
    }


def _record(noise: Any, vector: list[float], fixture: str = "u1") -> dict[str, Any]:  # noqa: ANN401 - the module
    value = Embedding(vector=numpy.asarray(vector), space="s")
    return {
        "task": "audio.embeddings",
        "backend": "b",
        "fixture": fixture,
        "port": "embedding",
        "device": "cpu",
        "type": "embedding@1",
        "bytes": input_identity(value),
        "close": content_identity(value, identity_policy("close")).identity,
        "form": noise.encode(wire_form(value)),
    }


def _document(noise: Any, records: list[dict[str, Any]], stored: dict[str, str]) -> dict[str, Any]:  # noqa: ANN401
    return {"format": noise.OUTPUTS_FORMAT, "profile": "p", "records": records, "stored": stored}


def test_noise_within_tolerance_is_one_close_digest_and_no_flag() -> None:
    """Outputs a few ulps apart differ under `bytes`, are equal under `close` and are not flagged."""
    noise = _module()
    near = float(numpy.nextafter(0.25, 1.0))
    stored = noise.stored_digests(noise.load_config())
    [row] = [
        line
        for line in noise.table(
            _document(noise, [_spans_record(noise, 0.25)], stored),
            _document(noise, [_spans_record(noise, near)], stored),
        )
        if line.startswith("| text-spans@1")
    ]
    assert row.split(" | ")[1:4] == ["1", "1", "1.000"] and "FLAG" not in row


def test_embeddings_within_tolerance_are_no_flag_and_no_reuse() -> None:
    """Embeddings a few ulps apart are within the comparison tolerance, and `close` gives them two digests."""
    noise = _module()
    near = float(numpy.nextafter(0.25, 1.0))
    left, right = (_document(noise, [_record(noise, [v])], {"a": "b"}) for v in (0.25, near))
    [row] = [line for line in noise.table(left, right) if line.startswith("| embedding@1")]
    assert row.split(" | ")[1:4] == ["1", "1", "0.000"] and "FLAG" not in row


def test_a_type_over_its_tolerance_is_flagged() -> None:
    """A field differing by more than its `close` tolerance is flagged; so is a structure that differs."""
    noise = _module()
    left = _document(noise, [_record(noise, [0.25]), _record(noise, [0.1], "u2")], {})
    right = _document(noise, [_record(noise, [0.55]), _record(noise, [0.1, 0.2], "u2")], {})
    [row] = [line for line in noise.table(left, right) if line.startswith("| embedding@1")]
    assert "FLAG" in row and "vector: 0.3" in row and "structure differs" in row


def test_stored_digests_are_one_per_grid_and_sample_and_repeat() -> None:
    """The stored-bytes digests cover every `close` grid and sample and are a function of the seed."""
    noise = _module()
    config = noise.load_config()
    first, again = noise.stored_digests(config), noise.stored_digests(config)
    close = identity_policy("close")
    assert first == again
    assert {f"{t}:{f}" for t, h in close.types.items() for f, g in h.precision.items() if isinstance(g, Grid)} <= set(
        first
    )


def test_stored_values_sit_at_bucket_edges_above_the_seam_too() -> None:
    """Each seeded pair straddles one bucket edge; a relative grid's pairs reach above its seam."""
    noise = _module()
    config = noise.load_config()
    for hasher in identity_policy("close").types.values():
        for grid in hasher.precision.values():
            if not isinstance(grid, Grid):
                continue
            held = noise.edge_values(grid, int(config["seed"]), 16, float(config["decades"]))
            indices = buckets(held, grid).reshape(-1, 2)
            assert (indices[:, 1] == indices[:, 0] + 1).all()
            assert numpy.array_equal(numpy.nextafter(held[0::2], numpy.inf), held[1::2])
            if grid.relative:
                assert (held > grid.step / grid.relative).any()


def test_each_class_records_its_cpu_features() -> None:
    """A class's outputs name its machine and the CPU features numpy dispatches on."""
    cpu = _module().cpu_features()
    assert cpu["machine"] and cpu["features"] == sorted(cpu["features"])


def test_one_moved_stored_digest_flags_the_stored_row() -> None:
    """The stored-bytes row is flagged when a single grid's or sample's digest differs between the classes."""
    noise = _module()
    stored = {"metric@2:value": "a", "metric@2:sample-0": "b"}
    moved = {**stored, "metric@2:value": "c"}
    lines = noise.table(_document(noise, [], stored), _document(noise, [], moved))
    [row] = [line for line in lines if "stored" in line]
    assert row.split(" | ")[1:2] == ["2"] and "0.500" in row and "FLAG" in row


def _transcript_record(noise: Any, start_ns: int) -> dict[str, Any]:  # noqa: ANN401 - the module
    span = Span(start_ns=start_ns, end_ns=start_ns + FRAME_NS, clock_id="c")
    value = Transcript(
        segments=(TranscriptNode(text="w", span=span),),
        extent=Span(start_ns=0, end_ns=10 * FRAME_NS, clock_id="c"),
        time_step_ns=FRAME_NS,
    )
    return {
        "task": "audio.speech_to_text",
        "backend": "b",
        "fixture": "u1",
        "port": "transcript",
        "device": "cpu",
        "type": "transcript@3",
        "bytes": input_identity(value),
        "close": content_identity(value, identity_policy("close")).identity,
        "form": noise.encode(wire_form(value)),
    }


@pytest.mark.parametrize(("frames", "flagged"), [(1, False), (2, True)])
def test_a_transcript_is_flagged_only_beyond_one_frame(frames: int, flagged: bool) -> None:  # noqa: FBT001
    """Word spans one frame apart are within the transcript's tolerance; two frames apart are flagged."""
    noise = _module()
    left = _document(noise, [_transcript_record(noise, FRAME_NS)], {})
    right = _document(noise, [_transcript_record(noise, FRAME_NS * (1 + frames))], {})
    [row] = [line for line in noise.table(left, right) if line.startswith("| transcript@3")]
    assert ("FLAG" in row) is flagged


def test_file_backed_samples_are_not_in_the_stored_row() -> None:
    """A sample read from a file has no stored digest: its bytes are written on each host afresh."""
    noise = _module()
    stored = noise.stored_digests(noise.load_config())
    close = identity_policy("close")
    kept = []
    for tag in close.types:
        [cls] = [c for c in WIRE_FORMATS.values() if type_tag(c) == tag]
        for i, value in enumerate(noise._samples(cls.__name__)):  # noqa: SLF001 - the samples the row reads
            kept.append(f"{tag}:sample-{i}" in stored)
            assert (f"{tag}:sample-{i}" in stored) is (source_identity(value) is None), (tag, i)
    assert any(kept) and not all(kept)


def test_the_table_names_reuse_as_the_digest_share_and_a_one_frame_move_as_a_miss() -> None:
    """The header calls the `close` column reuse's digest share; the table says a one-frame move misses."""
    noise = _module()
    lines = noise.table(_document(noise, [], {}), _document(noise, [], {}))
    assert "close digest share (reuse)" in lines[0]
    assert any("within tolerance for comparison but a miss for reuse, never a wrong hit" in line for line in lines)
