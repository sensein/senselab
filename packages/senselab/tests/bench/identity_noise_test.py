"""`benchmarks/identity/noise.py`: the cross-hardware table, its flag and the stored-bytes row."""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.identity_policies import identity_policy

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "benchmarks" / "identity" / "noise.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("identity_noise", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
            _document(noise, [_record(noise, [0.25])], stored), _document(noise, [_record(noise, [near])], stored)
        )
        if line.startswith("| embedding@1")
    ]
    assert row.split(" | ")[1:4] == ["1", "1", "1.000"] and "FLAG" not in row


def test_a_type_over_its_tolerance_is_flagged() -> None:
    """A field differing by more than its `close` tolerance is flagged; so is a structure that differs."""
    noise = _module()
    left = _document(noise, [_record(noise, [0.25]), _record(noise, [0.1], "u2")], {})
    right = _document(noise, [_record(noise, [0.55]), _record(noise, [0.1, 0.2], "u2")], {})
    [row] = [line for line in noise.table(left, right) if line.startswith("| embedding@1")]
    assert "FLAG" in row and "vector: 0.3" in row and "structure differs" in row


def test_stored_digests_are_one_per_grid_and_sample_and_repeat() -> None:
    """The stored-bytes digests cover every `close` grid, relative region included, and are a function of the seed."""
    noise = _module()
    config = noise.load_config()
    first, again = noise.stored_digests(config), noise.stored_digests(config)
    close = identity_policy("close")
    assert first == again
    assert {f"{t}:{f}" for t, h in close.types.items() for f in h.precision} <= set(first)
    relative = [g for h in close.types.values() for g in h.precision.values() if g.relative]
    held = noise._grid_values(relative[0], 1, 64, int(config["seams"]))  # noqa: SLF001 - the seeded values
    assert (numpy.abs(held) > relative[0].step / relative[0].relative).any()
