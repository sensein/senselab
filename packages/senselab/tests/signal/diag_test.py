"""Temporary diagnostic: per-channel gammatone differences across hosts. Removed after one CI run."""

import base64
import json
from pathlib import Path

import numpy
import pytest
from scipy import signal as ss
from senselab.signal.tasks import spectrum as spec
from senselab.signal.tasks.envelope import envelope

MAC = json.loads((Path(__file__).parent / "data" / "diag_mac.json").read_text())


@pytest.mark.logic
def test_diag() -> None:
    """Fail with the per-channel host differences of each variant."""
    rate = 16000.0
    t = numpy.arange(24000) / rate
    rng = numpy.random.default_rng(3)
    x = (0.3 * numpy.sin(2 * numpy.pi * 440 * t) + 0.05 * rng.standard_normal(t.size)).astype(numpy.float32)
    x = x[:8000].astype(numpy.float64)
    table = spec.SETTINGS["audio"]["gammatone"]
    centres = spec.erb_space(table["low_hz"], table["high_hz"], 40)
    rows: dict[str, list[float]] = {"lfilter_ba": [], "tf2sos": [], "analytic_sos": []}
    for c in centres:
        b, a = ss.gammatone(c, "iir", fs=rate)
        for name, y in (
            ("lfilter_ba", ss.lfilter(b, a, x)),
            ("tf2sos", ss.sosfilt(ss.tf2sos(b, a), x)),
            ("analytic_sos", ss.sosfilt(spec.gammatone_sos(c, rate), x)),
        ):
            m = envelope(y[None], rate, "hilbert", None, "linear")[0]
            lvl = m[:8000].reshape(100, 80).mean(axis=1)
            rows[name].append(float((20 * numpy.log10(numpy.maximum(lvl, 1e-7))).mean()))
    lines = []
    for name, vals in rows.items():
        mac = numpy.frombuffer(base64.b64decode(MAC[name]), dtype="<f8")
        d = numpy.abs(numpy.array(vals) - mac)
        lines.append(f"{name} max {d.max():.3e} per-channel " + " ".join(f"{v:.1e}" for v in d))
    pytest.fail("\nCENTRES " + " ".join(f"{c:.0f}" for c in centres) + "\n" + "\n".join(lines))
