"""The device memory `text.pii_spans` holds on a real card, per backend, written as evidence.

`PII_SPANS_BACKEND` names the backend (`transformers` or `vllm`) and `PII_SPANS_PEAK` the JSON file the figures are
written to; unset, the test skips (the ORCD step sets both and samples the card's used memory around the run). The
figures are the largest request peak the worker reports, which a server backend does not (None), and the texts run.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
import senselab._api.modules  # noqa: F401 - declares the backends
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import PlainText
from senselab_core.runtime import request_reports
from senselab_core.testing.workers import RealWorkers

BACKEND, PEAK = "PII_SPANS_BACKEND", "PII_SPANS_PEAK"
TEXTS = {
    "short": "My name is Margaret Hollis and you can reach me on 617-555-0142.",
    "long": "The meeting ran long. " * 400 + "Call Dana Wu on 617-555-0142.",
}
"""One sentence and the longest text of the edge test, about 2 400 tokens."""
PARAMS: dict[str, Any] = {"profile": packaged_profile().model_dump(mode="json"), "family": None}


@pytest.mark.env
@pytest.mark.model
@pytest.mark.gpu
def test_pii_spans_device_memory_is_recorded(real_worker: RealWorkers) -> None:
    """Each text is answered on the pinned model; the worker's request peaks are written beside the texts run."""
    backend, out = os.environ.get(BACKEND), os.environ.get(PEAK)
    if not backend or not out:
        pytest.skip(f"set {BACKEND} and {PEAK}; the ORCD step does")
    client = real_worker("text.pii_spans", backend)
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == backend)
    peaks: dict[str, int | None] = {}
    for name, text in TEXTS.items():
        item = {"id": name, "inputs": {"text": PlainText(content=text).model_dump()}}
        with request_reports.collected() as reports:
            [result] = client.run([item], {**PARAMS, "backend_params": spec.params().model_dump(mode="json")})
        assert "outputs" in result, result.get("error")
        measured = [r.device[0] for r in reports if r.device is not None]
        peaks[name] = max(measured) if measured else None
    Path(out).write_text(json.dumps({"backend": backend, "request_peak_bytes": peaks}, indent=1, sort_keys=True))
