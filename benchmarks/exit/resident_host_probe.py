"""Two host models over a resident budget that fits one, on one GPU: the second load evicts the first and frees it.

Usage: `resident_host_probe.py --profile PROFILE --out OUT.json`. The catalogue default of `audio.speech_to_text` loads
twice through `SenselabHost`, as two residencies (`cuda` and `cuda:0`), in this process's pydra `ResidentSet`
(`testing.pools.evict_one_of_two`), after one load and close of each, so the baseline holds what the load paths leave
in the process and no model state. The first loads unbudgeted; the budget is then set, as a pool worker sets it, to one
and a half times the first's charged device bytes, so one fits and two do not. The verdict passes when the second load
evicts the first, this process's device bytes after the eviction are at or below those with the first alone resident
(baseline plus one model), torch's allocated bytes after the eviction equal those with the first alone resident (no
state is kept), and the first loads again, evicting the second. Torch's allocator runs with `expandable_segments`
(`testing.pools.with_expandable_segments`, a user's own setting wins), so freed pages of a segment the second model
shares are returned.
"""

import argparse
import json
import os
from pathlib import Path

from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import evict_one_of_two, with_expandable_segments

TASK, BACKEND = "audio.speech_to_text", "transformers"
FITS_ONE = 1.5  # invariant: a budget strictly between one model's bytes and two models'


def main() -> int:
    """Run the probe and write its record; return 0 when it passes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with_expandable_segments(os.environ)
    import torch  # noqa: PLC0415 - the baseline includes this process's CUDA context

    torch.zeros(1, device="cuda")
    profile = ExecutionProfile.load(args.profile)
    backend = next(b for b in packaged().registry.backends(TASK) if b.name == BACKEND)
    entry = packaged().catalogue.backend_entry(backend)
    assert entry is not None
    model = ResolvedModel(
        ref=ModelRef.parse(f"{entry.id}@{entry.revision}"), identity=entry.revision, license=entry.license
    )
    specs = [
        Loader(backend, packaged().open_env(backend, profile, device), model, device, profile).spec
        for device in ("cuda", "cuda:0")
    ]
    record = {"model": f"{entry.id}@{entry.revision}", **evict_one_of_two(SenselabHost(), specs, FITS_ONE)}
    checks = {
        "the first is charged device bytes": bool(record["charged_device_bytes"]),
        "second evicts the first": record["resident_after_second"] == ["1"],
        "device bytes after eviction <= baseline plus one model": record["after_eviction_bytes"]
        <= record["one_model_bytes"],
        "allocated bytes after eviction equal one model's": record["after_eviction_allocated"]
        == record["one_model_allocated"],
        "the first loads again, evicting the second": record["resident_after_reload"] == ["0"],
    }
    record["checks"] = checks
    record["pass"] = all(checks.values())
    args.out.write_text(json.dumps(record, indent=2))
    failed = [k for k, v in checks.items() if not v]
    print(json.dumps({"pass": record["pass"], "failed": failed, "checks": len(checks)}))
    return 0 if record["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
