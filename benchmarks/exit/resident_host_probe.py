"""Two host models over a resident budget that fits one, on one GPU: the second load evicts the first and frees it.

Usage: `resident_host_probe.py --profile PROFILE --out OUT.json`. The catalogue default of `audio.speech_to_text` loads
twice through `SenselabHost`, as two residencies (`cuda` and `cuda:0`), in this process's pydra `ResidentSet`. The first
loads unbudgeted; the budget is then set, as a pool worker sets it, to one and a half times the first's charged device
bytes, so one fits and two do not. The verdict passes when the second load evicts the first, this process's device
bytes after the eviction are at or below those with the first alone resident (baseline plus one model), and loading the
first again succeeds.
"""

import argparse
import json
import os
from pathlib import Path

from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.vendor.pydra.engine import resident
from senselab_core.vendor.pydra.engine.procgroup import gpu_memory_by_pid
from senselab_core.vendor.pydra.engine.resident import Device, Footprint, ResidentKey

TASK, BACKEND = "audio.speech_to_text", "transformers"
FITS_ONE = 1.5  # invariant: a budget strictly between one model's bytes and two models'


def _device_bytes() -> int:
    held = gpu_memory_by_pid([os.getpid()]) or {}
    return int(held.get(os.getpid(), 0))


def main() -> int:
    """Run the probe and write its record; return 0 when it passes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch  # noqa: PLC0415 - the baseline includes this process's CUDA context

    torch.zeros(1, device="cuda")
    profile = ExecutionProfile.load(args.profile)
    backend = next(b for b in packaged().registry.backends(TASK) if b.name == BACKEND)
    entry = packaged().catalogue.backend_entry(backend)
    assert entry is not None
    model = ResolvedModel(
        ref=ModelRef.parse(f"{entry.id}@{entry.revision}"), identity=entry.revision, license=entry.license
    )
    provider = SenselabHost()
    resident.set_process_device(Device("cuda", 0))
    rs = resident.process_set()

    def take(device: str) -> ResidentKey:
        spec = Loader(backend, packaged().open_env(backend, profile, device), model, device, profile).spec
        key = ResidentKey("provider", provider.name, device)
        rs.get(key, lambda: provider.load(spec, None), close=provider.close, measure=provider.measure)
        rs.release(key)
        return key

    baseline = _device_bytes()
    first = take("cuda")
    charged = rs.footprint(first)
    assert charged is not None and charged.device
    one_model = _device_bytes()
    resident.set_process_budget(Footprint(device=int(charged.device * FITS_ONE)))
    second = take("cuda:0")
    resident_after = [k.spec for k in rs.keys()]
    after_eviction = _device_bytes()
    reload_error = None
    try:
        take("cuda")
    except Exception as exc:  # noqa: BLE001 - recorded as the verdict's failure
        reload_error = repr(exc)
    record = {
        "model": f"{entry.id}@{entry.revision}",
        "charged_device_bytes": charged.device,
        "budget_device_bytes": int(charged.device * FITS_ONE),
        "baseline_bytes": baseline,
        "one_model_bytes": one_model,
        "after_eviction_bytes": after_eviction,
        "resident_after_second": resident_after,
        "resident_after_reload": [k.spec for k in rs.keys()],
        "reload_error": reload_error,
    }
    checks = {
        "second evicts the first": resident_after == [second.spec],
        "device bytes after eviction <= baseline plus one model": after_eviction <= one_model,
        "reload succeeds": reload_error is None,
    }
    record["checks"] = checks
    record["pass"] = all(checks.values())
    args.out.write_text(json.dumps(record, indent=2))
    resident.close_process_set()
    print(
        json.dumps({"pass": record["pass"], "failed": [k for k, v in checks.items() if not v], "checks": len(checks)})
    )
    return 0 if record["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
