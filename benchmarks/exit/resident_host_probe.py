"""Two host models through a pool class capped for one, on one GPU: each load evicts the other and keeps nothing.

Usage: `resident_host_probe.py --profile PROFILE --work DIR --out OUT.json [--cycles K]`. Model 0 is the catalogue
default of `audio.speech_to_text`; model 1 a whisper near its size, added to this process's catalogue with its license
(`SECOND`). Each loads once through `SenselabHost` to measure its charge; the class its calls are placed on
(`placement_of`) is capped at `FITS_ONE` times the larger, so one fits and two do not. A pool of that class served on
this process's threads (`testing.pools.served`) calls model 1 alone, then K rounds of model 0 and model 1
(`resident_cycles`), each on a wav of its own. The verdict is `resident_verdict`.
"""

import argparse
import dataclasses
import json
import math
import wave
from pathlib import Path

from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime.call import TaskCall, packaged, placement_of, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import resident_cycles, resident_verdict, served

TASK, BACKEND = "audio.speech_to_text", "transformers"
FITS_ONE = 1.5  # invariant: a cap strictly between one model's bytes and two models'
RATE, SECONDS = 16_000, 2  # invariant: whisper's input rate; two seconds clear the backend's minimum input
SECOND = {
    "id": "distil-whisper/distil-large-v3",
    "revision": "8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5",
    "tasks": [TASK],
    "backends": [BACKEND],
    "stacks": [BACKEND],
    "default_for": [],
    "license": {
        "expression": "MIT",
        "source": "distil-whisper/distil-large-v3 README.md at 8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5",
        "verified": {"date": "2026-12-07", "how": "hf-card"},
        "gated": False,
    },
}
"""Model 1: 756,405,760 parameters to model 0's 808,878,080 (hub safetensors totals), so the two charges are near."""


def tone(path: Path, step: int) -> Path:
    """Write a mono 16-bit wav at `RATE` of a tone whose pitch is the step's, so each step's input is its own."""
    pitch = 220 + 5 * step
    frames = b"".join(
        int(8000 * math.sin(2 * math.pi * pitch * i / RATE)).to_bytes(2, "little", signed=True)
        for i in range(RATE * SECONDS)
    )
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(frames)
    return path


def main() -> int:
    """Run the probe and write its record; return 0 when it passes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=8)
    args = parser.parse_args()
    real = packaged()
    entries = [e.model_dump(mode="json") for e in real.catalogue.entries]
    use_packaged(dataclasses.replace(real, catalogue=Catalogue.model_validate({"entries": [*entries, SECOND]})))
    profile = ExecutionProfile.load(args.profile)
    refs = [real.catalogue.default(TASK).ref, ModelRef.parse(f"{SECOND['id']}@{SECOND['revision']}")]
    named = [f"{r.id}@{r.ref}" for r in refs]
    backend = next(b for b in real.registry.backends(TASK) if b.name == BACKEND)
    placed = placement_of(TASK, refs[0], profile)
    charges = []
    for ref in refs:
        model = ResolvedModel(ref=ref, identity=ref.ref)
        env = real.open_env(backend, profile, placed.device)
        provider = SenselabHost()
        loaded = provider.load(Loader(backend, env, model, placed.device, profile).spec, None)
        charges.append(provider.measure(loaded).device)
        provider.close(loaded)
    cap = int(FITS_ONE * max(charges))
    capped = ExecutionProfile.load(
        args.profile, {"resource_classes": {placed.resource_class: {"memory_cap_bytes": cap}}}
    )
    args.work.mkdir(parents=True, exist_ok=True)

    def step_call(model: int, step: int) -> TaskCall:
        audio = tone(args.work / f"step-{step}.wav", step)
        return TaskCall.model_validate({"task": TASK, "inputs": {"audio": str(audio)}, "model": named[model]})

    with served(args.work / "pool", capped, workers=0) as (session, pool):
        pool.serve(placed.resource_class)
        record = resident_cycles(session, pool, step_call, args.cycles)
    record.update(models=named, charges=charges, cap=cap, resource_class=placed.resource_class, cycles_run=args.cycles)
    checks = {
        "the cap fits one model and not two": max(charges) <= cap < sum(charges),
        **resident_verdict(record, charges),
    }
    record["checks"], record["pass"] = checks, all(checks.values())
    args.out.write_text(json.dumps(record, indent=2))
    print(
        json.dumps({"pass": record["pass"], "failed": [k for k, v in checks.items() if not v], "checks": len(checks)})
    )
    return 0 if record["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
