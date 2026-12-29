"""Injected per-item faults and audio checks shared by the isolated backends; imports numpy and `senselab_worker`."""

import hashlib
import importlib.util
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.container import UnreadableContainer
from senselab_worker.digest import COMMIT_HEX, SHA256_HEX
from senselab_worker.fake import FakeFaults
from senselab_worker.faults import ContentFault, ResourceFault
from senselab_worker.units import NS_PER_S


def absent(cause: str) -> dict[str, Any]:
    """Return the wire form of an output the input cannot give, for the content `cause`."""
    return {"format": "absent@1.0", "cause_class": "content", "cause": cause, "source": None}


NOT_REQUESTED = absent("not-requested")
"""The wire form of an output the call did not ask for: one of a task's outputs that a param chooses between."""
UNREADABLE = absent("unreadable")
"""The wire form of each output of an item whose file is no video (`per_item`)."""


def clamp_ns(start_s: float | None, end_s: float | None, floor_ns: int, duration_ns: int) -> tuple[int, int]:
    """Return `(start, end)` in ns of a timed stamp in seconds, inside `[floor_ns, duration_ns]` and ordered.

    A missing start is `floor_ns`; a missing end is `duration_ns`.
    """
    start = min(duration_ns, max(floor_ns, floor_ns if start_s is None else round(start_s * NS_PER_S)))
    end = min(duration_ns, max(start, duration_ns if end_s is None else round(end_s * NS_PER_S)))
    return start, end


def in_seconds(duration_ns: float) -> str:
    """Return a duration as a message gives it, such as `60 s` or `0.025 s`."""
    return f"{duration_ns / NS_PER_S:.6g} s"


def raise_injected(item_id: str, faults: FakeFaults) -> None:
    """Raise the content or resource fault `faults` injects for `item_id`, if any."""
    if item_id in faults.fail_items:
        raise ContentFault(f"injected failure for item {item_id}")
    if item_id in faults.oom_items:
        raise ResourceFault(f"injected out of memory for item {item_id}")


def per_item(
    items: list[dict[str, Any]],
    faults: FakeFaults,
    outputs: Callable[[dict[str, Any]], dict[str, Any]],
    of_file: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Return one `{"outputs": outputs(item)}` per item, or its `{"error": exception}`; faults are injected first.

    A task that reads a container names its output ports in `of_file`. Each is `UNREADABLE` for an item whose file is
    none (`UnreadableContainer`), which is a result and not a failure.
    """
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            raise_injected(item["id"], faults)
            results.append({"outputs": outputs(item)})
        except UnreadableContainer as exc:
            results.append({"outputs": dict.fromkeys(of_file, UNREADABLE)} if of_file else {"error": exc})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def mono_samples(
    item: dict[str, Any], faults: FakeFaults, rate: int, who: str, min_input_ns: int | None = None
) -> tuple[numpy.ndarray, str]:
    """Return the item's mono float32 samples and its clock id, or raise its content or resource fault.

    The item's audio is a wire form. `who` names the backend in the message; `rate` is the sampling rate it takes and
    `min_input_ns` the shortest input it accepts, its declared `BackendSpec.min_input_ns`.
    """
    raise_injected(item["id"], faults)
    return mono_check(*wire_audio(item["inputs"]["audio"]), rate, who, min_input_ns)


def wire_audio(wire: Mapping[str, Any]) -> tuple[numpy.ndarray, float, str]:
    """Return `(samples (channels, n), sampling_rate, clock_id)` of an `audio@5.0` wire form."""
    group = wire["groups"]["audio"]
    return numpy.asarray(group["data"]), float(group["sampling_rate"]), str(wire["anchor"]["clock_id"])


def refuse_other_form(who: str, channels: int, sampling_rate: float, rate: float | None = None) -> None:
    """Refuse audio of more than one channel or at another rate than `rate`, None for any, naming the steps to `who`.

    Raises:
        ContentFault: it is of another form.
    """
    steps = []
    if channels != 1:
        steps.append('signal.channels with op="mean", or op="select" if each channel holds one speaker')
    if rate not in (None, sampling_rate):
        steps.append(f"signal.resample with target_rate={rate:g}")
    if steps:
        takes = "mono audio" if rate is None else f"mono audio at {rate:g} Hz"
        got = f"{channels} channel{'' if channels == 1 else 's'} at {sampling_rate:g} Hz"
        raise ContentFault(f"{who} takes {takes}, got {got}. Before it, use {', and '.join(steps)}")


def mono_check(  # noqa: PLR0913 - the audio's three parts, the rate and name the backend takes, and its minimum
    samples: numpy.ndarray, sampling_rate: float, clock_id: str, rate: int, who: str, min_input_ns: int | None = None
) -> tuple[numpy.ndarray, str]:
    """Return the mono float32 samples and clock id, or raise a content fault.

    The fault is for stereo, a rate other than `rate`, or fewer than `min_input_ns` of audio.
    """
    refuse_other_form(who, samples.shape[0], sampling_rate, rate)
    if min_input_ns is not None and samples.shape[1] * NS_PER_S < min_input_ns * rate:
        raise ContentFault(
            f"{who} needs at least {in_seconds(min_input_ns)} of audio, "
            f"got {in_seconds(samples.shape[1] * NS_PER_S / rate)}"
        )
    return samples[0].astype(numpy.float32), clock_id


def init_model(init: Mapping[str, Any], keys: Collection[str], who: str) -> Mapping[str, Any] | None:
    """Return the pinned hub model a worker's `init` names; None under `"stub": True`.

    `keys` are the init keys the backend `who` takes.

    Raises:
        ValueError: on an unknown key, a model that is not a hub model pinned by its 40-hex commit, one without the
            `dtype` it is run in, or both `stub` and `model`.
    """
    unknown = sorted(init.keys() - set(keys))
    if unknown:
        raise ValueError(f"{who} init takes only {sorted(keys)}, got {unknown}")
    model = init.get("model")
    if init.get("stub"):
        if model is not None:
            raise ValueError(f"{who} init takes `stub` or `model`, not both")
        return None
    if not isinstance(model, dict) or model.get("source") != "hf":
        raise ValueError(f"{who} loads a hub model, got {model!r}")
    if not COMMIT_HEX.fullmatch(str(model.get("identity"))):
        raise ValueError(f"a model is loaded by its 40-hex commit, never a ref: {model.get('identity')!r}")
    if not isinstance(init.get("dtype"), str):
        raise ValueError(f"{who} runs a model in the dtype its backend declares, and init names none")
    return model


def init_companion(init: Mapping[str, Any], role: str, who: str) -> Mapping[str, str]:
    """Return the companion model a worker's `init` names for `role`: its `id` and its `identity`, a commit or a sha256.

    Raises:
        ValueError: it names none for `role`, or one that is not pinned.
    """
    found = init.get("companions", {}).get(role)
    pin = {"hf": COMMIT_HEX, "url": SHA256_HEX, "package": SHA256_HEX}.get(found["source"]) if found else None
    if not found or pin is None or not pin.fullmatch(str(found.get("identity"))):
        raise ValueError(f"{who} loads its {role} from the pinned companion init names, got {found!r}")
    return {"id": str(found["id"]), "identity": str(found["identity"])}


def check_packaged(companion: Mapping[str, str]) -> Path:
    """Return the installed file that `companion` (`init_companion`) names, the pinned one, importing nothing.

    Raises:
        ValueError: no installed package holds the file, or its sha256 is another; the message names both digests.
    """
    package, _, inside = companion["id"].partition("/")[2].partition("/")
    spec = importlib.util.find_spec(package)
    folders = [] if spec is None else spec.submodule_search_locations or []
    path = next((path for folder in folders if (path := Path(folder, inside)).is_file()), None)
    if path is None:
        raise ValueError(f"no installed package holds {companion['id']}")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != companion["identity"]:
        raise ValueError(f"{path.name} has sha256 {found}, not the pinned {companion['identity']}")
    return path


def max_new_tokens_params(given: Mapping[str, Any], default: int) -> dict[str, Any]:
    """Return the tuning of a generating backend: `given` over `{"max_new_tokens": default}`, checked.

    Raises:
        ValueError: on a backend param other than `max_new_tokens`, or a `max_new_tokens` that is no integer of at
            least 1.
    """
    known = ["max_new_tokens"]
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: {known}")
    tuning = {"max_new_tokens": default} | dict(given)
    if (
        isinstance(tuning["max_new_tokens"], bool)
        or not isinstance(tuning["max_new_tokens"], int)
        or tuning["max_new_tokens"] < 1
    ):
        raise ValueError(f"max_new_tokens is an integer of at least 1, got {tuning['max_new_tokens']!r}")
    return tuning
