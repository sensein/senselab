"""Worker of backend `yamnet` of `audio.classify`: YAMNet's score of each of its 0.96 s frames, in an isolated env.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form per item, a row per frame of the model and a column per AudioSet label, or one typed
fault. The frames are the model's own: its window and hop are not params. Imports are stdlib, numpy and
`senselab_worker`; `tensorflow` and `huggingface_hub` load when the model is built.
"""

import csv
import hashlib
import io
import tarfile
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_precision
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.classify.common import scores_wire
from senselab.item_faults import init_model, mono_samples
from senselab.label_names import check_names

WORKER_MODULE = "senselab.audio.tasks.classify.yamnet"
MODEL_ID = "jh4574/yamnet"
ARCHIVE = "yamnet_1.tar"
EXPECTED_RATE = 16_000
SAMPLE_NS = NS_PER_S // EXPECTED_RATE
PATCH_NS = 960_000_000
HOP_NS = 480_000_000
PATCH_SAMPLES = PATCH_NS // SAMPLE_NS
HOP_SAMPLES = HOP_NS // SAMPLE_NS
STFT_OVERLAP_SAMPLES = 15 * EXPECTED_RATE // 1000
"""The 25 ms spectrogram window less its 10 ms hop: samples the last spectrogram frame of a patch reaches past it."""
MIN_SAMPLES = PATCH_SAMPLES + STFT_OVERLAP_SAMPLES
"""The audio one frame needs, 0.975 s; the model pads shorter audio to it."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
STUB_LABELS = 3
FILES: Final = {
    "assets/yamnet_class_map.csv": "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
    "saved_model.pb": "672af6e1e34fe15a42d45d70217fd39f97e10aef9b0effbf9b0bf7826fccd462",
    "variables/variables.data-00000-of-00001": "d6753f22f173b2a8b1ce78918eaae79bf0a41ca61f4cfe9a1b948c97ff094ddc",
    "variables/variables.index": "0bc2ca10e56e8a71b96a2cad26adbbabff927e9344fbd2df8ae7275ddf76ae1e",
}  # invariant: the sha256 of each file of the pinned archive, the catalogue's `files` for this model


def frame_count(samples: int) -> int:
    """Return the frames YAMNet gives `samples` samples: one patch, then one per hop, the audio padded to the last."""
    return 1 + -(-max(0, samples - MIN_SAMPLES) // HOP_SAMPLES)


def class_names(text: str) -> tuple[str, ...]:
    """Return the `display_name` column of the class map `text`, in index order.

    Raises:
        ValueError: on a map without the column, or with a name twice.
    """
    reader = csv.DictReader(io.StringIO(text))
    if "display_name" not in (reader.fieldnames or ()):
        raise ValueError(f"the class map has no display_name column, only {reader.fieldnames}")
    rows = sorted(reader, key=lambda row: int(row["index"]))
    return check_names([row["display_name"] for row in rows], "the class map")


def unpack(archive: Path, target: Path) -> Path:
    """Unpack the tar `archive` under `target` and return the directory holding its `saved_model.pb`.

    Raises:
        tarfile.TarError: a member lies outside `target` or is a link out of it; nothing outside is written.
        ValueError: the archive holds no `saved_model.pb`.
    """
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    found = sorted(target.rglob("saved_model.pb"))
    if not found:
        raise ValueError(f"{archive.name} holds no saved_model.pb")
    return found[0].parent


def verify_files(root: Path, expected: Mapping[str, str]) -> None:
    """Check each file of `expected` (name under `root` to sha256) is there with that digest.

    Raises:
        ValueError: a file is missing or its digest differs; the load must not run on it.
    """
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"{name} is missing from the archive")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} is not the pinned file: its sha256 differs from the catalogue's")


class StubModel:
    """The fake stack's model: scores derived from the samples, one row per frame of the real model's count."""

    names = tuple(f"stub_{i}" for i in range(STUB_LABELS))

    def scores(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `(frame_count, STUB_LABELS)` probabilities seeded by the digest of `samples`."""
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).random((frame_count(samples.size), STUB_LABELS)).astype(numpy.float32)


class Yamnet:
    """The pinned YAMNet saved model, unpacked from its hub archive into a directory it keeps until the process ends."""

    def __init__(self, model: dict[str, Any], dtype: str) -> None:
        """Download the archive at the commit `model["identity"]`, unpack it and load it with its class names."""
        import tensorflow as tf  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above

        archive = hf_hub_download(str(model["id"]), ARCHIVE, revision=str(model["identity"]))
        self._directory = tempfile.TemporaryDirectory(prefix="senselab-yamnet-")
        root = unpack(Path(archive), Path(self._directory.name))
        verify_files(root, FILES)
        weights = tf.train.load_checkpoint(str(root / "variables" / "variables")).get_variable_to_dtype_map()
        check_precision((t.name for t in weights.values() if t.is_floating), dtype, str(model["id"]))
        self._tf = tf
        self.model = tf.saved_model.load(str(root))
        self.names = class_names(Path(self.model.class_map_path().numpy().decode("utf-8")).read_text("utf-8"))

    def scores(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's `(frames, labels)` float32 scores of `samples`."""
        scores, _, _ = self.model(self._tf.constant(samples, dtype=self._tf.float32))
        return scores.numpy()  # type: ignore[no-any-return]


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or YAMNet."""

    model: Any  # noqa: ANN401 - a StubModel or a Yamnet


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), or `"stub": True` for the
    stub model; it may hold `device` and `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "yamnet")
    return State(StubModel() if model is None else Yamnet(dict(model), str(init["dtype"])))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scores": <intervals@3.0 wire form>}}` per item, or its typed fault.

    Raises:
        ValueError: on a `win_length_s`, a `hop_length_s` or a backend param; YAMNet's frames are fixed.
    """
    given = [key for key in ("win_length_s", "hop_length_s") if params.get(key) is not None]
    if given or params.get("backend_params"):
        raise ValueError(f"yamnet takes no {given or sorted(params['backend_params'])}: its frames are fixed")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "yamnet")
            scores = state.model.scores(samples)
            duration = samples.size * SAMPLE_NS
            starts = [k * HOP_NS for k in range(len(scores))]
            ends = [max(start, min(start + PATCH_NS, duration)) for start in starts]
            results.append(
                {"outputs": {"scores": scores_wire(starts, ends, scores, state.model.names, clock_id, HOP_NS)}}
            )
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
