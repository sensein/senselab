"""Every backend that runs a model declares its precision, and its worker checks the model it built."""

import ast
import functools
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import ResolvedModel
from senselab_core.runtime.call import packaged
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.precision import precision_of

pytestmark = pytest.mark.contract

CHECKS = {"check_module", "check_precision"}

FULL = "float32"
CONV = {"cuda": "float32/tf32-conv", "cpu": FULL}
DECLARED = {
    "audio.speech_to_text/transformers": {"cuda": "float16", "cpu": FULL},
    "audio.speech_to_text/crisperwhisper": {"cuda": "float16", "mps": "float16", "cpu": FULL},
    "audio.speech_to_text/qwen-asr": CONV,
    "audio.speech_to_text/canary-qwen": CONV,
    "audio.align/qwen-aligner": CONV,
    "audio.align/mms": CONV,
    "audio.align/pasketti-phonetic": CONV,
    "audio.diarize/pyannote": {"cuda": FULL, "mps": FULL, "cpu": FULL},
    "audio.diarize/sortformer": CONV,
    "audio.embeddings/speechbrain": {"cuda": "float32/tf32", "mps": FULL, "cpu": FULL},
    "audio.embeddings/transformers": {"cuda": FULL, "cpu": FULL},
    "audio.classify/transformers": CONV,
    "audio.classify/yamnet": {"cpu": FULL},
    "audio.vocal_affect/transformers": CONV,
    "audio.describe/audio-flamingo-3": {"cuda": "bfloat16", "cpu": "float32"},
    "audio.describe/vllm": {"cuda": "bfloat16"},
    "audio.enhance/sepformer": {"cuda": "float32/tf32", "cpu": FULL},
    "audio.enhance/clearvoice": {"cuda": FULL, "cpu": FULL},
    "audio.separate/clearvoice": {"cuda": FULL, "cpu": FULL},
    "audio.scene_quality/brouhaha": {"cuda": FULL, "cpu": FULL},
    "audio.speech_probability/silero": {"cpu": FULL},
    "audio.turn_taking/maai": CONV,
    "audio.speaker_roles/whisper-child-adult": CONV,
    "audio.speaker_roles/vtc": CONV,
    "text.pii_spans/vllm": {"cuda": "bfloat16"},
    "text.pii_spans/transformers": {"cuda": "bfloat16"},
    "text.pii_spans/clairic": {"cuda": "bfloat16"},
    "text.pii_spans/clairic-flash": {"cuda": "bfloat16"},
    "text.pii_spans/gliner": {"cuda": "float32", "cpu": "float32"},
    "text.syntax/spacy": {"cpu": "float32"},
    "text.syntax/stanza": {"cuda": "float32/tf32-conv", "cpu": "float32"},
    "text.decide/clef": {"cuda": "bfloat16"},
    "text.decide/clef-flash": {"cuda": "bfloat16"},
    "text.judge_masking/vllm": {"cuda": "bfloat16"},
    "text.judge_masking/glimmer": {"cuda": "bfloat16"},
    "text.judge_masking/clef": {"cuda": "bfloat16"},
    "text.dialogue_acts/vllm": {"cuda": "bfloat16"},
    "text.classify/transformers": CONV,
    "text.embeddings/transformers": CONV,
    "video.embeddings/transformers": {"cuda": FULL, "cpu": FULL},
    "video.localize_events/vllm": {"cuda": "bfloat16"},
    "video.localize_events/glimmer": {"cuda": "bfloat16"},
    "video.describe_scene/transformers": {"cuda": "bfloat16", "mps": FULL, "cpu": FULL},
    "video.describe_scene/vllm": {"cuda": "bfloat16"},
    "video.facial_affect/emotieff": CONV,
    "video.facial_affect/pyfeat": CONV,
    "video.body_pose/mediapipe": {"cpu": FULL},
    "video.body_pose/movenet": {"cpu": FULL},
    "video.body_pose/rtmw": {"cpu": FULL},
    "video.face_boxes/metrika": CONV,
    "video.face_boxes/retinaface": CONV,
    "video.face_boxes/mediapipe": {"cpu": FULL},
    "video.face_boxes/yunet": {"cpu": FULL},
    "video.face_landmarks/mediapipe": {"cpu": FULL},
    "video.track_people/transformers": {"cuda": "bfloat16"},
    "video.face_embeddings/sface": {"cpu": FULL},
    "video.active_speaker/lr-asd": CONV,
}
"""What each backend runs its model in: a change here changes results, and needs a new backend version."""


def _served() -> list[tuple[BackendSpec, CatalogueEntry]]:
    """Return each backend with each catalogue model that names it for its task."""
    found = packaged()
    return [
        (backend, entry)
        for entry in found.catalogue.entries
        for task in entry.tasks
        for backend in found.registry.backends(task)
        if backend.name in entry.backends
    ]


def _at(config: Any, key: str) -> Any:  # noqa: ANN401 - a JSON value
    """Return the value at the dotted `key` of `config`."""
    return functools.reduce(lambda held, part: held[part], key.split("."), config)


def _source(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None
    return Path(spec.origin)


def _checks(tree: ast.AST) -> bool:
    """Tell whether `tree` calls a precision check."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CHECKS for n in ast.walk(tree))


def test_each_backend_of_a_catalogue_model_records_a_precision() -> None:
    """A call of a catalogue model has a precision on each device of each backend that serves it."""
    served = _served()
    assert served
    for backend, entry in served:
        model = ResolvedModel(ref=entry.ref, identity=entry.revision)
        for device in backend.devices:
            found = precision_of(backend, model, device, packaged().catalogue)
            assert found == (entry.precision.value if entry.precision else backend.precision[device])


def test_the_backends_of_catalogue_models_and_no_others_declare_the_precisions_listed() -> None:
    """A backend no catalogue model names runs none, and declares no precision."""
    registry = packaged().registry
    backends = [b for t in registry.tasks() for b in registry.backends(t.name)]
    declared = {f"{b.task}/{b.name}": dict(b.precision) for b in backends if b.precision}
    assert declared == DECLARED
    assert set(declared) == {f"{backend.task}/{backend.name}" for backend, _ in _served()}


def test_the_recorded_precision_of_the_quantized_model_is_what_its_pinned_config_says() -> None:
    """The catalogue's source keys, read from a copy of the pinned config, give the value it records."""
    (entry,) = [e for e in packaged().catalogue.entries if e.precision]
    pinned = json.loads((Path(__file__).parent / "data" / "quantized_config.json").read_text("utf-8"))
    assert (entry.id, entry.revision) == (pinned["id"], pinned["revision"])
    assert entry.precision is not None
    groups, dtype = (_at(pinned["config"], source.key) for source in entry.precision.source)
    [weights] = {(g["weights"]["type"], g["weights"]["num_bits"]) for g in groups.values()}
    assert weights == ("int", 4) and all(g["input_activations"] is None for g in groups.values())
    assert entry.precision.value == f"w{weights[1]}a{dtype.removeprefix('bfloat')}"


def test_each_worker_with_a_model_checks_the_model_it_built_and_leaves_no_dtype_to_its_library() -> None:
    """A worker calls the precision check, or a senselab module it imports does; no `dtype` of its is `auto`.

    A server's dtype is an argument it attests.
    """
    for backend in {(b.task, b.name): b for b, _ in _served()}.values():
        tree = ast.parse(_source(backend.worker).read_text("utf-8"))
        autos = [
            k
            for k in ast.walk(tree)
            if isinstance(k, ast.keyword) and "dtype" in (k.arg or "")
            if isinstance(k.value, ast.Constant)
        ]
        assert not autos, f"{backend.worker} gives its library a fixed dtype"
        if backend.server is not None:
            assert backend.server.settings["dtype"] == backend.precision["cuda"]
            continue
        shared = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        read = [_source(m).read_text("utf-8") for m in shared if m.startswith("senselab.")]
        assert any(map(_checks, (tree, *map(ast.parse, read)))), f"{backend.worker} checks no precision"
