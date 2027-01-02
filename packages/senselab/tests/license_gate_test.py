"""The models and tools a run refuses for their license, the setting that allows them, and what the results record."""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.reference._catalog import task_entry
from senselab.reference._render import models_page
from senselab.reference._site import task_page
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.layout import LayoutDataset
from senselab_core.runtime.license_gate import judge, refusal_text
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, license_class
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

pytestmark = pytest.mark.logic

BACKENDS = {(b.task, b.name): b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)}
NON_COMMERCIAL = {
    "nyralabs/CrisperWhisper2.0_turbo",
    "nvidia/diar_sortformer_4spk-v1",
    "facebook/mms-1b-all",
    "py-feat/face_multitask_v2",
    "coml/VTC-2",
}
ENCODER = "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt"
EMOTIEFF = (
    "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/"
    "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
)
UNKNOWN = {
    "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes",
    "Qwen/Qwen3-Embedding-0.6B",
    "microsoft/harrier-oss-v1-270m",
    "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt",
    "https://github.com/bshall/knn-vc/releases/download/v0.1/g_02500000.pt",
    "Tau-J/RTMPose",
    "akhaliq/RetinaFace-R50",
    "j-hartmann/emotion-english-distilroberta-base",
    "pyannote/brouhaha",
    ENCODER,
    EMOTIEFF,
    "drivendata/pasketti-word",
    "drivendata/pasketti-phonetic",
    "facebook/sam3",
    "opencv/face_detection_yunet",
    "opencv/face_recognition_sface",
    "py-feat/retinaface_r34",
    "nvidia/gliner-PII",
    "sentence-transformers/all-MiniLM-L6-v2",
    "speechbrain/sepformer-wham16k-enhancement",
    "stanfordnlp/stanza-en",
    "superb/wav2vec2-base-superb-er",
}
REFUSED = [(name, "non-commercial") for name in sorted(NON_COMMERCIAL)] + [
    (name, "unknown") for name in sorted(UNKNOWN)
]
DEFAULTS = {
    "audio.convert_voice",
    "audio.scene_quality",
    "audio.turn_taking",
    "audio.vocal_affect",
    "video.face_embeddings",
    "video.facial_affect",
    "video.track_people",
}


def _policy(*accept: str) -> LicensePolicy:
    return LicensePolicy(accept=frozenset(accept))


def _entry(name: str) -> CatalogueEntry:
    (found,) = [e for e in CATALOGUE.entries if e.id == name]
    return found


def _use_of(name: str) -> tuple[BackendSpec, ResolvedModel | None]:
    """Return a backend that loads the model `name`, and the model to call it with: `name`, or none for a companion."""
    entry = _entry(name)
    if entry.tasks:
        model = ResolvedModel(ref=entry.ref, identity=entry.revision, license=entry.license)
        return BACKENDS[entry.tasks[0], entry.backends[0]], model
    return next(b for b in BACKENDS.values() for c in b.companions if c.model.id == name), None


def _refused(policy: LicensePolicy, backend: BackendSpec, model: ResolvedModel | None) -> dict[str | None, str]:
    params = REGISTRY.spec(backend.task).params.model_construct()
    return {r.name: r.why for r in judge(policy, backend, params, model, CATALOGUE).refused}


def _recording(tmp_path: Path) -> LayoutDataset:
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    return sl.Dataset.layout(tmp_path / "bids")


def test_the_packaged_models_refused_by_default_are_these() -> None:
    """Every other model of the catalogue runs."""
    classes = {e.id: license_class(e.license, e.unclear) for e in CATALOGUE.entries}
    assert {name: kind for name, kind in classes.items() if kind} == dict(REFUSED)


@pytest.mark.parametrize(("name", "kind"), REFUSED)
def test_each_is_refused_until_its_name_its_class_or_all_is_accepted(name: str, kind: str) -> None:
    """The refusal gives the model, its license, the address of the terms and the line that allows it."""
    backend, model = _use_of(name)
    entry = _entry(name)
    why = _refused(LicensePolicy(), backend, model)[name]
    host = "https://huggingface.co/" if entry.ref.source == "hf" else ""
    assert entry.license.expression in why and f"Terms: {host}{name}" in why
    for accepted in (name, kind, "all"):
        assert name not in _refused(_policy(accepted), backend, model)
    other = "unknown" if kind == "non-commercial" else "non-commercial"
    assert name in _refused(_policy(other), backend, model)


def test_a_known_license_with_unclear_terms_is_shown_as_it_is() -> None:
    """The license stays what the publisher states; the reason names the training data."""
    for name, data in (
        ("speechbrain/sepformer-wham16k-enhancement", "WHAM!"),
        ("superb/wav2vec2-base-superb-er", "IEMOCAP"),
    ):
        why = _refused(LicensePolicy(), *_use_of(name))[name]
        assert "license Apache-2.0; its card names the training data" in why and data in why


def test_a_license_with_conditions_on_use_says_so_in_the_class_of_the_unclear_ones() -> None:
    """The SAM License allows commercial use and sets conditions on use, as OpenRAIL does."""
    for name in ("facebook/sam3", "pyannote/brouhaha"):
        entry = _entry(name)
        why = _refused(LicensePolicy(), *_use_of(name))[name]
        assert license_class(entry.license, entry.unclear) == "unknown"
        assert f"has conditions on use: license {entry.license.expression}; " in why and "unclear" not in why
    sam = _entry("facebook/sam3")
    assert sam.unclear is None and sam.license.commercial_use == "yes"


def test_the_terms_vtc_takes_from_its_base_are_read_before_it_is_downloaded() -> None:
    """The refusal comes at planning; it names commercial and clinical use, surveillance, and the base's license."""
    why = _refused(LicensePolicy(), *_use_of("coml/VTC-2"))["coml/VTC-2"]
    for said in (
        "states no license of its own",
        "BabyHuBERT",
        "https://osf.io/b79v4",
        "forbids commercial use and surveillance",
        "not designed or validated for clinical use",
    ):
        assert said in why, said


def test_a_tool_that_is_non_commercial_is_refused_by_its_backends_name() -> None:
    """OpenSMILE is the one; its backend loads no model."""
    found = {b.name for b in BACKENDS.values() if b.name in _refused(LicensePolicy(), b, None)}
    assert found == {"opensmile"}
    opensmile = BACKENDS["audio.voice_features", "opensmile"]
    assert "opensmile (LicenseRef-audEERING-Research" in _refused(LicensePolicy(), opensmile, None)["opensmile"]
    for accepted in ("opensmile", "non-commercial", "all"):
        assert not _refused(_policy(accepted), opensmile, None)
    assert _refused(_policy("unknown"), opensmile, None)


def test_a_model_without_a_record_is_refused_and_allowed_with_one_line() -> None:
    """A model of the user's own is unknown to senselab; the text holds the line with its id."""
    backend, _ = _use_of("pyannote/brouhaha")
    own = ResolvedModel(ref=ModelRef.parse(f"me/mine@{'a' * 40}"), identity="a" * 40, license=None)
    refused = judge(LicensePolicy(), backend, REGISTRY.spec(backend.task).params(), own, CATALOGUE).refused
    text = refusal_text(sl.RunConfig(), refused)
    assert "senselab has no license record of it" in text and 'LicensePolicy(accept={"me/mine"})' in text
    assert not _refused(_policy("me/mine"), backend, own)


def test_the_line_to_copy_names_all_that_is_refused_beside_what_is_accepted() -> None:
    """The face backend has two refused models; one line allows both and keeps what was accepted before."""
    backend, model = _use_of("py-feat/face_multitask_v2")
    policy = _policy("pyannote/brouhaha")
    refused = judge(policy, backend, REGISTRY.spec(backend.task).params(), model, CATALOGUE).refused
    line = '{"py-feat/face_multitask_v2", "py-feat/retinaface_r34", "pyannote/brouhaha"}'
    assert line in refusal_text(sl.RunConfig(licenses=policy), refused)


def _refusal_line(config: sl.RunConfig) -> str:
    """Return the last line of what refuses the Brouhaha model under `config`."""
    backend, model = _use_of("pyannote/brouhaha")
    params = REGISTRY.spec(backend.task).params()
    refused = judge(config.license_policy, backend, params, model, CATALOGUE).refused
    return refusal_text(config, refused).splitlines()[-1]


def test_the_line_pasted_under_the_default_config_only_allows_what_was_refused() -> None:
    """It is a whole line; the config it sets differs from the default in `accept` alone."""
    with sl.use(config=sl.RunConfig()):
        line = _refusal_line(sl.RunConfig())
        found = eval(line, {"sl": sl}).session.config  # noqa: S307 - the line a user is told to paste
    assert found.licenses == _policy("pyannote/brouhaha")
    assert replace(found, licenses=None) == sl.RunConfig()


def test_the_whole_line_comes_with_what_to_do_when_a_run_config_is_set() -> None:
    """A run given the default config in a session with its own prints the whole line, which would replace that one."""
    backend, model = _use_of("pyannote/brouhaha")
    refused = judge(LicensePolicy(), backend, REGISTRY.spec(backend.task).params(), model, CATALOGUE).refused
    said = refusal_text(sl.RunConfig(), refused).splitlines()[-2]
    assert "if you have set a run config, add this `accept` to its `LicensePolicy` instead" in said


@pytest.mark.parametrize("setting", ["verify", "identity_policy", "refuse", "unlicensed_hits"])
def test_the_line_for_a_config_of_the_users_own_is_accept_alone(setting: str) -> None:
    """Set in the user's own policy it allows the model, and every other setting stays."""
    with sl.use(config=sl.RunConfig()):
        own = {
            "verify": sl.RunConfig(verify=0.5),
            "identity_policy": sl.use(identity_policy="bytes").session.config,
            "refuse": sl.RunConfig(
                licenses=LicensePolicy(refuse=frozenset({"GPL-3.0-only"}), accept=frozenset({"o/m"}))
            ),
            "unlicensed_hits": sl.RunConfig(licenses=LicensePolicy(allow_unlicensed_hits=True)),
        }[setting]
    assert own is not None
    line = _refusal_line(own)
    assert line.startswith("accept={")
    changed = eval(f"dict({line})", {})  # noqa: S307 - the part a user is told to set
    policy = replace(own.license_policy, **changed)
    assert policy.accept == own.license_policy.accept | {"pyannote/brouhaha"}
    assert replace(policy, accept=own.license_policy.accept) == own.license_policy
    backend, model = _use_of("pyannote/brouhaha")
    assert "pyannote/brouhaha" not in _refused(policy, backend, model)


def test_a_call_that_is_refused_keeps_the_line_to_copy_on_its_own() -> None:
    """The envelope of a call joins the lines of other errors, not of this one."""
    with pytest.raises(ApiError) as raised:
        sl.audio.scene_quality(Audio.from_array(numpy.zeros((1, 16000), dtype=numpy.float32), 16000))
    assert raised.value.envelope.code == "license_refused"
    assert str(raised.value).splitlines()[-1] == _refusal_line(sl.RunConfig())


def test_a_text_is_not_a_set_of_names() -> None:
    """`accept="all"` would be read letter by letter."""
    with pytest.raises(TypeError, match="set of names"):
        LicensePolicy(accept="all")  # type: ignore[arg-type]


def test_planning_warns_and_running_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    """`plan` returns the plan with a warning, `explain` says it, and neither the run nor the call writes a thing."""
    dataset, store = _recording(tmp_path), tmp_path / "store"
    profile = ExecutionProfile.load().model_copy(update={"stack_preferences": {"audio.voice_features": ("opensmile",)}})
    with pytest.warns(UserWarning, match="will be refused by its license policy"):
        planned = sl.plan(sl.audio.VoiceFeatures(), dataset, execution=profile)
    assert "Allowed for audio.voice_features: praat" in planned.explain()
    with pytest.raises(LicenseRefused, match='accept={"opensmile"}'):
        planned.run(store=store)
    assert not store.exists()
    with pytest.raises(LicenseRefused, match="opensmile"):
        sl.run(sl.audio.VoiceFeatures(), dataset, execution=profile)
    accepting = sl.RunConfig(licenses=_policy("opensmile"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not sl.plan(sl.audio.VoiceFeatures(), dataset, execution=profile, config=accepting).refusals


def test_the_docs_name_what_is_refused_and_where_the_default_is() -> None:
    """The models page has a line to allow each; a task's page names its refused models and tools."""
    page = models_page()
    table = page[page.index("## Refused by default") :]
    for name in (*NON_COMMERCIAL, *UNKNOWN, "opensmile"):
        assert f'accept={{"{name}"}}' in table
    assert table.count("sl.use(") == len(REFUSED) + 1
    assert "Refused until you allow it, for its license: `opensmile`" in task_page(task_entry("audio.voice_features"))
    assert "Refused until" not in task_page(task_entry("audio.speaker_similarity"))


def test_the_tasks_whose_default_model_is_refused() -> None:
    """These do not run until the user allows a model; a change here belongs in the changelog."""
    found = set()
    for spec in REGISTRY.tasks():
        for entry in CATALOGUE.entries:
            if spec.name in entry.default_for:
                model = ResolvedModel(ref=entry.ref, identity=entry.revision, license=entry.license)
                backend = next(name for name in entry.backends if (spec.name, name) in BACKENDS)
                if _refused(LicensePolicy(), BACKENDS[spec.name, backend], model):
                    found.add(spec.name)
    assert found == DEFAULTS


def test_a_refused_run_writes_no_file_but_the_header_in_a_chosen_store(tmp_path: Path) -> None:
    """Planning lays the store out; neither `sl.run` nor the plan's own run writes more than that."""
    store = tmp_path / "chosen"
    refused = sl.audio.Enhance(model=sl.audio.enhance.models.SepFormer)
    with sl.use(store=store):
        with pytest.raises(LicenseRefused):
            sl.run(refused, _recording(tmp_path))
        with pytest.warns(UserWarning, match="refused"):
            planned = sl.plan(refused, sl.Dataset.layout(tmp_path / "bids"))
        with pytest.raises(LicenseRefused):
            planned.run()
    assert [p.name for p in store.rglob("*") if p.is_file()] == ["pydra-store.json"]


def test_no_model_offers_a_choice_of_licenses() -> None:
    """`license_class` does not judge each license of an `OR`; one of two refused licenses would be allowed."""
    offered = {e.id: e.license.expression for e in CATALOGUE.entries if " or " in e.license.expression.lower()}
    assert offered == {}
