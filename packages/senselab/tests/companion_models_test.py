"""The companion models senselab's backends declare: catalogued, described, planned, and named nowhere in a worker."""

import hashlib
import re
from pathlib import Path

import numpy
import pytest
from named_models_fixture import imported_files, named_models
from senselab._api.packaged import CATALOGUE, env_lock
from senselab.item_faults import check_packaged, init_companion
from senselab.reference import _catalog, _site
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused
from senselab_core.runtime.training_data import training_text

import senselab as sl

BACKENDS = [b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
WITH_COMPANIONS = [b for b in BACKENDS if b.companions]
COMMIT = "a" * 40
ENCODER = "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt"


def _sources() -> dict[str, Path]:
    """The modules that load models: each worker env's sources, and each host worker with the senselab it imports."""
    placed = {module: Path(path) for b in BACKENDS for module, path in b.worker_sources.items()}
    return {**imported_files({b.worker for b in BACKENDS if not b.worker_sources}, "senselab"), **placed}


@pytest.mark.logic
@pytest.mark.parametrize(
    "line",
    [
        f'M = "{COMMIT}"',
        f'M = ("role", "o/m@{COMMIT}")',
        f'SHA = "{"b" * 64}"',
        'raise ValueError("see https://example.org/w.pt for the file")',
        'get("hf.co/o/w.pt")',
        'snapshot_download("o/hidden")',
        'torch.hub.load("o/hidden", "vad")',
        'timm.create_model("vit_base", pretrained=True)',
        'hub.snapshot_download(repo_id="o/hidden")',
        'hf_hub_download("o/hidden", "folder/weights.pt")',
        'AutoModel.from_pretrained(path, revision="main")',
        'REPO = "o/hidden"\nAutoModel.from_pretrained(REPO)',
        'def f():\n    ref: str = "v1"\n    AutoModel.from_pretrained(path, revision=ref)',
    ],
)
def test_what_a_source_may_not_name(line: str) -> None:
    """Pinned weights anywhere in a string, and a repo or a revision given to a loader, by name too."""
    assert named_models(line)


@pytest.mark.logic
def test_what_a_source_may_name() -> None:
    """Documentation, a repo no loader is given, a file of the model given and what init names."""
    source = (
        f'"""See https://example.org and {COMMIT}."""\nKIND = "audio/wav"\n'
        'model = AutoModel.from_pretrained(str(root), revision=init["identity"], subfolder="unet")\n'
        'hf_hub_download(init["id"], "weights.pt", revision=init["identity"])\n'
        'FILE = "folder/weights.pt"\nhf_hub_download(init["id"], FILE)\n'
        'hf_hub_download(repo_id=init["id"], filename="folder/weights.pt")\n'
    )
    assert named_models(source) == set()


@pytest.mark.contract
def test_no_worker_names_the_weights_it_loads() -> None:
    """A worker is given each model by its init, so what it loads is what its backend declares.

    It may hold the sha256 of a file of its call's model, and the commits whose code was read, to refuse another; the
    catalogue holds them too.
    """
    files = {held for entry in CATALOGUE.entries for held in (*entry.files.values(), entry.revision)}
    sources = _sources()
    assert {"senselab.audio.tasks.voice_features.praat", "senselab.item_faults"} <= set(sources)
    named = {module: named_models(path.read_text("utf-8")) - files for module, path in sources.items()}
    assert not {module: found for module, found in named.items() if found}


def _training_data(entry: CatalogueEntry) -> dict[str, object]:
    assert entry.training_data is not None
    return {**entry.training_data.model_dump(mode="json"), "text": training_text(entry.training_data)}


@pytest.mark.contract
@pytest.mark.parametrize("backend", WITH_COMPANIONS, ids=lambda b: f"{b.task}/{b.name}")
def test_a_companion_is_an_entry_of_the_catalogue_at_the_commit_declared(backend: BackendSpec) -> None:
    """Its license record is of the weights that run; `describe` gives it, the training data, and when it runs."""
    for companion in backend.companions:
        assert CATALOGUE.entry(companion.model.id).ref == companion.model
    [described] = [b for b in sl.describe(backend.task)["backends"] if b["name"] == backend.name]
    assert described["companions"] == [
        {
            "role": c.role,
            "model": str(c.model),
            "when": {n: list(v) for n, v in c.when.items()},
            "license": CATALOGUE.entry(c.model.id).license.model_dump(mode="json"),
            "training_data": _training_data(CATALOGUE.entry(c.model.id)),
        }
        for c in backend.companions
    ]


@pytest.mark.contract
def test_a_companion_in_a_package_is_of_the_version_the_env_locks() -> None:
    """The version its reference names is the one its backend's env installs."""
    packaged = [
        (b, c.model.id.split("/")[0]) for b in WITH_COMPANIONS for c in b.companions if c.model.source == "package"
    ]
    assert packaged
    for backend, requirement in packaged:
        lock = env_lock(backend)
        assert lock is not None and re.search(rf"^{re.escape(requirement)} ", lock.read_text("utf-8"), re.M)


@pytest.mark.contract
@pytest.mark.parametrize("backend", WITH_COMPANIONS, ids=lambda b: f"{b.task}/{b.name}")
def test_a_task_page_lists_the_companions_and_counts_their_licenses(backend: BackendSpec) -> None:
    """Commercial use is over the models a call names and those a backend loads by itself."""
    entry = _catalog.task_entry(backend.task)
    page = _site.task_page(entry)
    row = next(line for line in page.splitlines() if line.startswith(f"| `{backend.name}`"))
    uses = {m["license"]["commercial_use"] for m in entry["models"] if backend.name in m["backends"]}
    for companion in backend.companions:
        found = CATALOGUE.entry(companion.model.id).license
        uses.add(found.commercial_use)
        assert re.search(rf"\| `{re.escape(str(companion.model))}` \| {backend.name} \| .*{found.expression}", page)
    assert row.rstrip(" |").endswith(", ".join(sorted(uses)))
    assert "loads no model" not in page


def _audio(channels: int) -> Audio:
    return Audio.from_array(numpy.zeros((channels, 16_000), dtype=numpy.float32), 16_000)


@pytest.mark.contract
def test_a_plan_names_the_companions_its_params_need() -> None:
    """Qwen's aligner is in the plan when times are asked for; what a worker loads for every call is there always."""

    def names(call: TaskCall) -> set[str]:
        return {m.ref.id for m in sl.plan(call).model_refs()}

    qwen = CATALOGUE.entry("Qwen/Qwen3-ASR-1.7B")
    aligner = "Qwen/Qwen3-ForcedAligner-0.6B"
    timed = sl.audio.SpeechToText(str(qwen.ref), timestamps="word").call(_audio(1))
    untimed = sl.audio.SpeechToText(str(qwen.ref), timestamps="none").call(_audio(1))
    splitter = "nagisa==0.2.11/nagisa/data/nagisa_v001.model"
    assert names(timed) == {qwen.id, aligner, splitter} and names(untimed) == {qwen.id, splitter}
    asked = names(sl.audio.TurnTaking().call(_audio(2)))
    silent = names(sl.audio.TurnTaking(backchannel=False).call(_audio(2)))
    assert "maai-kyoto/vap_bc_en" in asked and asked == silent
    voice = sl.plan(sl.audio.VoiceFeatures().call(_audio(1))).model_refs()
    assert [(m.role, m.backend, m.ref.source) for m in voice] == [("pitch", "praat", "package")]


@pytest.mark.contract
def test_a_companion_with_unclear_terms_is_refused_by_default() -> None:
    """MaAI's own models are MIT; the encoder under them states no license, and that is what is refused."""
    call = sl.audio.TurnTaking().call(_audio(2))
    with pytest.warns(UserWarning, match="'encoder', a companion model backend 'maai' .*librilight.*none-stated"):
        planned = sl.plan(call)
    (refusal,) = planned.refusals
    assert refusal.name == ENCODER
    with pytest.raises(LicenseRefused, match="librilight"):
        planned.refuse_unlicensed()
    assert not sl.plan(call, config=RunConfig(licenses=LicensePolicy(accept=frozenset({ENCODER})))).refusals


@pytest.mark.logic
@pytest.mark.parametrize(
    "companions",
    [
        {},
        {"other": {"source": "hf", "id": "o/m", "identity": "a" * 40}},
        {"aligner": {"source": "hf", "id": "o/m", "identity": "main"}},
        {"aligner": {"source": "url", "id": "https://example.org/w.pt", "identity": "a" * 40}},
        {"aligner": {"source": "local", "id": "/w.pt", "identity": "a" * 64}},
    ],
    ids=["none", "another_role", "a_ref", "a_url_at_no_sha256", "a_path"],
)
def test_a_worker_refuses_a_companion_that_is_missing_or_not_pinned(companions: dict[str, dict[str, str]]) -> None:
    """The error names the worker and the role."""
    with pytest.raises(ValueError, match="qwen-asr loads its aligner from the pinned companion"):
        init_companion({"companions": companions}, "aligner", "qwen-asr")
    pinned = {"source": "hf", "id": "o/m", "identity": "a" * 40}
    assert init_companion({"companions": {"aligner": pinned}}, "aligner", "qwen-asr") == {
        "id": "o/m",
        "identity": "a" * 40,
    }


@pytest.mark.logic
def test_a_packaged_companion_is_checked_without_importing_its_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file of another sha256 is refused, naming both digests, and so is one that no package holds."""
    package = tmp_path / "packaged_model"
    (package / "data").mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('imported')")
    (package / "data" / "w.model").write_bytes(b"weights")
    monkeypatch.syspath_prepend(tmp_path)
    found, other = (hashlib.sha256(content).hexdigest() for content in (b"weights", b"other"))
    named = {"id": "packaged-model==1/packaged_model/data/w.model", "identity": found}
    check_packaged(named)
    with pytest.raises(ValueError, match=rf"w\.model has sha256 {found}, not the pinned {other}"):
        check_packaged(named | {"identity": other})
    (package / "__init__.py").unlink()
    check_packaged(named)
    for absent in ("absent==1/absent_model/w.model", "packaged-model==1/packaged_model/w.model"):
        with pytest.raises(ValueError, match=f"no installed package holds {absent}"):
            check_packaged({"id": absent, "identity": found})
