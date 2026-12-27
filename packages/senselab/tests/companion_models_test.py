"""The companion models senselab's backends declare: catalogued, described, planned, and named nowhere in a worker."""

import ast
import importlib.util
import re
from collections.abc import Iterator
from pathlib import Path

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.item_faults import init_companion
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused

import senselab as sl

BACKENDS = [b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
WITH_COMPANIONS = [b for b in BACKENDS if b.companions]
WEIGHTS = re.compile(r"(\S*\b)?[0-9a-f]{40}(\b\S*)?|\w+://\S+")
"""What names weights in a source: a hub commit, alone or in a reference, or a URL."""


def named_weights(source: str) -> set[str]:
    """Return each string of `source` that is a commit, a reference at one or a URL, and nothing else."""
    texts = (n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    return {t for t in texts if WEIGHTS.fullmatch(t)}


def _sources() -> Iterator[Path]:
    for backend in BACKENDS:
        if backend.worker_sources:
            yield from map(Path, backend.worker_sources.values())
        elif (found := importlib.util.find_spec(backend.worker)) is not None and found.origin is not None:
            yield Path(found.origin)


@pytest.mark.contract
def test_no_worker_names_the_weights_it_loads() -> None:
    """A worker is given each model by its init, so what it loads is what its backend declares."""
    commit, address = "a" * 40, "https://example.org/w.pt"
    source = f'"""See {address}."""\nM = ("o/m", "{commit}", "o/m@{commit}")\nU = "{address}"\nD = "{"b" * 64}"\n'
    assert named_weights(source) == {commit, f"o/m@{commit}", address}
    sources = set(_sources())
    assert sources
    assert not {str(p): found for p in sources if (found := named_weights(p.read_text("utf-8")))}


@pytest.mark.contract
@pytest.mark.parametrize("backend", WITH_COMPANIONS, ids=lambda b: f"{b.task}/{b.name}")
def test_a_companion_is_an_entry_of_the_catalogue_at_the_commit_declared(backend: BackendSpec) -> None:
    """Its license record is of the weights that run, and `describe` gives its role, model and when it runs."""
    for companion in backend.companions:
        assert CATALOGUE.entry(companion.model.id).ref == companion.model
    [described] = [b for b in sl.describe(backend.task)["backends"] if b["name"] == backend.name]
    assert described["companions"] == [
        {"role": c.role, "model": str(c.model), "when": {n: list(v) for n, v in c.when.items()}}
        for c in backend.companions
    ]


def _audio(channels: int) -> Audio:
    return Audio.from_array(numpy.zeros((channels, 16_000), dtype=numpy.float32), 16_000)


@pytest.mark.contract
def test_a_plan_names_the_companions_its_params_need() -> None:
    """Qwen's aligner is a model of the plan when times are asked for, and MaAI's backchannel model when those are."""

    def names(call: TaskCall) -> set[str]:
        return {ref.id for ref in sl.plan(call).model_refs()}

    qwen = CATALOGUE.entry("Qwen/Qwen3-ASR-1.7B")
    aligner, backchannel = "Qwen/Qwen3-ForcedAligner-0.6B", "maai-kyoto/vap_bc_en"
    timed = sl.audio.SpeechToText(str(qwen.ref), timestamps="word").call(_audio(1))
    untimed = sl.audio.SpeechToText(str(qwen.ref), timestamps="none").call(_audio(1))
    assert names(timed) == {qwen.id, aligner} and names(untimed) == {qwen.id}
    assert backchannel in names(sl.audio.TurnTaking().call(_audio(2)))
    assert backchannel not in names(sl.audio.TurnTaking(backchannel=False).call(_audio(2)))


@pytest.mark.contract
def test_a_policy_refusing_a_companions_license_refuses_the_plan() -> None:
    """MaAI's own models are MIT; the encoder under them states no license, and that is what is refused."""
    stated = "LicenseRef-none-stated"
    call = sl.audio.TurnTaking().call(_audio(2))
    with pytest.raises(LicenseRefused, match=f"librilight.*{stated}"):
        sl.plan(call, config=RunConfig(licenses=LicensePolicy(refuse=frozenset({stated}))))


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
