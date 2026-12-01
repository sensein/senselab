"""The one profile loader: `extends` chains, additive exclusions, the digest, variables and the three kinds."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel._base import thawed
from senselab_core.runtime.calibration import RunCalibration
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.config import ConfigError
from senselab_core.runtime.identity_policies import IdentityPolicyError, config_policy
from senselab_core.runtime.layers import (
    ExtendsCycle,
    ProfileRef,
    expand_document,
    load_profile,
)
from senselab_core.runtime.profiles import ExecutionProfile, ProfileFormatRetired
from senselab_core.runtime.site_placement import PlacementValues, Placer

CLUSTER = (
    next(p for p in Path(__file__).resolve().parents if p.name == "packages")
    / "senselab-core/tests/data/profiles/cluster.yaml"
)


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, "utf-8")
    return path


@pytest.mark.logic
def test_extends_chain_merges_in_order(tmp_path: Path) -> None:
    """Layers apply base first: the chain's root, each file that extends it, the file, then the overrides."""
    _write(tmp_path, "root.yaml", "a: 1\nb: {x: 1, y: 1}\nlist: [1, 2]\n")
    _write(tmp_path, "mid.yaml", "extends: root.yaml\nb: {y: 2}\nc: 2\n")
    top = _write(tmp_path, "top.yaml", "extends: mid.yaml\nb: {z: 3}\nlist: [9]\n")
    loaded = load_profile("dataset", top, overrides={"a": 5})
    assert dict(loaded.document) == {"a": 5, "b": {"x": 1, "y": 2, "z": 3}, "c": 2, "list": [9]}
    assert [Path(layer).name if layer != "overrides" else layer for layer in loaded.layers] == [
        "root.yaml",
        "mid.yaml",
        "top.yaml",
        "overrides",
    ]
    assert "extends" not in loaded.document


@pytest.mark.logic
def test_extends_cycle_refused(tmp_path: Path) -> None:
    """A chain that comes back to a file it already reads is refused, naming the files in order."""
    a = _write(tmp_path, "a.yaml", "extends: b.yaml\n")
    _write(tmp_path, "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ExtendsCycle, match=r"a\.yaml.*b\.yaml.*a\.yaml"):
        load_profile("dataset", a)
    self_loop = _write(tmp_path, "self.yaml", "extends: self.yaml\n")
    with pytest.raises(ExtendsCycle):
        load_profile("dataset", self_loop)


@pytest.mark.logic
def test_exclusions_are_a_floor(tmp_path: Path) -> None:
    """An `exclude` list of a later layer adds to the earlier ones' and never removes a name; other lists replace."""
    _write(tmp_path, "base.yaml", "substrate: {exclude_nodes: [n1, n2]}\nexclude: [a]\nlist: [1]\n")
    top = _write(
        tmp_path, "top.yaml", "extends: base.yaml\nsubstrate: {exclude_nodes: [n2, n3]}\nexclude: [b]\nlist: [2]\n"
    )
    document = load_profile("dataset", top, overrides={"exclude": []}).document
    assert document["exclude"] == ["a", "b"]
    assert document["list"] == [2]
    execution = thawed(load_profile("execution", top, overrides={"substrate": {"exclude_nodes": ["n4"]}}).document)
    assert execution["substrate"]["exclude_nodes"] == ["n1", "n2", "n3", "n4"]


@pytest.mark.logic
def test_placement_exclusions_are_a_floor() -> None:
    """A per-run override's `exclude` adds to the profile's excluded nodes; it never lifts one."""
    profile = ExecutionProfile.load(CLUSTER, {"substrate": {"exclude_nodes": ["n1"]}})
    overrides = {"cpu": PlacementValues(exclude=("n2",))}
    placer = Placer(profile, overrides, None, request=lambda: pytest.fail("no hook, no request"))
    assert placer.for_class("cpu", 0).exclude == ("n1", "n2")
    assert Placer(profile, {}, None, request=lambda: pytest.fail("none")).for_class("cpu", 0).exclude == ("n1",)


@pytest.mark.logic
def test_digest_ignores_layer_paths(tmp_path: Path) -> None:
    """The digest covers the merged document only: another split of the same values into files gives the same one."""
    one = _write(tmp_path, "one.yaml", "a: 1\nb: {x: 2}\n")
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    _write(other_dir, "root.yaml", "b: {x: 2}\n")
    split = _write(other_dir, "split.yaml", "extends: root.yaml\na: 1\n")
    first, second = load_profile("dataset", one), load_profile("dataset", split)
    assert first.layers != second.layers
    assert first.digest() == second.digest()
    assert load_profile("dataset", one, overrides={"a": 2}).digest() != first.digest()


@pytest.mark.logic
def test_bare_dollar_not_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only `${VAR}` and `${VAR:-default}` expand; a bare `$VAR`, which a worker's shell would read, stays text."""
    monkeypatch.setenv("SENSELAB_LAYER_VAR", "v")
    monkeypatch.delenv("SENSELAB_LAYER_UNSET", raising=False)
    document: Mapping[str, Any] = {
        "a": "${SENSELAB_LAYER_VAR}/x",
        "b": "$SENSELAB_LAYER_VAR/x",
        "c": "${SENSELAB_LAYER_UNSET:-d}",
        "d": ["$SLURM_JOB_ID"],
    }
    assert expand_document(document) == {"a": "v/x", "b": "$SENSELAB_LAYER_VAR/x", "c": "d", "d": ["$SLURM_JOB_ID"]}


@pytest.mark.logic
def test_execution_profile_loads_through_layers(tmp_path: Path) -> None:
    """A site file that extends a packaged profile states only its differences; the layers say where each came from."""
    site = _write(tmp_path, "site.yaml", "format: execution-profile@7.0\nextends: laptop:1\nnetwork: offline\n")
    loaded = ExecutionProfile.load(site)
    assert loaded.network == "offline" and loaded.devices == ExecutionProfile.load("laptop").devices
    assert ExecutionProfile.load("laptop:1") == ExecutionProfile.load("laptop")
    document = load_profile("execution", site)
    assert document.layers[0] == "laptop:1" and Path(document.layers[1]).name == "site.yaml"
    assert document.ref is None and load_profile("execution", "laptop:1").ref == "laptop:1"
    assert ProfileRef.parse(str(load_profile("execution", "laptop:1").ref)) == ProfileRef("laptop", "1")


@pytest.mark.logic
def test_workers_per_device_is_a_resource_class_value_of_at_least_one() -> None:
    """A class holds one worker per device unless the profile says more; zero is refused."""
    assert ExecutionProfile.load("laptop").resource_classes["cpu"].workers_per_device == 1
    more = ExecutionProfile.load("laptop", {"resource_classes": {"cpu": {"workers_per_device": 3}}})
    assert more.resource_classes["cpu"].workers_per_device == 3
    with pytest.raises(ValueError, match="workers_per_device"):
        ExecutionProfile.load("laptop", {"resource_classes": {"cpu": {"workers_per_device": 0}}})


@pytest.mark.logic
def test_run_config_loads_through_layers(tmp_path: Path) -> None:
    """A run config file extends another and always sits over the packaged one; overrides come last."""
    _write(tmp_path, "team.yaml", "thresholds:\n  embedding:\n    atol: 3\ncalibration:\n  trust: own\n")
    mine = _write(tmp_path, "mine.yaml", "extends: team.yaml\nthresholds:\n  score:\n    atol: 0.5\n")
    loaded = RunConfigFile.load(mine)
    assert loaded.calibration == RunCalibration(trust="own")
    assert loaded.thresholds.by_name["embedding"].atol == 3.0
    assert loaded.thresholds.by_name["score"].atol == 0.5
    assert loaded.thresholds.by_name["probability"] == RunConfigFile.load().thresholds.by_name["probability"]
    assert load_profile("run", mine).layers[0] == "default:1"
    with pytest.raises(ConfigError, match="mapping"):
        _write(tmp_path, "bad.yaml", "- 1\n")
        load_profile("run", tmp_path / "bad.yaml")


@pytest.mark.logic
def test_profile_6x_refused_naming_new_keys() -> None:
    """A profile at the previous major is refused, and the error names what the new one adds."""
    for tag in ("execution-profile@6.2", "execution-profile@6.0"):
        with pytest.raises(ProfileFormatRetired, match=r"extends.*workers_per_device") as caught:
            ExecutionProfile.load("laptop", {"format": tag})
        assert "execution-profile@7.0" in str(caught.value)


@pytest.mark.logic
def test_unknown_packaged_profile_and_malformed_ref_are_refused() -> None:
    """A version that is not packaged lists the ones that are; `name:version` needs both parts."""
    with pytest.raises(FileNotFoundError, match=r"laptop:9.*laptop:1"):
        load_profile("execution", "laptop:9")
    with pytest.raises(FileNotFoundError, match="neither a packaged profile"):
        load_profile("execution", "orcd")
    for bad in ("laptop", ":1", "laptop:", "a:b:c"):
        with pytest.raises(ValueError, match="name:version"):
            ProfileRef.parse(bad)


@pytest.mark.logic
def test_identity_section_merges_user_policies_into_config_hash(tmp_path: Path) -> None:
    """The chosen policy and a user's policy bodies are run-config keys: each changes the hash and builds the policy."""
    packaged = load_profile("run", "default:1")
    assert packaged.document["identity"] == {"policy": "bytes"}
    own = {"identity": {"policy": "mine", "policies": {"mine": {"audio@3": {"canonical": "exact"}}}}}
    chosen = load_profile("run", "default:1", overrides=own)
    close = load_profile("run", "default:1", overrides={"identity": {"policy": "close"}})
    assert len({packaged.digest(), chosen.digest(), close.digest()}) == 3
    assert config_policy(RunConfigFile.load(own)).name == "mine"
    assert config_policy(RunConfigFile.load({"identity": {"policy": "close"}})).name == "close"
    assert RunConfigFile.load(own).canonical_digest() != RunConfigFile.load().canonical_digest()
    _write(tmp_path, "team.yaml", "identity:\n  policies:\n    mine: {audio@3: {canonical: exact}}\n")
    mine = _write(tmp_path, "mine.yaml", "extends: team.yaml\nidentity: {policy: mine}\n")
    assert RunConfigFile.load(mine).identity.policy == "mine"
    assert config_policy(RunConfigFile.load(mine)).name == "mine"
    for bad, match in (
        ({"identity": {"policy": "nope"}}, "no identity policy 'nope'"),
        ({"identity": {"policies": {"bytes": {}}}}, "packaged or registered names"),
        ({"identity": {"policies": {"x": {"nokind@1": {}}}}}, "unknown kernel types"),
    ):
        with pytest.raises(IdentityPolicyError, match=match):
            config_policy(RunConfigFile.load(bad))
