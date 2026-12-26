"""The one profile loader: `extends` chains, additive exclusions, the digest, variables and the three kinds."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field
from senselab_core.kernel._base import thawed
from senselab_core.kernel.declare import WHOLE_KEY, DeclaredParams, Registry, TaskParams, TaskSpec
from senselab_core.runtime import layers
from senselab_core.runtime.calibration import RunCalibration
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.compare import IdentitySection, RunConfigFile, UnknownThreshold
from senselab_core.runtime.config import ConfigError
from senselab_core.runtime.identity_policies import IdentityPolicyError, config_policy
from senselab_core.runtime.layers import (
    ExtendsCycle,
    ProfileRef,
    expand_document,
    load_profile,
)
from senselab_core.runtime.profiles import ExecutionProfile, ProfileFormatRetired
from senselab_core.runtime.site_placement import (
    ClassNeeds,
    CurrentValues,
    PlacementAnswer,
    PlacementRequest,
    PlacementValues,
    Placer,
)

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
    """A later layer's `exclude_nodes` adds to the earlier ones' and never removes a name; other lists replace."""
    _write(tmp_path, "base.yaml", "substrate: {exclude_nodes: [n1, n2]}\nlist: [1]\n")
    top = _write(tmp_path, "top.yaml", "extends: base.yaml\nsubstrate: {exclude_nodes: [n2, n3]}\nlist: [2]\n")
    document = thawed(load_profile("execution", top, overrides={"substrate": {"exclude_nodes": ["n4"]}}).document)
    assert document["substrate"]["exclude_nodes"] == ["n1", "n2", "n3", "n4"]
    assert document["list"] == [2]
    lifted_by: tuple[Any, ...] = ([], ())
    for lifted in lifted_by:
        floor = thawed(load_profile("execution", top, overrides={"substrate": {"exclude_nodes": lifted}}).document)
        assert floor["substrate"]["exclude_nodes"] == ["n1", "n2", "n3"]


@pytest.mark.logic
def test_a_sequence_override_is_read_as_a_list() -> None:
    """The tuples a loaded profile holds are valid overrides, and a tuple of excluded nodes adds like a list."""
    other = ExecutionProfile.load("laptop", {"devices": ("cpu",)})
    assert other.devices == ("cpu",)
    again = ExecutionProfile.load("laptop", {"devices": ExecutionProfile.load("laptop").devices})
    assert again == ExecutionProfile.load("laptop")
    base = ExecutionProfile.load(CLUSTER, {"substrate": {"exclude_nodes": ("n1",)}})
    assert base.substrate.exclude_nodes == ("n1",)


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
    site = _write(
        tmp_path, "site.yaml", "format: execution-profile@8.0\nextends: laptop:1\nname: mine\nnetwork: offline\n"
    )
    loaded = ExecutionProfile.load(site)
    assert (
        loaded.name == "mine"
        and loaded.network == "offline"
        and loaded.devices == ExecutionProfile.load("laptop").devices
    )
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
        assert "execution-profile@8.0" in str(caught.value)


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
    assert packaged.document["identity"] == {"policy": "close"}
    own = {"identity": {"policy": "mine", "policies": {"mine": {"audio@3": {"canonical": "exact"}}}}}
    chosen = load_profile("run", "default:1", overrides=own)
    exact = load_profile("run", "default:1", overrides={"identity": {"policy": "bytes"}})
    assert len({packaged.digest(), chosen.digest(), exact.digest()}) == 3
    hashes = {RunConfigFile.load(o).config_hash for o in ({}, own, {"identity": {"policy": "bytes"}})}
    assert len(hashes) == 3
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


@pytest.mark.logic
def test_a_profile_file_that_extends_another_names_itself(tmp_path: Path) -> None:
    """Without its own `name:` a site file would record as the profile it extends."""
    site = _write(tmp_path, "site.yaml", "extends: laptop:1\nnetwork: offline\n")
    with pytest.raises(ConfigError, match=r"states its own \['name'\]"):
        ExecutionProfile.load(site)
    site.write_text("extends: laptop:1\nname: mine\n")
    assert ExecutionProfile.load(site).name == "mine"


@pytest.mark.logic
def test_a_hook_answer_adds_to_the_excluded_nodes_and_never_lifts_one() -> None:
    """A hook that answers `exclude=()` leaves the profile's node excluded; one that names another adds it."""
    profile = ExecutionProfile.load(CLUSTER, {"substrate": {"exclude_nodes": ["n1"]}})
    needs = ClassNeeds(
        resource_class="cpu",
        device="cpu",
        workers=1,
        workers_max=1,
        current=CurrentValues(max_workers=1, layers={}),
    )
    for answered, expected in (((), ("n1",)), (("n2",), ("n1", "n2"))):
        hook = lambda _request, given=answered: PlacementAnswer(classes={"cpu": PlacementValues(exclude=given)})  # noqa: E731
        placer = Placer(profile, {}, hook, request=lambda: PlacementRequest(classes=(needs,)))
        assert placer.for_class("cpu", 0).exclude == expected


@pytest.mark.logic
def test_env_roots_that_are_not_absolute_after_expansion_are_refused() -> None:
    """A root left as `$VAR/envs` would be a directory under the job's working directory; the profile is refused."""
    with pytest.raises(ValueError, match="env_roots.*not an absolute path"):
        ExecutionProfile.load("laptop", {"env_roots": {"isolated": "$HOME/envs"}})
    with pytest.raises(ValueError, match="env_roots.*not an absolute path"):
        ExecutionProfile.load("laptop", {"env_roots": {"isolated": "envs"}})
    assert ExecutionProfile.load("laptop", {"env_roots": {"isolated": "~/envs"}}).env_root("isolated").name == "envs"


@pytest.mark.logic
def test_a_6x_profile_is_told_a_bare_dollar_no_longer_expands() -> None:
    """The migration note names the retired `$VAR` form with the replacement."""
    with pytest.raises(ProfileFormatRetired, match=r"bare `\$VAR`.*\$\{VAR\}"):
        ExecutionProfile.load("laptop", {"format": "execution-profile@6.2"})


@pytest.mark.logic
def test_the_run_config_hash_is_the_identity_of_the_validated_config() -> None:
    """Configs that validate to the same model share a hash however written; one value that differs changes it."""
    packaged = RunConfigFile.load()
    assert packaged.config_hash == packaged.canonical_digest() == RunConfig().config_hash
    same: tuple[dict[str, Any], ...] = (
        {"calibration": {}},
        {"calibration": {"trust": None}},
        {"identity": {"policies": {}}},
        {"identity": {"policy": "close"}},
        {"thresholds": {"transcript@3": {"frames": 1}}},
    )
    for override in same:
        assert RunConfigFile.load(override).config_hash == packaged.config_hash
    differs: tuple[dict[str, Any], ...] = (
        {"calibration": {"trust": "own"}},
        {"identity": {"policy": "bytes"}},
        {"thresholds": {"embedding": {"atol": 3}}},
        {"thresholds": {"transcript@3": {"frames": 0}}},
    )
    hashes = {RunConfigFile.load(override).config_hash for override in differs}
    assert len(hashes | {packaged.config_hash}) == len(differs) + 1
    with pytest.raises(UnknownThreshold, match="config_hash"):
        RunConfigFile.load({"config_hash": "x"})


@pytest.mark.logic
def test_the_run_config_hash_follows_the_model_however_it_is_built() -> None:
    """Direct construction and `model_copy` cannot go stale: the hash is computed from the held values."""
    packaged = RunConfigFile.load()
    rebuilt = RunConfigFile(
        thresholds=packaged.thresholds, calibration=packaged.calibration, identity=packaged.identity
    )
    assert rebuilt.config_hash == packaged.config_hash
    copied = packaged.model_copy(update={"identity": IdentitySection(policy="bytes")})
    assert copied.config_hash != packaged.config_hash
    assert copied.config_hash == RunConfigFile.load({"identity": {"policy": "bytes"}}).config_hash


@pytest.mark.logic
def test_a_root_must_be_absolute_a_home_path_or_the_cache_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare `$VAR` root, which no longer expands, is refused for measures and env roots alike, not dropped."""
    monkeypatch.setenv("SENSELAB_ROOT_VAR", "/shared")
    with pytest.raises(ValueError, match="measures_roots.*not an absolute path"):
        ExecutionProfile.load("laptop", {"calibration": {"measures_roots": ["$SENSELAB_ROOT_VAR/m"]}})
    with pytest.raises(ValueError, match="env_roots.*not an absolute path"):
        ExecutionProfile.load("laptop", {"env_roots": {"isolated": "$SENSELAB_ROOT_VAR/envs"}})
    with pytest.raises(ValueError, match="env_roots.*not an absolute path"):
        ExecutionProfile.load("laptop", {"env_roots": {"isolated": "${cache_root}/envs"}})
    for bad in (" /x/m", "/x/m ", "~nouser_zz/m", "${cache_root}x/m"):
        with pytest.raises(ValueError, match="measures_roots.*not an absolute path"):
            ExecutionProfile.load("laptop", {"calibration": {"measures_roots": [bad]}})
    for bad in (" /envs", "/envs ", "~nouser_zz/envs", "envs"):
        with pytest.raises(ValueError, match="env_roots.*not an absolute path"):
            ExecutionProfile.load("laptop", {"env_roots": {"isolated": bad}})
    roots = ["${cache_root}/m", "${cache_root}", "~/m", "${SENSELAB_ROOT_VAR}/m"]
    assert ExecutionProfile.load("laptop", {"calibration": {"measures_roots": roots}}).calibration.measures_roots == (
        "${cache_root}/m",
        "${cache_root}",
        "~/m",
        "/shared/m",
    )


@pytest.mark.logic
def test_a_run_whose_identity_policy_cannot_be_built_is_refused_at_construction() -> None:
    """The run is refused when it is built, not when its first key is."""
    with pytest.raises(IdentityPolicyError, match="no identity policy 'nope'"):
        RunConfig(config=RunConfigFile.load({"identity": {"policy": "nope"}}))
    assert RunConfig().identity_policy.name == "close"


@pytest.mark.logic
def test_a_non_string_extends_is_refused(tmp_path: Path) -> None:
    """`extends` is a name or a path."""
    bad = _write(tmp_path, "bad.yaml", "extends: [a, b]\n")
    with pytest.raises(ConfigError, match="extends is a profile"):
        load_profile("dataset", bad)


class _Unit(DeclaredParams):
    question: str
    exceptions: tuple[str, ...] = ()


class _Asks(TaskParams):
    asked: _Unit = Field(default=_Unit(question="q", exceptions=("x",)), json_schema_extra={WHOLE_KEY: True})


@pytest.mark.logic
def test_a_block_given_whole_is_taken_from_one_layer_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two layers that both give a block declared whole are refused, so no part of one joins the other."""
    registry = Registry()
    ports = {"text": "PlainText"}
    registry.add_task(TaskSpec(name="t.ask", version="1", kind="transform", inputs=ports, params=_Asks, outputs=ports))
    monkeypatch.setattr(layers, "REGISTRY", registry)
    base = _write(tmp_path, "base.yaml", "tasks: {t.ask: {asked: {question: q, exceptions: [x]}, n: 1}}\n")
    top = _write(tmp_path, "top.yaml", f"extends: {base}\ntasks: {{t.ask: {{asked: {{question: mine}}}}}}\n")
    with pytest.raises(ConfigError, match=r"tasks\.t\.ask\.asked: given whole or not at all; .* one layer"):
        load_profile("dataset", top)
    other = _write(tmp_path, "other.yaml", f"extends: {base}\ntasks: {{t.ask: {{n: 2}}}}\n")
    assert thawed(load_profile("dataset", other).document)["tasks"] == {
        "t.ask": {"asked": {"question": "q", "exceptions": ["x"]}, "n": 2}
    }
    unrelated = {"asked": {"weight": 1}}
    assert layers.merge_layers("dataset", unrelated, {"asked": {"bias": 2}}) == {"asked": {"weight": 1, "bias": 2}}
