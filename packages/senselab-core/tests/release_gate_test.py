"""The release gate refuses what cannot be released, and the build writes only what can be installed."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tarfile
import tomllib
import types
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.version import Version

pytest_plugins = ["release_fixture"]

REPO = Path(__file__).resolve().parents[3]


def build(root: Path, out: Path, *args: str) -> list[Path]:
    """``uv build`` in ``root`` into ``out``; return the files it wrote."""
    subprocess.run(["uv", "build", "--out-dir", str(out), *args], cwd=root, check=True, capture_output=True, text=True)
    return sorted(out.iterdir())


_spec = importlib.util.spec_from_file_location("release_gate", REPO / "scripts" / "release_gate.py")
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules["release_gate"] = gate
_spec.loader.exec_module(gate)

PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())
RELEASE_FLOOR = PYPROJECT["tool"]["senselab"]["release"]["RELEASE_FLOOR"]
FLOOR = Version(RELEASE_FLOOR)


def _release(fabricate: Callable[..., Path], version: str, **mod: dict[str, Any]) -> list[Path]:
    """Fabricate the three distributions at ``version``, each sibling pinned exactly."""
    return [
        fabricate("senselab-worker", version, **mod.get("worker", {})),
        fabricate("senselab-core", version, [f"senselab-worker=={version}"], **mod.get("core", {})),
        fabricate(
            "senselab", version, [f"senselab-core=={version}", f"senselab-worker=={version}"], **mod.get("root", {})
        ),
    ]


@pytest.mark.logic
def test_release_floor_is_a_final_version_in_the_root_pyproject() -> None:
    """The floor is declared once, in the root pyproject, and the workflow does not restate it."""
    assert not FLOOR.is_devrelease and not FLOOR.is_postrelease and FLOOR.local is None
    assert "RELEASE_FLOOR" not in (REPO / ".github/workflows/publish.yaml").read_text()


@pytest.mark.logic
@pytest.mark.parametrize(
    "v", ["2.0.0", "2.0.1", "2.1.0rc1", "2.1.0b2", "3.0.0a1", "10.0.0", "2.0.0a0", "2.0.0a1", "2.0.0rc1"]
)
def test_gate_accepts_a_releasable_version(v: str, fabricate: Callable[..., Path]) -> None:
    """Final versions and tag-derived pre-releases at or above the floor pass the version and closure checks."""
    wheels = _release(fabricate, v)
    gate.check_versions(wheels, FLOOR)
    gate.check_pins(wheels)


@pytest.mark.logic
@pytest.mark.parametrize(
    "v",
    [
        "0.1.dev3",
        "2.0.0+g1234",
        "1.9.0",
        "2.0.0.dev1",
        "2.0.1.dev7",
        "1.4.0a12.dev89",
        "2.0.0.post1",
        "1.9.0rc1",
        "1.0.0a1",
        "2.0.0+local.1",
        "0.0.0",
        "1!1.0.0",
        "1!2.0.0",
        "2.0",
        "2.0.0.0",
        "2.0.0rc1.post1",
    ],
)
def test_release_gate_refuses_version(v: str, fabricate: Callable[..., Path]) -> None:
    """A dev, local or below-floor version is refused by the version check."""
    with pytest.raises(gate.GateError):
        gate.check_versions(_release(fabricate, v), FLOOR)


@pytest.mark.logic
def test_release_gate_refuses_wheels_that_disagree(fabricate: Callable[..., Path]) -> None:
    """Three wheels at two versions are refused even when each is releasable alone."""
    wheels = [
        fabricate("senselab-worker", "2.0.0"),
        fabricate("senselab-core", "2.0.1"),
        fabricate("senselab", "2.0.1"),
    ]
    with pytest.raises(gate.GateError, match="disagree"):
        gate.check_versions(wheels, FLOOR)


@pytest.mark.logic
@pytest.mark.parametrize("absent", gate.DISTRIBUTIONS)
def test_release_gate_refuses_missing_sibling(absent: str, fabricate: Callable[..., Path]) -> None:
    """Dropping any one of the three wheels is refused, whichever it is."""
    wheels = [w for w in _release(fabricate, "2.0.0") if not w.name.startswith(absent.replace("-", "_") + "-")]
    assert len(wheels) == 2
    with pytest.raises(gate.GateError, match=absent):
        gate.check_pins(wheels)


@pytest.mark.logic
def test_release_gate_refuses_the_root_wheel_alone(fabricate: Callable[..., Path]) -> None:
    """The wheel a bare ``uv build`` writes is refused."""
    with pytest.raises(gate.GateError):
        gate.check_pins([fabricate("senselab", "2.0.0", ["senselab-core==2.0.0"])])


@pytest.mark.logic
@pytest.mark.parametrize(
    "pin",
    [
        "senselab-worker>=2.0.0",
        "senselab-worker==2.0.1",
        "senselab-worker",
        "senselab-worker~=2.0",
        "senselab-worker==2.0.*",
        "senselab-worker===2.0.0",
        'senselab-worker==2.0.0; python_version < "3"',
        'senselab-worker==2.0.0; extra == "full"',
        "senselab-worker[gpu]==2.0.0",
        "senselab-worker @ https://example.invalid/w.whl",
    ],
)
def test_release_gate_refuses_a_sibling_requirement_that_is_not_the_exact_version(
    pin: str, fabricate: Callable[..., Path]
) -> None:
    """Only ``==<this version>`` satisfies a sibling requirement; a range admits another or a local build."""
    wheels = [
        fabricate("senselab-worker", "2.0.0"),
        fabricate("senselab-core", "2.0.0", [pin]),
        fabricate("senselab", "2.0.0", ["senselab-core==2.0.0", "senselab-worker==2.0.0"]),
    ]
    with pytest.raises(gate.GateError, match="senselab-core requires"):
        gate.check_pins(wheels)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("v", "reason"), [("2.0.0.dev1", "dev build"), ("1.9.0", "below"), ("2.0.0+g1", "local"), ("2.0.0.post1", "post")]
)
def test_main_refuses_and_names_the_reason(
    v: str,
    reason: str,
    fabricate: Callable[..., Path],
    fabricate_sdist: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``main`` returns 1 with the reason on stderr before it creates any environment."""
    dist = _release(fabricate, v)[0].parent
    for name in gate.DISTRIBUTIONS:
        fabricate_sdist(name, v)
    assert gate.main(dist) == 1
    assert reason in capsys.readouterr().err


OK_MODULES: dict[str, dict[str, dict[str, str]]] = {
    "worker": {"modules": {"senselab_worker/__init__.py": "\n"}},
    "core": {"modules": {"senselab_core/__init__.py": "\n"}},
    "root": {"modules": {}},
}


@pytest.mark.env
@pytest.mark.network
def test_check_installs_installs_each_distribution_alone_and_imports_it(fabricate: Callable[..., Path]) -> None:
    """A dist whose three wheels import installs, one distribution per venv, from ``dist/`` paths."""
    wheels = _release(fabricate, "2.0.0", **OK_MODULES)
    gate.check_installs(wheels)


@pytest.mark.env
@pytest.mark.network
def test_check_installs_refuses_a_wheel_that_does_not_import(fabricate: Callable[..., Path]) -> None:
    """An installable dist whose core package raises on import is refused."""
    wheels = _release(
        fabricate,
        "2.0.0",
        **{**OK_MODULES, "core": {"modules": {"senselab_core/__init__.py": "raise ImportError('broken')\n"}}},
    )
    with pytest.raises(gate.GateError, match="broken"):
        gate.check_installs(wheels)


@pytest.mark.env
@pytest.mark.network
@pytest.mark.parametrize("culprit", ["worker", "core"])
def test_check_installs_refuses_an_undeclared_dependency(culprit: str, fabricate: Callable[..., Path]) -> None:
    """A distribution importing a third-party package its metadata omits fails in its own venv, whoever it is."""
    modules = {**OK_MODULES, culprit: {"modules": {next(iter(OK_MODULES[culprit]["modules"])): "import numpy\n"}}}
    wheels = _release(fabricate, "2.0.0", **modules)
    with pytest.raises(gate.GateError, match="numpy"):
        gate.check_installs(wheels)


@pytest.mark.logic
@pytest.mark.parametrize("name", gate.DISTRIBUTIONS)
def test_release_gate_refuses_a_wheel_without_its_pin(name: str, fabricate: Callable[..., Path]) -> None:
    """A wheel whose requirements differ from the graph's, by omission or by an invented edge, is refused."""
    graph = {
        "senselab": ["senselab-core==2.0.0", "senselab-worker==2.0.0"],
        "senselab-core": ["senselab-worker==2.0.0"],
        "senselab-worker": [],
    }
    # the worker has no pin to drop, so it gains one
    graph[name] = ["senselab-core==2.0.0"] if name == "senselab-worker" else []
    wheels = [fabricate(n, "2.0.0", graph[n]) for n in gate.DISTRIBUTIONS]
    with pytest.raises(gate.GateError, match="the graph requires"):
        gate.check_pins(wheels)


@pytest.mark.logic
@pytest.mark.parametrize("extra", ["senselab", "senselab-core", "senselab-worker"])
def test_release_gate_refuses_a_sibling_the_graph_does_not_give(extra: str, fabricate: Callable[..., Path]) -> None:
    """A wheel requiring a sibling beyond, or twice beside, its declared edges is refused."""
    wheels = [
        fabricate("senselab-worker", "2.0.0"),
        fabricate("senselab-core", "2.0.0", ["senselab-worker==2.0.0"]),
        fabricate("senselab", "2.0.0", ["senselab-core==2.0.0", "senselab-worker==2.0.0", f"{extra}==2.0.0"]),
    ]
    with pytest.raises(gate.GateError, match="the graph requires"):
        gate.check_pins(wheels)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("tag", "prerelease", "ok"),
    [
        ("v2.0.0", False, True),
        ("v2.0.0", None, True),
        ("v2.1.0rc1", True, True),
        ("v2.1.0-rc.1", True, False),
        ("2.1.0rc1", True, False),
        ("2.0.0", False, False),
        ("vv2.0.0", False, False),
        ("v2.1.0", False, False),
        ("v2.0.0", True, False),
        ("v2.1.0rc1", False, False),
        ("v2.1.1", False, False),
        ("garbage", None, False),
    ],
)
def test_release_gate_binds_the_version_to_the_tag_and_prerelease_flag(
    tag: str, prerelease: bool | None, ok: bool, fabricate: Callable[..., Path]
) -> None:
    """The tag is ``v`` and the built version as written; the prerelease flag matches."""
    version = "2.1.0rc1" if "2.1.0" in tag else "2.0.0"
    wheels = _release(fabricate, version)
    if ok:
        gate.check_versions(wheels, FLOOR, tag=tag, prerelease=prerelease)
    else:
        with pytest.raises(gate.GateError):
            gate.check_versions(wheels, FLOOR, tag=tag, prerelease=prerelease)


@pytest.mark.logic
def test_release_gate_checks_every_file_in_dist(
    fabricate: Callable[..., Path], fabricate_sdist: Callable[..., Path]
) -> None:
    """A stale sdist, a duplicate, a foreign file or a missing sdist each refuse; the complete set passes."""
    wheels = _release(fabricate, "2.0.0")
    sdists = [fabricate_sdist(n, "2.0.0") for n in gate.DISTRIBUTIONS]
    dist = wheels[0].parent
    files = gate.dist_files(dist)
    gate.check_versions(files, FLOOR)
    stale = fabricate_sdist("senselab", "1.9.0")
    with pytest.raises(gate.GateError, match="exactly one sdist"):
        gate.dist_files(dist)
    stale.unlink()
    sdists[0].unlink()
    with pytest.raises(gate.GateError, match="exactly one sdist"):
        gate.dist_files(dist)
    sdists[0] = fabricate_sdist("senselab", "2.0.0")
    for foreign in ("notes.txt", "senselab-2.0.0.zip"):
        (dist / foreign).write_text("x")
        with pytest.raises(gate.GateError, match="neither wheel nor sdist"):
            gate.dist_files(dist)
        (dist / foreign).unlink()
    (dist / ".gitignore").write_text("*\n")
    assert gate.dist_files(dist) == files
    (dist / "sub").mkdir()
    with pytest.raises(gate.GateError, match="neither wheel nor sdist"):
        gate.dist_files(dist)


@pytest.mark.logic
def test_publish_builds_every_package_and_gates_before_upload() -> None:
    """The job fetches tags, builds all packages, gates with the tag, and uploads only on a release event."""
    workflow = yaml.safe_load((REPO / ".github/workflows/publish.yaml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"release", "workflow_dispatch"} and triggers["release"] == {"types": ["published"]}
    steps = workflow["jobs"]["pypi-release"]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0 and checkout["with"]["fetch-tags"] is True
    commands = [s.get("run", "") for s in steps]
    index = {
        key: next(i for i, c in enumerate(commands) if key in c)
        for key in ("uv build", "release_gate.py", "uv publish")
    }
    assert index["uv build"] < index["release_gate.py"] < index["uv publish"]
    assert "--all-packages" in commands[index["uv build"]]
    gate_command = commands[index["release_gate.py"]]
    gate_step = steps[index["release_gate.py"]]
    assert gate_step["env"]["REF_NAME"] == "${{ github.ref_name }}"
    assert gate_step["env"]["PRERELEASE"] == "${{ github.event.release.prerelease }}"
    assert '--tag "$REF_NAME"' in gate_command and '--prerelease "$PRERELEASE"' in gate_command
    publish = steps[index["uv publish"]]
    assert publish["if"] == "github.event_name == 'release'" and "dist/*" in publish["run"]
    assert all("if" not in s for s in steps[: index["uv publish"]] if "release_gate.py" in s.get("run", ""))


@pytest.mark.logic
def test_a_2x_release_leaves_the_1x_site_alone() -> None:
    """The workflow that replaces the root of the docs site on a release does not run for a ``v2.*`` tag."""
    jobs = yaml.safe_load((REPO / ".github/workflows/docs.yaml").read_text())["jobs"]
    assert "!startsWith(github.event.release.tag_name, 'v2.')" in jobs["build-docs"]["if"].split(" && ")[-1]
    assert jobs["publish-docs"]["needs"] == "build-docs"


@pytest.mark.logic
def test_a_ci_job_selects_the_core_env_tests() -> None:
    """Some 2x-tests.yaml job runs the ``env`` tier over the core tests, so the release regressions run in CI."""
    workflow = yaml.safe_load((REPO / ".github/workflows/2x-tests.yaml").read_text())
    runs = [s.get("run", "") for job in workflow["jobs"].values() for s in job.get("steps", [])]
    assert any("packages/senselab-core/tests" in r and "-m env" in r.replace('"', "").replace("'", "") for r in runs)


@pytest.mark.logic
def test_every_workspace_member_is_a_published_distribution() -> None:
    """``--all-packages`` builds the workspace members; the gate requires exactly those distributions."""
    members = PYPROJECT["tool"]["uv"]["workspace"]["members"]
    assert members == ["packages/senselab-*"]
    assert all((REPO / m).is_dir() for m in (REPO / "packages").glob("senselab-*"))
    assert (REPO / "packages/senselab/src/senselab/__init__.py").is_file()
    names = {tomllib.loads(p.read_text())["project"]["name"] for p in (REPO / "packages").glob("*/pyproject.toml")}
    assert names | {PYPROJECT["project"]["name"]} == set(gate.DISTRIBUTIONS)


_TAGS = [
    (["v2.0.0"], 0, True),
    (["v2.1.0"], 0, True),
    (["v2.1.0rc1"], 0, True),
    (["v2.0.0"], 2, False),
    (["2.0.0"], 0, False),
    ([], 0, False),
    (["1.9.0"], 0, False),
    (["v2.0.0rc1"], 0, True),
    (["v2.0.0a1"], 0, True),
    (["v2.0.0.dev1"], 0, False),
    (["v2.0.0.post1"], 0, False),
]


@pytest.mark.env
@pytest.mark.network
@pytest.mark.parametrize(("tags", "after", "releasable"), _TAGS)
def test_version_from_the_tag_history_is_gated(
    tags: list[str], after: int, releasable: bool, tagged_workspace: Callable[..., Path], tmp_path: Path
) -> None:
    """Whatever version is derived from a tag history is releasable exactly when it is a floor-or-above tag build."""
    root = tagged_workspace(tags, after)
    (wheel,) = [
        p for p in build(root, tmp_path / "out", "--wheel", "--package", "senselab-worker") if p.suffix == ".whl"
    ]
    if releasable:
        gate.check_versions([wheel], FLOOR)
    else:
        with pytest.raises(gate.GateError):
            gate.check_versions([wheel], FLOOR)


@pytest.mark.env
@pytest.mark.network
def test_sdists_are_self_contained_and_the_pin_is_exact(tagged_workspace: Callable[..., Path], tmp_path: Path) -> None:
    """The core sdist carries the hook loader and the shared hook as regular files, and its wheel pins the worker."""
    root = tagged_workspace(["v2.3.4"])
    files = build(root, tmp_path / "out", "--package", "senselab-core")
    (sdist,) = [p for p in files if p.name.endswith(".tar.gz")]
    (wheel,) = [p for p in files if p.suffix == ".whl"]
    with tarfile.open(sdist) as archive:
        members = {m.name.split("/", 1)[1]: m for m in archive.getmembers() if "/" in m.name}
    assert not any(m.issym() or m.islnk() for m in members.values())
    assert {"hatch_pin_loader.py", "_shared_hatch_build_pins.py"} <= set(members)
    with zipfile.ZipFile(wheel) as archive:
        meta = archive.read(next(n for n in archive.namelist() if n.endswith("METADATA"))).decode()
    assert "Requires-Dist: senselab-worker==2.3.4\n" in meta


def _load_hook(path: str, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: ANN401
    """Load the build hook at ``path`` with a stand-in for hatchling's plugin interface; return its module."""

    class MetadataHookInterface:
        PLUGIN_NAME = ""

        def __init__(self, root: str, config: dict[str, Any]) -> None:
            self.root, self.config = root, config

    for name in ("hatchling", "hatchling.metadata", "hatchling.metadata.plugin", "hatchling.metadata.plugin.interface"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["hatchling.metadata.plugin.interface"].MetadataHookInterface = MetadataHookInterface  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location(f"hook_{abs(hash(path))}", REPO / path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOOKS = [
    ("hatch_build_pins.py", "pyproject.toml", ("senselab-core", "senselab-worker")),
    ("packages/senselab-core/hatch_pin_loader.py", "packages/senselab-core/pyproject.toml", ("senselab-worker",)),
]


@pytest.mark.logic
@pytest.mark.parametrize(("path", "pyproject", "pins"), HOOKS)
@pytest.mark.parametrize("version", ["2.0.0", "2.0.0a3", "2.1.0rc1", "10.20.30", "2.0.0.dev1+3.g0123abc"])
def test_versions_are_pinned_equal(
    path: str, pyproject: str, pins: tuple[str, ...], version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the version, each distribution's hook, with its own declared config, pins its siblings exactly.

    This reads the hook's output, not the installed versions, which drift between commits in an editable workspace.
    """
    config = tomllib.loads((REPO / pyproject).read_text())["tool"]["hatch"]["metadata"]["hooks"]["custom"]
    assert (
        tuple(config["pins"])
        == pins
        == gate.DEPENDS_ON[tomllib.loads((REPO / pyproject).read_text())["project"]["name"]]
    )
    hook = _load_hook(path, monkeypatch).PinHook(str(REPO), config)
    out: dict[str, Any] = {"version": version}
    hook.update(out)
    pinned = (f"{pin}=={version}" for pin in pins)
    assert out["dependencies"] == [*config["dependencies"], *config.get("vendored", []), *pinned]


@pytest.mark.env
@pytest.mark.network
def test_two_release_tags_on_one_commit_build_the_older_version(
    tagged_workspace: Callable[..., Path], tmp_path: Path
) -> None:
    """With 2.0.0 and 2.1.0rc1 on one commit the build is 2.0.0, so a release for the rc is refused by its tag."""
    root = tagged_workspace(["v2.0.0", "v2.1.0rc1"])
    (wheel,) = [
        p for p in build(root, tmp_path / "out", "--wheel", "--package", "senselab-worker") if p.suffix == ".whl"
    ]
    gate.check_versions([wheel], FLOOR, tag="v2.0.0", prerelease=False)
    with pytest.raises(gate.GateError, match="2.1.0rc1"):
        gate.check_versions([wheel], FLOOR, tag="v2.1.0rc1", prerelease=True)


@pytest.mark.env
@pytest.mark.network
@pytest.mark.slow
def test_release_gate_installs_dist(tagged_workspace: Callable[..., Path], tmp_path: Path) -> None:
    """Build every package from a tagged checkout; the gate installs each distribution at its floor Python."""
    tag = f"v{RELEASE_FLOOR}"
    root = tagged_workspace([tag])
    assert gate.main(root / "dist", build=True, root=root, tag=tag, prerelease=True) == 0


_ORDER = [
    ([], 0, "2.0.0.dev0+1"),
    (["1.4.0-alpha.14"], 2, "2.0.0.dev0+3"),
    (["v2.0.0.dev1"], 0, "2.0.0.dev1"),
    (["v2.0.0.dev1"], 2, "2.0.0.dev1+2"),
    (["v2.0.0.dev2"], 0, "2.0.0.dev2"),
    (["v2.0.0a1"], 0, "2.0.0a1"),
    (["v2.0.0a1"], 2, "2.0.0a1+2"),
    (["v2.0.0"], 0, "2.0.0"),
]
"""Tag histories in the order their versions must sort, each with its version up to the commit's id."""


@pytest.mark.env
@pytest.mark.network
def test_versions_follow_the_tags_in_order(tagged_workspace: Callable[..., Path], tmp_path: Path) -> None:
    """A tag is the version; a later commit adds its distance and its id, and sorts before the next tag."""
    found = []
    for i, (tags, after, expected) in enumerate(_ORDER):
        root, out = tagged_workspace(tags, after), tmp_path / str(i)
        files = build(root, out, "--wheel", "--package", "senselab-worker")
        (version,) = [gate.parse_name(p)[2] for p in files if p.suffix == ".whl"]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout
        start, _, commit = version.partition(".g")
        assert start == expected and head.startswith(commit) and bool(commit) == ("+" in expected)
        found.append(Version(version))
    assert Version("1.999") < found[0] and found == sorted(set(found))


@pytest.mark.env
@pytest.mark.network
def test_one_tag_versions_and_pins_the_three_distributions(
    tagged_workspace: Callable[..., Path], tmp_path: Path
) -> None:
    """``v2.0.0.dev1`` gives three wheels and sdists of 2.0.0.dev1, pinned exactly and holding the tracked sources."""
    root = tagged_workspace(["1.4.0-alpha.14", "v2.0.0.dev1"])
    build(root, tmp_path / "out", "--all-packages")
    files = gate.dist_files(tmp_path / "out")
    assert {gate.parse_name(p)[2] for p in files} == {"2.0.0.dev1"}
    gate.check_versions(files, FLOOR, tag="v2.0.0.dev1", dev=True)
    gate.check_pins(files)
    gate.check_contents(files, root)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True)


@pytest.mark.logic
def test_every_merge_has_a_higher_number_and_a_rerun_the_same(tmp_path: Path) -> None:
    """N is the number of commits of the checkout, so it grows along a branch, a merge that adds many included."""
    _git(tmp_path, "init", "-q", "-b", "main")
    found = []
    for i in range(3):
        _git(tmp_path, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", f"base {i}")
        _git(tmp_path, "checkout", "-q", "-b", f"work{i}")
        _git(tmp_path, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", f"work {i}")
        _git(tmp_path, "checkout", "-q", "main")
        _git(tmp_path, "merge", "-q", "--no-ff", "--no-gpg-sign", "-m", f"merge {i}", f"work{i}")
        found.append(gate.pypi_version(tmp_path))
    assert found == ["2.0.0.dev3", "2.0.0.dev6", "2.0.0.dev9"] and gate.pypi_version(tmp_path) == found[-1]
    _git(tmp_path, "tag", "v2.0.0.dev1")
    assert gate.pypi_version(tmp_path) == found[-1]


@pytest.mark.logic
def test_a_number_that_would_not_grow_is_refused(tmp_path: Path) -> None:
    """A shallow clone lacks the commits to count, and after ``v2.0.0a1`` no ``2.0.0.devN`` is the newest build."""
    origin, shallow = tmp_path / "origin", tmp_path / "shallow"
    origin.mkdir()
    _git(origin, "init", "-q")
    for i in range(2):
        _git(origin, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", f"c{i}")
    _git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), str(shallow))
    with pytest.raises(gate.GateError, match="shallow"):
        gate.pypi_version(shallow)
    _git(origin, "tag", "v2.0.0a1")
    with pytest.raises(gate.GateError, match="v2.0.0a1"):
        gate.pypi_version(origin)


@pytest.mark.env
@pytest.mark.network
def test_a_build_for_pypi_has_its_number_and_repeats_to_the_byte(
    tagged_workspace: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All six files carry ``2.0.0.devN`` and pin it, and a second build of the commit writes the same files."""
    monkeypatch.setattr(gate, "check_installs", lambda files: pytest.fail("installed a dependency"))
    root = tagged_workspace(["1.4.0-alpha.14"], 2)
    built = []
    for out in (tmp_path / "first", tmp_path / "second"):
        assert gate.main(out, build=True, dev=True, pypi=True, installs=False, root=root) == 0
        files = gate.dist_files(out)
        assert {gate.parse_name(p)[2] for p in files} == {"2.0.0.dev3"}
        built.append({p.name: p.read_bytes() for p in files})
    assert built[0] == built[1]


@pytest.mark.logic
def test_a_dev_build_passes_only_when_asked_for(fabricate: Callable[..., Path]) -> None:
    """With ``dev`` a ``.devN`` version or one with a commit passes from 2.0.0.dev0 on; the other refusals stand."""
    for version in ("2.0.0.dev0", "2.0.0.dev0+2860.g7a79f97", "2.0.0.dev1+5.g0123abc", "2.0.0a1+1.gabcdef0"):
        wheels = _release(fabricate, version)
        gate.check_versions(wheels, FLOOR, dev=True)
        gate.check_pins(wheels)
        if version != "2.0.0.dev0":
            with pytest.raises(gate.GateError, match="local"):
                gate.check_versions(wheels, FLOOR)
    for version in ("1.4.0a15.dev3+1.gabcdef0", "2.0.0.dev1+5.gabcdef0.dirty", "2.0.0.dev1+cu126", "2.0.0.post1.dev1"):
        with pytest.raises(gate.GateError):
            gate.check_versions(_release(fabricate, version), FLOOR, dev=True)


LICENSES = {
    "senselab-worker": {"LICENSE.md": "terms\n"},
    "senselab-core": {"LICENSE.md": "terms\n", "src/senselab_core/vendor/pydra/LICENSE": "pydra's\n"},
    "senselab": {"LICENSE.md": "terms\n"},
}
SOURCES = {
    "senselab-worker": {"senselab_worker/__init__.py": "\n", "senselab_worker/data/rules.yaml": "a: 1\n"},
    "senselab-core": {"senselab_core/__init__.py": "\n", "senselab_core/vendor/pydra/LICENSE": "pydra's\n"},
    "senselab": {"senselab/__init__.py": "\n", "senselab/data/catalogue.yaml": "b: 1\n"},
}


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    """A git repository tracking `SOURCES` at each distribution's source directory."""
    root = tmp_path / "repo"
    for name, modules in SOURCES.items():
        for member, text in modules.items():
            path = root / "packages" / name / "src" / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    (root / "LICENSE.md").write_text("terms\n")
    for args in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


@pytest.mark.logic
@pytest.mark.parametrize("name", gate.DISTRIBUTIONS)
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("none", None),
        ("missing", "lacks"),
        ("added", "senselab/audio/old.py"),
        ("changed", "differs"),
        ("pydra", "requires pydra"),
        ("license", "LICENSE"),
        ("other license", "LICENSE"),
    ],
)
def test_wheels_hold_exactly_the_tracked_sources(
    name: str, change: str, reason: str | None, fabricate: Callable[..., Path], source_tree: Path
) -> None:
    """A wheel that differs from the tracked files, requires pydra or lacks a license text is refused, whichever."""
    modules = dict(SOURCES[name])
    last = list(modules)[-1]
    if change == "missing":
        del modules[last]
    elif change == "added":
        modules["senselab/audio/old.py"] = "\n"
    elif change == "changed":
        modules[last] = "other\n"
    requires = ["pydra>=1.0a13"] if change == "pydra" else []
    texts = dict(LICENSES[name])
    if change == "license":
        texts.popitem()
    elif change == "other license":
        texts["LICENSE.md"] = "other\n"
    inside = f"{name.replace('-', '_')}-2.0.0.dist-info/licenses"
    modules |= {f"{inside}/{path}": text for path, text in texts.items()}
    wheels = [fabricate(name, "2.0.0", requires, modules)]
    if reason is None:
        gate.check_contents(wheels, source_tree)
    else:
        with pytest.raises(gate.GateError, match=reason):
            gate.check_contents(wheels, source_tree)
