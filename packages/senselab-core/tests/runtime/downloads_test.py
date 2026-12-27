"""An offline run that lacks a model or env, its refusal, and the fetch of both from a hub served by this process."""

import hashlib
import json
import os
import platform
import shlex
import stat
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from huggingface_hub import constants
from senselab_core.cli import main
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.identity import ModelRef
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.downloads import (
    Fetched,
    FetchFailed,
    NotOnThisComputer,
    fetch,
    is_there,
    uses_of,
)
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.events import run_dir_of
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, license_record
from senselab_core.runtime.network import Offline
from senselab_core.runtime.planner import CALL_NODE, Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python

pytestmark = pytest.mark.contract

COMMIT = "a" * 40
MAIN, ALIGNER = f"org/main@{COMMIT}", f"org/aligner@{COMMIT}"
WEIGHTS = b"weights of the encoder"
DIGEST = hashlib.sha256(WEIGHTS).hexdigest()
REPOSITORIES = {
    "org/main": {"config.json": b"{}", "model.safetensors": b"w" * 40, "original/model.pth": b"w" * 80},
    "org/aligner": {"config.json": b"{}", "model.safetensors": b"a" * 9},
}
LEFT_OUT = "original/model.pth"
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
CODE = license_record("MIT", source="lock", verified={"date": "2026-12-27", "how": "pep639"}, gated=False)
ACCEPTING = RunConfig(licenses=LicensePolicy(accept=frozenset({"org/aligner", "other"})))


class _Params(TaskParams):
    times: bool = True


TASK = TaskSpec(
    name="downloads_test.words",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "json"},
    params=_Params,
)


@dataclass
class Site:
    """A hub and a web site on this computer, the envs built, and every request asked of it."""

    url: str = ""
    asked: list[str] = field(default_factory=list)
    broken: set[str] = field(default_factory=set)
    built: set[str] = field(default_factory=set)

    def reply(self, path: str) -> tuple[int, bytes, dict[str, str]]:
        """Return the status, body and headers of `path`."""
        path = path.partition("?")[0]
        if any(name in path for name in self.broken):
            return 404, b"", {}
        if path == "/encoder.pt":
            return 200, WEIGHTS, {}
        for name, files in REPOSITORIES.items():
            if path == f"/api/models/{name}/tree/{COMMIT}":
                tree = [{"type": "file", "path": f, "size": len(b), "oid": _oid(b)} for f, b in files.items()]
                return 200, json.dumps(tree).encode(), {"Content-Type": "application/json"}
            if path == f"/api/models/{name}/revision/main":
                return 200, json.dumps({"sha": COMMIT}).encode(), {"Content-Type": "application/json"}
            file = path.removeprefix(f"/{name}/resolve/{COMMIT}/")
            if file in files:
                return 200, files[file], {"ETag": f'"{_oid(files[file])}"', "X-Repo-Commit": COMMIT}
        return 404, b"", {}


def _oid(content: bytes) -> str:
    return hashlib.sha1(content, usedforsecurity=False).hexdigest()


@pytest.fixture
def site() -> Iterator[Site]:
    """Serve `Site` until the test ends."""
    held = Site()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            """Answer a request, a HEAD without its body."""
            held.asked.append(f"{self.command} {self.path}")
            status, body, headers = held.reply(self.path)
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET  # noqa: N815 - the name http.server asks for

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server's name
            """Print nothing."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    held.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield held
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def hub(tmp_path: Path, site: Site, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the hub's library at `site` and at empty folders; return its cache."""
    home = tmp_path / "hf"
    for name, value in {
        "ENDPOINT": site.url,
        "HUGGINGFACE_CO_URL_TEMPLATE": site.url + "/{repo_id}/resolve/{revision}/{filename}",
        "HF_HOME": str(home),
        "HF_HUB_CACHE": str(home / "hub"),
        "HF_XET_CACHE": str(home / "xet"),
        "HF_HUB_OFFLINE": False,
    }.items():
        monkeypatch.setattr(constants, name, value)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    path = [os.environ.get("PYTHONPATH"), str(Path(__file__).parent)]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, path)))
    return home / "hub"


def _entry(name: str, revision: str, expression: str = "MIT", tasks: str = "[]", more: str = "") -> str:
    return (
        f"- {{id: '{name}', revision: {revision}, tasks: {tasks}, backends: [b], stacks: [s], default_for: {tasks}, "
        f"license: {{expression: {expression}, source: card, verified: {{date: 2026-12-27, how: hf-card}}, "
        f"gated: false}}{more}}}\n"
    )


def _catalogue(site: Site, unused: str = '["original/*"]') -> Catalogue:
    return Catalogue.load(
        "format: catalogue@2.5\nentries:\n"
        + _entry("org/main", COMMIT, tasks=f"[{TASK.name}]", more=f", unused: {unused}")
        + _entry("org/aligner", COMMIT, "CC-BY-NC-4.0")
        + _entry(f"{site.url}/encoder.pt", DIGEST)
    )


@pytest.fixture(autouse=True)
def packaged(site: Site, hub: Path) -> Iterator[Packaged]:  # noqa: ARG001 - the hub's folders are set first
    """Declare a task whose backend has an env of its own and loads three models."""
    backend = BackendSpec(
        task=TASK.name,
        name="b",
        version="1",
        stack="s",
        env=Env.isolated("words"),
        devices=("cpu",),
        batch_invariant=True,
        worker="backends.sizes_backend_fixture",
        load_stub={},
        models=("org/main",),
        precision={"cpu": "float32"},
        companions=(
            Companion(role="encoder", model=f"url:{site.url}/encoder.pt#sha256={DIGEST}"),
            Companion(role="aligner", model=ALIGNER, when={"times": (True,)}),
        ),
    )
    registry = Registry()
    registry.add_task(TASK)
    registry.add_backend(backend)

    def open_env(wanted: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:
        name = f"{wanted.env.name} {device}"
        if name not in site.built and profile.network == "offline":
            raise Offline(f"building {name}")
        site.built.add(name)
        return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)

    def read_env(wanted: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle | None:
        return open_env(wanted, profile, device) if f"{wanted.env.name} {device}" in site.built else None

    made = Packaged(
        _catalogue(site),
        open_env,
        registry,
        lock_records=lambda _: {"pkg": CODE},
        env_built=lambda wanted, _, device: f"{wanted.env.name} {device}" in site.built,
        env_read=read_env,
    )
    previous = use_packaged(made)
    yield made
    use_packaged(previous)


OFFLINE = ExecutionProfile.load().model_copy(update={"network": "offline"})


def _plan(config: RunConfig = ACCEPTING, profile: ExecutionProfile = OFFLINE, **params: object) -> Plan:
    call = TaskCall.model_validate({"task": TASK.name, "inputs": {}, "params": params})
    records = from_records([{"id": "r", "inputs": {"text": "x"}}])
    return plan(call, records, config=config, execution=profile, hardware=HOST)


def _fetch(planned: Plan) -> Fetched:
    assert planned.execution is not None
    return fetch(uses_of(planned), planned.execution)


def _needs(site: Site) -> set[str]:
    return {
        f"model {MAIN}",
        f"model {ALIGNER}",
        f"model url:{site.url}/encoder.pt#sha256={DIGEST}",
        "environment 'words' for cpu",
    }


def test_an_offline_run_is_refused_until_a_fetch_then_runs_and_asks_no_one(site: Site, tmp_path: Path) -> None:
    """The refusal names every model and env before a thing is written; the second fetch makes no request."""
    planned, store = _plan(), tmp_path / "store"
    with pytest.raises(NotOnThisComputer) as refused:
        planned.run(store=store)
    assert not store.exists() and not run_dir_of(planned.hash).exists() and not site.asked
    for name in _needs(site):
        assert f"- {name} (used by '{CALL_NODE}')" in str(refused.value)
    assert planned.missing_text in planned.explain()

    first = _fetch(planned)
    assert set(first.fetched) == _needs(site) and not first.present
    assert not any(LEFT_OUT in request for request in site.asked)
    site.asked.clear()
    second = _fetch(planned)
    assert set(second.present) == _needs(site) and not second.fetched and not site.asked
    assert not planned.missing_text
    status = planned.run(store=store).wait(60)
    assert status.done and not status.faults and not site.asked


def test_an_online_run_is_refused_for_nothing(site: Site) -> None:
    """It downloads what it lacks; with `HF_HUB_OFFLINE` alone, an env can be built and a model cannot."""
    planned = _plan(profile=ExecutionProfile.load())
    assert not planned.missing_text and not site.asked


def test_the_hubs_own_setting_keeps_models_from_downloading(monkeypatch: pytest.MonkeyPatch) -> None:
    """An env is still built, so it is not named; a fetch says to unset the variable."""
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    planned = _plan(profile=ExecutionProfile.load())
    assert f"- model {MAIN}" in planned.missing_text and "environment" not in planned.missing_text
    with pytest.raises(Offline, match="unset it"):
        _fetch(planned)


def test_a_run_whose_results_are_stored_needs_no_model(hub: Path, tmp_path: Path) -> None:
    """The models may be gone, or be on another computer than the store; another call still needs them."""
    planned, store = _plan(), tmp_path / "store"
    _fetch(planned)
    planned.run(store=store).wait(60)
    for path in sorted(hub.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() and not path.is_symlink() else path.unlink()
    assert planned.run(store=store).wait(60).done
    with pytest.raises(NotOnThisComputer):
        _plan(times=False).run(store=store)


def _command(planned: Plan) -> list[str]:
    return shlex.split(planned.missing_text.splitlines()[-1])


def test_the_command_of_the_refusal_fetches_the_plan(
    site: Site, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It holds names and commits, what the run accepts of them, the packaged profile's name, and no path."""
    planned = _plan()
    program, *arguments = _command(planned)
    assert program == "senselab" and str(tmp_path) not in " ".join(arguments)
    assert arguments[-4:] == ["--profile", "laptop", "--accept", "org/aligner"]
    assert main(arguments) == 0
    assert sorted(capsys.readouterr().out.splitlines()) == sorted(f"fetched: {n}" for n in _needs(site))
    assert not planned.missing_text


def test_a_profile_of_the_users_own_is_not_named_in_the_command() -> None:
    """Its name may be of a site, and its file has a path: a word to replace stands for it."""
    own = OFFLINE.model_copy(update={"name": "ward-7", "env_roots": {**OFFLINE.env_roots, "isolated": "/ward/envs"}})
    text = _plan(profile=own).missing_text
    assert "--profile YOUR_PROFILE.yaml" in text and "ward" not in text


def test_a_refused_license_fetches_nothing(site: Site, capsys: pytest.CaptureFixture[str]) -> None:
    """The run says so before what is missing; the command names what to add."""
    planned = _plan(RunConfig())
    with pytest.raises(LicenseRefused, match="org/aligner"):
        planned.run()
    arguments = _command(planned)[1:]
    assert "--accept" not in arguments and main(arguments) == 1
    said = capsys.readouterr().err
    assert "nothing is fetched" in said and "add: --accept org/aligner" in said
    assert not site.asked and not site.built


def test_what_cannot_be_fetched_is_named_and_the_rest_is_fetched(site: Site) -> None:
    """A model that was removed or is gated does not keep the others from it; the next fetch gets it alone."""
    planned = _plan()
    site.broken.add("org/aligner")
    with pytest.raises(FetchFailed, match=rf"- model {ALIGNER}: (?s:.)*\n3 fetched"):
        _fetch(planned)
    assert f"- model {ALIGNER} " in planned.missing_text and MAIN not in planned.missing_text.split("Fetch it")[0]
    site.broken.clear()
    assert _fetch(planned).fetched == (f"model {ALIGNER}",)


def test_a_fetch_that_stopped_halfway_is_missing(site: Site, hub: Path) -> None:
    """The folder of the commit holds some files; without the record it would look whole."""
    site.broken.add("model.safetensors")
    with pytest.raises(FetchFailed):
        _fetch(_plan(times=False))
    snapshot = hub / "models--org--main" / "snapshots" / COMMIT
    assert (snapshot / "config.json").is_file() and not is_there(ModelRef.parse(MAIN))


def _worker_download(hub: Path, *names: str) -> Path:
    """Lay out the files of the main model as a worker's download does; return its folder."""
    folder = hub / "models--org--main"
    (folder / "blobs").mkdir(parents=True)
    (folder / "snapshots" / COMMIT).mkdir(parents=True)
    for name in names:
        (folder / "blobs" / f"blob-{name}").write_bytes(b"x")
        (folder / "snapshots" / COMMIT / name).symlink_to(f"../../blobs/blob-{name}")
    return folder


def _part(folder: Path) -> None:
    (folder / "blobs" / "0123.89abcdef.incomplete").write_bytes(b"x")


def _part_of_a_whole(folder: Path) -> None:
    (folder / "blobs" / "blob-config.89abcdef.incomplete").write_bytes(b"x")
    (folder / "blobs" / "blob-config").write_bytes(b"x")


def _dangling(folder: Path) -> None:
    (folder / "blobs" / "blob-config.json").unlink()


@pytest.mark.parametrize(
    ("change", "there"),
    [(lambda _: None, True), (_part, False), (_part_of_a_whole, True), (_dangling, False)],
    ids=["whole", "a part of a file", "a part beside its whole", "a link to nowhere"],
)
def test_a_model_a_worker_downloaded_is_there_unless_the_cache_shows_a_cut(
    change: Callable[[Path], None], there: bool, hub: Path
) -> None:
    """It has no record of a fetch."""
    assert not is_there(ModelRef.parse(MAIN))
    change(_worker_download(hub, "config.json", "model.safetensors"))
    assert is_there(ModelRef.parse(MAIN)) is there


def test_a_fetch_completes_what_a_worker_downloaded(site: Site, hub: Path) -> None:
    """A worker downloads the files it reads at first; the fetch gets the rest once."""
    _worker_download(hub, "config.json")
    planned = _plan(times=False)
    assert f"model {MAIN}" in _fetch(planned).fetched
    site.asked.clear()
    assert not _fetch(planned).fetched and not site.asked


@pytest.mark.parametrize("change", [Path.unlink, lambda path: path.write_bytes(b"")], ids=["gone", "cut"])
def test_a_file_lost_after_the_fetch_is_missing(change: Callable[[Path], object], hub: Path) -> None:
    """The record holds each file and its size."""
    planned = _plan()
    _fetch(planned)
    change((hub / "models--org--main" / "snapshots" / COMMIT / "model.safetensors").resolve())
    assert MAIN in planned.missing_text and _fetch(planned).fetched == (f"model {MAIN}",)
    assert not planned.missing_text


def test_a_file_no_longer_called_unused_is_fetched(site: Site, packaged: Packaged) -> None:
    """A corrected catalogue entry makes the model missing until the file is there."""
    planned = _plan()
    _fetch(planned)
    use_packaged(replace(packaged, catalogue=_catalogue(site, unused="[]")))
    assert MAIN in planned.missing_text
    site.asked.clear()
    assert _fetch(planned).fetched == (f"model {MAIN}",)
    assert any(LEFT_OUT in request for request in site.asked)


def _modes(folder: Path) -> Mapping[Path, int]:
    return {p: stat.S_IMODE(p.lstat().st_mode) for p in folder.rglob("*") if not p.is_symlink()}


@pytest.fixture
def private_umask() -> Iterator[None]:
    """Make new files the user's alone."""
    before = os.umask(0o077)
    yield
    os.umask(before)


@pytest.mark.usefixtures("private_umask")
def test_a_fetch_in_a_shared_cache_shares_what_it_made_and_nothing_else(hub: Path) -> None:
    """New files and folders, the locks and the record too, get the group's rights of the top folder."""
    hub.mkdir(parents=True)
    hub.chmod(0o2770)
    other = hub / "models--org--aligner" / "blobs" / "of-before"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"x")
    before = _modes(hub)
    _fetch(_plan())
    after = _modes(hub)
    assert {p: after[p] for p in before} == dict(before)
    made = {p: mode for p, mode in after.items() if p not in before}
    assert any(".locks" in p.parts for p in made) and any(p.suffix == ".json" for p in made)
    for path, mode in made.items():
        wanted = 0o070 if path.is_dir() else 0o060
        assert mode & wanted == wanted and not mode & 0o007, path


@pytest.mark.usefixtures("private_umask")
def test_a_fetch_in_a_private_cache_follows_the_umask(hub: Path) -> None:
    """A top folder without rights for its group shares nothing."""
    _fetch(_plan())
    assert not any(mode & 0o077 for mode in _modes(hub).values())


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="root writes everywhere")
def test_a_folder_this_user_cannot_write_is_named(hub: Path) -> None:
    """As one another user made: the message has its path, and the other models are fetched."""
    locks = hub / ".locks" / "models--org--aligner"
    locks.mkdir(parents=True)
    locks.chmod(0o500)
    try:
        with pytest.raises(FetchFailed) as failed:
            _fetch(_plan())
    finally:
        locks.chmod(0o700)
    assert str(locks) in str(failed.value) and is_there(ModelRef.parse(MAIN))


def test_a_model_named_by_a_branch_is_fetched_at_its_commit(capsys: pytest.CaptureFixture[str]) -> None:
    """The command asks the Hub for the commit and prints it, to be named in the offline call."""
    assert main(["fetch", f"{TASK.name}/b:cpu=org/main@main"]) == 0
    assert f"fetched: model {MAIN}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("item", "said"),
    [
        ("words", "is not TASK/BACKEND:DEVICE"),
        (f"{TASK.name}/c:cpu", "has no backend 'c'; it has b"),
        (f"{TASK.name}/b:cpu", f"name it, for example {TASK.name}/b:cpu={MAIN}"),
        (f"{TASK.name}/b:cpu=local:/data/m", "cannot be fetched"),
        (f"{TASK.name}/b:cpu=else/m@{COMMIT}", "not in the allowed sources"),
    ],
)
def test_an_item_that_cannot_be_read_says_what_to_write(
    item: str, said: str, site: Site, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is fetched."""
    assert main(["fetch", item]) == 1
    assert said in capsys.readouterr().err and not site.asked


def test_the_files_left_out_are_a_catalogue_2_5_field(site: Site) -> None:
    """A document of an older format that carries it is refused."""
    text = "entries:\n" + _entry("org/main", COMMIT, more=", unused: ['*.bin']")
    assert Catalogue.load("format: catalogue@2.5\n" + text).unused_files("org/main", COMMIT) == ("*.bin",)
    assert not _catalogue(site).unused_files("org/main", "b" * 40)
    with pytest.raises(ValueError, match="catalogue@2.5"):
        Catalogue.load("format: catalogue@2.4\n" + text)
