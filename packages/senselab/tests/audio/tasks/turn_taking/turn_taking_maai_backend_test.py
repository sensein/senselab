"""The `maai` backend of `audio.turn_taking`: its frames, faults, pinned files and the isolated worker's contract."""

import hashlib
import http.server
import json
import multiprocessing
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable
from multiprocessing.context import BaseContext, SpawnProcess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy
import pytest
import turn_taking_fixture as fx
from huggingface_hub import constants
from huggingface_hub.utils._http import default_client_factory
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.turn_taking import maai as worker
from senselab.signal.tasks import series
from senselab.url_files import download
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.execution.workers import companions_init
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.models import WEIGHTS
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, InfrastructureFault, ResourceFault
from senselab_worker.stage import stage_url

RATE = 16_000
FRAME = 1_600
FRAME_NS = 100_000_000
MEASURES = ("p_now", "p_future", "vad", "p_bc")
SHARES_ATOL = 1e-3
"""How far from 1 the two speakers' shares of a projection may sum."""
MODEL = {"source": "hf", "id": worker.MODEL_ID, "identity": "a" * 40}
COMPANIONS = companions_init(REGISTRY.backends("audio.turn_taking")[0])["companions"]
BACKCHANNEL, ENCODER = (COMPANIONS[role] for role in (worker.BACKCHANNEL_MODEL, worker.ENCODER))


def _audio(samples: int, names: tuple[str, ...] = ("ann", "bob"), rate: int = RATE, seed: int = 0) -> Audio:
    rng = numpy.random.default_rng(seed)
    x = (0.3 * rng.uniform(-1, 1, (len(names), samples))).astype(numpy.float32)
    return _held(tuple(ChannelInfo(name=n, type="audio", units="FS") for n in names), x, rate)


def _held(channels: tuple[ChannelInfo, ...], x: numpy.ndarray, rate: float) -> Audio:
    group = RegularGroup(channels=channels, sampling_rate=rate, data=x)
    audio: Audio = series.recording_of(Audio, group, TimeAnchor(clock_id=fx.CLOCK, absolute_start_ns=None))
    return audio


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _run(
    items: list[dict[str, Any]],
    model: object | None = None,
    faults: dict[str, Any] | None = None,
    **params: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = worker.load({"stub": True, "device": "cpu"}) if model is None else worker.State(model)
    return worker.handle(state, items, {"backend_params": {}, **params, **({FAULT_KEY: faults} if faults else {})})


def _frames(result: dict[str, Any]) -> Intervals:
    assert "outputs" in result, result
    out = from_wire_form(result["outputs"]["frames"])
    assert isinstance(out, Intervals)
    return out


def _values(result: dict[str, Any]) -> numpy.ndarray:
    values = _frames(result).values
    assert values is not None
    return values


@pytest.mark.logic
@pytest.mark.parametrize(("samples", "count"), [(FRAME, 1), (2 * FRAME - 1, 1), (10 * FRAME, 10), (10 * FRAME + 7, 10)])
def test_a_row_is_100_ms_of_audio_and_a_last_partial_frame_has_none(samples: int, count: int) -> None:
    """Row `k` is the frame `[k, k + 1)` of 100 ms, whose end is all the audio its projection has seen."""
    audio = _audio(samples)
    out = _frames(_run([_item("a", audio)])[0])
    assert out.start_ns.tolist() == [k * FRAME_NS for k in range(count)]
    assert out.end_ns.tolist() == [(k + 1) * FRAME_NS for k in range(count)]
    assert out.time_step_ns == FRAME_NS and out.clock_id == audio.anchor.clock_id


@pytest.mark.logic
def test_a_column_is_a_measure_of_the_speaker_its_channel_names() -> None:
    """The columns are each measure for the first channel's speaker, then the second's; `backchannel` off drops one."""
    [full] = _run([_item("a", _audio(3 * FRAME))])
    assert _frames(full).value_names == tuple(f"{m}.{s}" for m in MEASURES for s in ("ann", "bob"))
    assert set(_frames(full).value_units) == {"1"}
    [short] = _run([_item("a", _audio(3 * FRAME))], backchannel=False)
    assert _frames(short).value_names == tuple(f"{m}.{s}" for m in MEASURES[:3] for s in ("ann", "bob"))
    assert numpy.array_equal(_values(short), _values(full)[:, :6])


class Streams:
    """MaAI's wrapper with a fake model: one result per chunk, telling which channel it was given and the step."""

    def __init__(self, mode: str, dropped: int = 0) -> None:
        """Answer in `mode`, dropping the last `dropped` results."""
        self.mode, self.dropped, self.step = mode, dropped, 99
        self.result_dict_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.chunks: list[tuple[int, int]] = []

    def reset_runtime_state(self) -> None:
        """Start a stream over."""
        self.step, self.chunks = 0, []

    def process(self, x1: numpy.ndarray, x2: numpy.ndarray) -> None:
        """Queue the result of a chunk: `p_now` is each channel's first sample, `p_bc` the second channel's."""
        assert x1.dtype == x2.dtype == numpy.float32 and x1.flags.c_contiguous and x2.flags.c_contiguous
        self.chunks.append((x1.size, x2.size))
        self.step += 1
        print("MaAI writes a line a frame")
        a, b = float(x1[0]), float(x2[0])
        out = {"p_now": [a, b], "p_future": [b, a], "vad": [self.step / 100, 0.0]}
        self.result_dict_queue.put(out if self.mode == "vap" else {"p_bc": b, "p_bc_detect": 0.0})


def _projector(vap: Streams, bc: Streams) -> worker.Projector:
    models = worker.Models({}, "", "cpu", "float32")
    models.build = lambda mode, checkpoint: vap if mode == "vap" else bc  # type: ignore[method-assign]
    return worker.Projector(models, at_once=1)


@pytest.mark.logic
def test_each_listener_s_backchannels_are_read_with_the_listener_on_the_second_channel(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MaAI's `bc` predicts its second channel's speaker, so each speaker is once second, on a stream of its own."""
    x = numpy.zeros((2, 3 * FRAME), dtype=numpy.float32)
    x[0], x[1] = 0.25, 0.75
    vap, bc = Streams("vap"), Streams("bc")
    projector = _projector(vap, bc)
    out = projector.frames(x, True, "multi-condition")
    assert out.shape == (3, 8)
    assert (out[:, [0, 1, 2, 3]] == [0.25, 0.75, 0.75, 0.25]).all()
    assert (out[:, [6, 7]] == [0.25, 0.75]).all()
    assert vap.chunks == bc.chunks == [(FRAME, FRAME)] * 3
    again = projector.frames(x, True, "multi-condition")
    assert numpy.array_equal(again, out) and capsys.readouterr().out == ""


@pytest.mark.logic
def test_a_stream_that_gives_fewer_results_than_frames_is_a_fault() -> None:
    """A missing frame would shift every later row, so the item fails."""

    class Lossy(Streams):
        def process(self, x1: numpy.ndarray, x2: numpy.ndarray) -> None:
            if self.step:
                self.step += 1
                return
            super().process(x1, x2)

    [result] = _run([_item("a", _audio(3 * FRAME))], model=_projector(Lossy("vap"), Streams("bc")))
    assert isinstance(result["error"], ValueError) and "1 frames" in str(result["error"])


@pytest.mark.logic
def test_a_projection_that_is_not_finite_is_a_fault() -> None:
    """A NaN from the model fails the item: nothing stands in for the missing projection."""
    model = SimpleNamespace(frames=lambda x, backchannel, checkpoint: numpy.full((3, 8), numpy.nan))
    [result] = _run([_item("a", _audio(3 * FRAME))], model=model)
    assert isinstance(result["error"], ValueError) and "finite" in str(result["error"])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"),
    [
        (_audio(2 * FRAME, names=("a",)), "one speaker per channel"),
        (_audio(2 * FRAME, names=("a", "b", "c")), "one speaker per channel"),
        (_audio(2 * FRAME, rate=8_000), "16000 Hz"),
        (_audio(FRAME - 1), "at least"),
    ],
    ids=["mono", "three channels", "rate", "short"],
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Audio that is not two channels at the model's rate, or holds no frame, fails its item with the reason."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(FRAME * (3 + n), seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_values(faulted[2]), _values(clean[2]))


@pytest.mark.logic
@pytest.mark.parametrize("given", [{"bogus": 1}, {"checkpoint": "other"}])
def test_an_unknown_backend_param_or_checkpoint_is_an_error(given: dict[str, Any]) -> None:
    """The request fails, naming the param."""
    with pytest.raises(ValueError, match="bogus|other"):
        _run([_item("a", _audio(FRAME))], backend_params=given)


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    for init in ({"model": {**MODEL, "identity": "main"}}, {"stub": True, "bogus": 1}, {"stub": True, "model": MODEL}):
        with pytest.raises(ValueError):
            worker.load(init)


BODY = b"a checkpoint"
SHA = hashlib.sha256(BODY).hexdigest()


def _served(body: bytes, calls: list[str]) -> Callable[[str, Path], None]:
    def download(url: str, target: Path) -> None:
        calls.append(url)
        target.write_bytes(body)

    return download


@pytest.mark.logic
def test_a_url_file_is_staged_once_and_checked_by_its_digest(tmp_path: Path) -> None:
    """The first call downloads and verifies; the second reads the kept file, offline too; no partial file is left."""
    calls: list[str] = []
    path = stage_url("https://host/f.pt", SHA, tmp_path / "c", _served(BODY, calls), offline=False)
    assert path.read_bytes() == BODY and calls == ["https://host/f.pt"]
    assert stage_url("https://host/f.pt", SHA, tmp_path / "c", _served(b"", calls), offline=True) == path
    assert len(calls) == 1 and [p.name for p in (tmp_path / "c").iterdir()] == [path.name]


@pytest.mark.logic
def test_a_url_file_of_another_digest_is_refused_and_not_kept(tmp_path: Path) -> None:
    """Bytes other than the pinned ones are never loaded; a damaged kept file is fetched again."""
    calls: list[str] = []
    with pytest.raises(ValueError, match="sha256"):
        stage_url("https://host/f.pt", SHA, tmp_path, _served(b"other", calls), offline=False)
    assert not list(tmp_path.iterdir())
    path = stage_url("https://host/f.pt", SHA, tmp_path, _served(BODY, calls), offline=False)
    path.write_bytes(b"damaged")
    assert stage_url("https://host/f.pt", SHA, tmp_path, _served(BODY, calls), offline=False) == path
    assert path.read_bytes() == BODY and len(calls) == 3


@pytest.mark.logic
def test_offline_an_unstaged_url_file_is_an_error_naming_it(tmp_path: Path) -> None:
    """Offline nothing is downloaded: the error says which file is missing and how to stage it."""
    calls: list[str] = []
    with pytest.raises(FileNotFoundError, match="https://host/f.pt"):
        stage_url("https://host/f.pt", SHA, tmp_path, _served(BODY, calls), offline=True)
    assert not calls


class Served(http.server.BaseHTTPRequestHandler):
    """Serves `BODY` at `/f.pt` and 404 elsewhere."""

    def do_GET(self) -> None:  # noqa: N802 - the name the server calls
        """Answer one request."""
        self.send_response(200 if self.path == "/f.pt" else 404)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the server's signature
        """Print nothing."""


@pytest.mark.logic
def test_the_encoder_is_downloaded_by_the_hub_s_client_and_an_http_error_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The client `huggingface_hub` makes, with its trust roots and proxy, fetches the file."""
    made: list[object] = []

    def client() -> Any:  # noqa: ANN401 - the hub's client, whose library its version chooses
        made.append(default_client_factory())
        return made[-1]

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    huggingface_hub.set_client_factory(client)
    with http.server.HTTPServer(("127.0.0.1", 0), Served) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            download(f"{url}/f.pt", tmp_path / "f.pt")
            assert (tmp_path / "f.pt").read_bytes() == BODY
            with pytest.raises(Exception, match="404"):
                download(f"{url}/other.pt", tmp_path / "other.pt")
        finally:
            server.shutdown()
            huggingface_hub.set_client_factory(default_client_factory)
    assert len(made) == 1


def _staged(home: Path) -> dict[str, str]:
    """Lay out a hub cache under `home` that holds every checkpoint at its pin, and return each one's path."""
    pins = [(file, MODEL["id"], MODEL["identity"]) for file in worker.VAP_FILES.values()]
    paths = {}
    for file, repo, revision in [*pins, (worker.BACKCHANNEL_FILE, BACKCHANNEL["id"], BACKCHANNEL["identity"])]:
        path = home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(BODY)
        paths[file] = str(path)
    return paths


STAGED = (MODEL, BACKCHANNEL, ENCODER)
STAGING = """
import json, sys
from senselab.audio.tasks.turn_taking import maai
assert "huggingface_hub" not in sys.modules
maai.staged(*json.loads(sys.argv[1]))
"""


@pytest.mark.logic
@pytest.mark.parametrize("missing", [None, worker.BACKCHANNEL_FILE, *worker.VAP_FILES.values()])
def test_staging_offline_with_the_real_hub_in_a_fresh_process_names_the_missing_file(
    missing: str | None, tmp_path: Path
) -> None:
    """The worker is the first to import the hub. It reads each checkpoint at its pin, then the encoder, not staged."""
    paths = _staged(tmp_path)
    if missing is not None:
        Path(paths[missing]).unlink()
    environment = {**os.environ, "HF_HOME": str(tmp_path), "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1"}
    done = subprocess.run(  # noqa: S603 - this interpreter and the text above
        [sys.executable, "-c", STAGING, json.dumps(STAGED)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    error = done.stderr.strip().splitlines()[-1]
    encoder = f"FileNotFoundError: {ENCODER['id']} is not staged"
    assert error.startswith(encoder) if missing is None else "LocalEntryNotFoundError" in done.stderr, done.stderr


@pytest.mark.logic
def test_each_model_is_built_once_from_its_staged_files_with_the_hub_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MaAI is given local files, at the trained rate and context, and cannot reach the hub."""
    paths = _staged(tmp_path)
    built: list[dict[str, Any]] = []

    def build(**kwargs: Any) -> object:  # noqa: ANN401
        assert constants.HF_HUB_OFFLINE
        built.append(kwargs)
        return SimpleNamespace(**kwargs, vap=SimpleNamespace(parameters=fake_parameters))

    modules: dict[str, dict[str, Any]] = {"maai": {}, "maai.input": {"Base": object}, "maai.model": {"Maai": build}}
    for name, held in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**held))
    monkeypatch.delitem(sys.modules, "pyaudio", raising=False)
    monkeypatch.delitem(sys.modules, "pygame", raising=False)
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    encoder = tmp_path / "senselab" / f"{ENCODER['identity']}.pt"
    encoder.parent.mkdir()
    encoder.write_bytes(BODY)
    digest = SimpleNamespace(hexdigest=lambda: ENCODER["identity"])
    monkeypatch.setattr(hashlib, "file_digest", lambda file, name: digest)
    models = worker.Models(*worker.staged(*STAGED), "cpu", "float32")
    first = models.build("vap", "multi-condition")
    assert models.build("vap", "multi-condition") is first
    models.build("vap", "standard")
    models.build("bc", worker.BACKCHANNEL_FILE)
    want = [("vap", paths[file]) for file in worker.VAP_FILES.values()] + [("bc", paths[worker.BACKCHANNEL_FILE])]
    assert [(k["mode"], k["local_model"]) for k in built] == want
    for kwargs in built:
        assert (kwargs["frame_rate"], kwargs["context_len_sec"], kwargs["device"]) == (10, 20, "cpu")
        assert kwargs["cpc_model"] == str(encoder)


FAKE_MAAI = """
import os, pathlib, queue, threading, time, types

class Odd(Exception):
    "It is sent, and cannot be made again where it is received."
    def __init__(self, first, second):
        super().__init__("odd")

class Maai:
    weight = types.SimpleNamespace(dtype="torch.float32", is_floating_point=lambda: True)
    vap = types.SimpleNamespace(parameters=lambda: [Maai.weight])

    def __init__(self, mode, **kwargs):
        self.mode, self.result_dict_queue = mode, queue.Queue()

    def reset_runtime_state(self):
        self.met = False

    def meet(self):
        "Wait until MEET passes are under way at once."
        here = pathlib.Path(os.environ["MEET_IN"])
        (here / f"{os.getpid()}-{id(self)}").touch()
        while len(list(here.iterdir())) < int(os.environ["MEET"]):
            time.sleep(0.01)
        self.met = True

    def process(self, x1, x2):
        if self.mode == "vap" and x1[0] == 6:
            raise ValueError("six")
        self.met or self.meet()
        a, b = float(x1[0]), float(x2[0])
        if self.mode == "bc" and b == 9:
            raise ValueError("nine")
        if self.mode == "bc" and b == 5:
            threading.Event().wait()
        if self.mode == "bc" and b == 7:
            raise Odd(1, 2)
        if self.mode == "bc" and b == 8:
            os._exit(1)
        out = {"p_now": [a, b], "p_future": [b, a], "vad": [a, a]}
        self.result_dict_queue.put(out if self.mode == "vap" else {"p_bc": b})
"""
"""MaAI's wrapper with a fake model, whose first frame of a pass waits for the other passes.

A second speaker of 9 raises in the backchannel model, 7 raises `Odd`, 8 ends the process and 5 never
finishes. A first speaker of 6 raises in the projection model.
"""
PASSES = """
import builtins, json, os, sys
from multiprocessing import connection, context
import numpy
from senselab.audio.tasks.turn_taking import maai

projector = maai.Projector(maai.Models({}, "", "cpu", "float32"), at_once=int(sys.argv[1]))
projector.warm()
CALLS = {
    "send": (connection.Connection, "send"),
    "recv": (connection.Connection, "recv"),
    "start": (context.SpawnProcess, "start"),
}

def fail(call, error, after):
    "Make one call raise: the one that follows `after` others."
    owner, name = CALLS[call]
    real, left = getattr(owner, name), [after]
    def once(*args, **kwargs):
        left[0] -= 1
        if left[0] == -1:
            raise getattr(builtins, error)(call)
        return real(*args, **kwargs)
    setattr(owner, name, once)

for first, second, *fault in json.loads(sys.argv[2]):
    if fault:
        fail(*fault)
    x = numpy.full((2, 2 * maai.FRAME_SAMPLES), [[first], [second]], dtype=numpy.float32)
    try:
        print(json.dumps(projector.frames(x, True, "multi-condition").tolist()), flush=True)
    except BaseException as exc:
        print(json.dumps([type(exc).__name__, str(exc)]), flush=True)
os.kill(os.getpid(), 9)
"""


Dyad = tuple[int, int] | tuple[int, int, str, str, int]
"""The value of each speaker's channel, then a call of `CALLS` that fails, its error and how many go before it."""


def _passes(tmp_path: Path, at_once: int, *dyads: Dyad, meet: int = 1) -> list[Any]:
    """Return the frames, or the error, of each dyad of constant channels, projected in a process killed at the end.

    Reading to the end of its output waits for every process that holds it, so one left running fails the test.
    """
    path = tmp_path / "path"
    (path / "maai").mkdir(parents=True)
    (tmp_path / "met").mkdir()
    (path / "torch.py").write_text("def set_num_threads(n): assert n == 1")
    (path / "maai" / "__init__.py").touch()
    (path / "maai" / "input.py").write_text("class Base: pass")
    (path / "maai" / "model.py").write_text(FAKE_MAAI)
    search = os.pathsep.join([str(path), *filter(None, [os.environ.get("PYTHONPATH")])])
    environment = {**os.environ, "PYTHONPATH": search, "MEET": str(meet), "MEET_IN": str(tmp_path / "met")}
    command = [sys.executable, "-c", PASSES, str(at_once), json.dumps(dyads)]
    done = subprocess.run(command, env=environment, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603 - as above
    lines = done.stdout.splitlines()
    assert len(lines) == len(dyads), done.stderr
    return [json.loads(line) for line in lines]


@pytest.mark.logic
@pytest.mark.parametrize("at_once", [1, 2, 3])
def test_passes_run_at_once_and_give_the_values_of_passes_in_turn(tmp_path: Path, at_once: int) -> None:
    """Every pass waits for `at_once` passes to be under way; their columns are in one order however they ran."""
    row = [1, 2, 2, 1, 1, 1, 1, 2]
    assert _passes(tmp_path, at_once, (1, 2), (2, 1), meet=at_once) == [[row] * 2, [[2, 1, 1, 2, 2, 2, 2, 1]] * 2]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("device", "threads", "at_once", "left"), [("cpu", 1, 1, 1), ("cpu", 2, 2, 1), ("cpu", 8, 3, 1), ("cuda", 8, 1, 8)]
)
def test_as_many_passes_run_at_once_as_torch_has_threads_but_one_on_a_gpu(
    monkeypatch: pytest.MonkeyPatch, device: str, threads: int, at_once: int, left: int
) -> None:
    """No more CPUs are used than torch would, one thread to each pass; a GPU's memory stays in the worker."""
    held = [threads]
    torch = SimpleNamespace(get_num_threads=lambda: held[-1], set_num_threads=held.append)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert worker._at_once(device) == at_once and held[-1] == left  # noqa: SLF001


@pytest.mark.logic
def test_a_failed_pass_fails_its_item_and_the_next_item_is_projected(tmp_path: Path) -> None:
    """An error of a pass elsewhere is raised as its own type; a process that ends is an infrastructure fault."""
    found = _passes(tmp_path, 3, (9, 1), (1, 2), (1, 8), (1, 2))
    assert found[0] == ["ValueError", "nine"]
    assert found[2][0] == "InfrastructureFault"
    assert found[1] == found[3] == [[1, 2, 2, 1, 1, 1, 1, 2]] * 2


@pytest.mark.logic
def test_the_encoder_is_the_one_the_packaged_weights_pin() -> None:
    """The declared digest is that of the list of weights fetched for every env."""
    assert ENCODER["identity"] == WEIGHTS["maai-cpc"]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("dyad", "error"),
    [
        pytest.param((7, 3), "TypeError", id="a result that cannot be read"),
        pytest.param((3, 3, "recv", "MemoryError", 0), "MemoryError", id="memory for the first result"),
        pytest.param((3, 3, "recv", "KeyboardInterrupt", 1), "KeyboardInterrupt", id="interrupt at the second result"),
        pytest.param((3, 3, "send", "MemoryError", 1), "MemoryError", id="memory for the second pass"),
        pytest.param((3, 3, "send", "KeyboardInterrupt", 1), "KeyboardInterrupt", id="interrupt at the second pass"),
    ],
)
def test_after_a_fault_between_processes_the_next_item_has_its_own_results(
    tmp_path: Path, dyad: Dyad, error: str
) -> None:
    """The other process's result of the failed item, of the same length, is not taken for the next item's."""
    found = _passes(tmp_path, 3, dyad, (1, 2), (2, 1))
    assert found[0][0] == error
    assert found[1:] == [[[1, 2, 2, 1, 1, 1, 1, 2]] * 2, [[2, 1, 1, 2, 2, 2, 2, 1]] * 2]


@pytest.mark.logic
def test_a_fault_of_the_worker_s_own_pass_ends_the_passes_under_way(tmp_path: Path) -> None:
    """One of the others never finishes, so the fault is reported only if they are not waited for."""
    found = _passes(tmp_path, 3, (6, 5), (1, 2))
    assert found == [["ValueError", "six"], [[1, 2, 2, 1, 1, 1, 1, 2]] * 2]


@pytest.mark.logic
@pytest.mark.parametrize("after", [0, 1])
def test_a_process_that_cannot_be_started_fails_its_item_only(tmp_path: Path, after: int) -> None:
    """A process ends, the next item cannot start another, and the item after that is projected."""
    found = _passes(tmp_path, 3, (1, 8), (3, 3, "start", "BlockingIOError", after), (1, 2))
    assert [found[0][0], found[1][0]] == ["InfrastructureFault"] * 2
    assert found[2] == [[1, 2, 2, 1, 1, 1, 1, 2]] * 2


@pytest.mark.logic
def test_a_process_that_cannot_be_started_leaves_no_pipe_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both ends are closed, and nothing is held as if a pass had been sent."""
    ends: list[Any] = []
    pipe = multiprocessing.get_context("spawn").Pipe

    def made(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as `Pipe`
        ends.extend(pipe(*args, **kwargs))
        return tuple(ends)

    def start(process: object) -> None:
        raise BlockingIOError("no more processes")

    monkeypatch.setattr(BaseContext, "Pipe", lambda context, *args, **kwargs: made(*args, **kwargs))
    monkeypatch.setattr(SpawnProcess, "start", start)
    helper = worker.Helper(worker.Models({}, "", "cpu", "float32"))
    with pytest.raises(InfrastructureFault):
        helper.send(worker.Pass("bc", "", numpy.zeros((2, 1))))
    assert [end.closed for end in ends] == [True, True]
    with pytest.raises(RuntimeError, match="no pass"):
        helper.answer()


@pytest.mark.logic
def test_a_result_of_another_pass_is_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A result carries the number of its pass, so one left from before is refused, never returned."""
    near, far = multiprocessing.get_context("spawn").Pipe()
    monkeypatch.setattr(BaseContext, "Pipe", lambda context: (near, far.__class__(os.dup(far.fileno()))))
    monkeypatch.setattr(SpawnProcess, "start", lambda process: None)
    helper = worker.Helper(worker.Models({}, "", "cpu", "float32"))
    given = worker.Pass("bc", "", numpy.zeros((2, 1)))
    helper.send(given)
    number, _ = far.recv()
    helper.send(given)
    far.send((number, numpy.zeros((1, 1))))
    with pytest.raises(InfrastructureFault, match="another pass"):
        helper.answer()


@pytest.mark.contract
def test_backend_serves_the_vap_model_and_every_pinned_model_is_in_the_catalogue() -> None:
    """One isolated backend `maai` over the task's default model; the backchannel model is an entry at the same pin."""
    spec = REGISTRY.spec("audio.turn_taking")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"frames": "Intervals"}
    [backend] = REGISTRY.backends("audio.turn_taking")
    assert backend.env.kind == "isolated" and backend.env.name == "maai" and backend.min_input_ns == FRAME_NS
    entry = CATALOGUE.entry(worker.MODEL_ID)
    assert CATALOGUE.default("audio.turn_taking").id == worker.MODEL_ID and list(entry.stacks) == [backend.stack]
    auxiliary, encoder = (CATALOGUE.entry(m["id"]) for m in (BACKCHANNEL, ENCODER))
    assert auxiliary.tasks == encoder.tasks == ()
    assert [e.license.commercial_use for e in (entry, auxiliary, encoder)] == ["yes", "yes", "unknown"]
    assert not entry.license.gated and not auxiliary.license.gated


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in fx.names(
            contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab")), "audio.turn_taking::", "maai::"
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned models, in their env, a content fault leaves batch-mates' frames unchanged."""
    items = [_item(i, _audio(FRAME * (30 + n), seed=n)) for n, i in enumerate("abc")]
    found = real_worker("audio.turn_taking", "maai")
    params = {"backend_params": {"checkpoint": "multi-condition"}}
    clean = found.run(items, params)
    faulted = found.run(items, {**params, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_values(faulted[0]), _values(clean[0]))
    assert numpy.array_equal(_values(faulted[2]), _values(clean[2]))


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.parametrize("checkpoint", ["multi-condition", "standard"])
def test_the_real_frames_are_causal_probabilities(checkpoint: str, real_worker: RealWorkers) -> None:
    """Projections sum to 1 over the speakers, and past the 20 s context a row does not depend on later audio."""
    found = real_worker("audio.turn_taking", "maai")
    params = {"backend_params": {"checkpoint": checkpoint}}
    whole = _audio(FRAME * 250)
    cut = _held(whole.channels, series.samples_of(whole)[:, : FRAME * 210], RATE)
    [full, head] = found.run([_item("full", whole), _item("head", cut)], params)
    values = _values(full)
    assert values.shape == (250, 8) and ((values >= 0) & (values <= 1)).all()
    assert numpy.allclose(values[:, 0] + values[:, 1], 1, rtol=0, atol=SHARES_ATOL)
    assert numpy.allclose(values[:, 2] + values[:, 3], 1, rtol=0, atol=SHARES_ATOL)
    assert numpy.array_equal(_values(head), values[:210])
