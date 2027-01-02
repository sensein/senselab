"""What senselab says of an offline run that lacks a model or environment, and what `senselab.fetch` leaves to it."""

import functools
import hashlib
import shlex
import threading
import warnings
from collections.abc import Callable, Iterator
from fnmatch import fnmatch
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy
import pytest
import soundfile
from huggingface_hub import constants
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment.mms import ADAPTER_FILES
from senselab.audio.tasks.speaker_roles.whisper_child_adult import CHECKPOINT
from senselab.cli import main
from senselab.evaluation import compare
from senselab.evaluation.tools import AnyTool
from senselab.text.tasks.syntax import stanza as syntax
from senselab.video.tasks.body_pose import rtmw
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.downloads import NotOnThisComputer, Used, fetch
from senselab_core.runtime.layout import LayoutDataset
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.stage import stage_url

import senselab as sl

pytestmark = pytest.mark.logic

SPEECH = CATALOGUE.default("audio.speech_to_text").ref
READ_BY = {
    "nvidia/audio-flamingo-3-hf": (
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ),
    "openai/whisper-large-v3": ("config.json", "model.safetensors", "preprocessor_config.json"),
    "facebook/mms-1b-all": (*ADAPTER_FILES, "adapter.eng.safetensors"),
    "facebook/vjepa2-vitl-fpc64-256": ("config.json", "model.safetensors", "video_preprocessor_config.json"),
    "facebook/vjepa2-vitg-fpc64-256": ("config.json", "model.safetensors", "video_preprocessor_config.json"),
    "facebook/sam3": (
        "config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ),
    rtmw.MODEL_ID: (rtmw.MODEL_FILE,),
    syntax.MODEL_ID: tuple(f"models/{name}" for name in syntax.FILES),
    "AlexXu811/whisper-child-adult": (CHECKPOINT,),
    "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes": ("config.json", "model.safetensors"),
    "ibm-granite/granite-embedding-small-english-r2": (
        "1_Pooling/config.json",
        "config.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ),
    "sentence-transformers/all-MiniLM-L6-v2": (
        "1_Pooling/config.json",
        "modules.json",
        "config.json",
        "model.safetensors",
        "sentence_bert_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ),
}
"""What the worker of each model with files left out reads of it."""


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ExecutionProfile]:
    """Use an offline profile with an empty hub cache and empty folders for environments."""
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    roots = {"isolated": str(tmp_path / "envs"), "server": str(tmp_path / "envs")}
    profile = ExecutionProfile.load("laptop", {"network": "offline", "env_roots": roots})
    with sl.use(execution=profile):
        yield profile


def _recording(tmp_path: Path) -> LayoutDataset:
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    return sl.Dataset.layout(tmp_path / "bids")


@pytest.mark.parametrize("read", [sl.Dataset.layout, sl.Dataset.files], ids=["layout", "files"])
def test_planning_warns_of_what_is_missing_and_running_is_refused(
    read: Callable[[Path], Dataset], offline: ExecutionProfile, tmp_path: Path
) -> None:
    """Both name the model at its commit, and end with a command that holds no path of the user's."""
    _recording(tmp_path)
    dataset = read(tmp_path / "bids")
    with pytest.warns(UserWarning, match="it is offline, and this is not on this computer") as said:
        planned = sl.plan(sl.audio.SpeechToText(), dataset)
    assert f"- model {SPEECH} (used by 'call')" in str(said[0].message)
    with pytest.raises(NotOnThisComputer, match=str(SPEECH)) as refused:
        sl.run(sl.audio.SpeechToText(), dataset)
    line = str(refused.value).splitlines()[-1]
    assert line.startswith("senselab fetch audio.speech_to_text/transformers:") and str(tmp_path) not in line
    assert planned.missing_text.splitlines()[-1] == line
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        online = offline.model_copy(update={"network": "online"})
        assert sl.plan(sl.audio.SpeechToText(), dataset, execution=online)


@pytest.mark.usefixtures("offline")
def test_a_refused_run_leaves_a_chosen_store_as_the_plan_laid_it_out(tmp_path: Path) -> None:
    """The store is read for stored results before the refusal, and nothing is written to it."""
    chosen = tmp_path / "chosen"
    with sl.use(store=chosen), pytest.warns(UserWarning, match="not on this computer"):
        planned = sl.plan(sl.audio.SpeechToText(), _recording(tmp_path))
    laid_out = sorted(chosen.rglob("*"))
    assert laid_out
    with pytest.raises(NotOnThisComputer):
        planned.run()
    assert sorted(chosen.rglob("*")) == laid_out
    assert [p.name for p in laid_out if p.is_file()] == ["pydra-store.json"]


@pytest.mark.usefixtures("offline")
def test_a_call_keeps_the_command_on_its_own_line() -> None:
    """The envelope has a code of its own."""
    with pytest.raises(ApiError) as raised:
        sl.audio.speech_to_text(Audio.from_array(numpy.zeros((1, 16000), dtype=numpy.float32), 16000))
    assert raised.value.envelope.code == "not_on_this_computer"
    assert str(raised.value).splitlines()[-1].startswith("senselab fetch ")


@pytest.mark.usefixtures("offline")
def test_a_comparison_goes_on_without_a_tool_whose_commit_cannot_be_looked_up(tmp_path: Path) -> None:
    """A model named by a branch needs the Hub at planning; its tool is refused, and the other is scored."""
    dataset = _recording(tmp_path)
    [record] = dataset.records()
    tools: dict[str, AnyTool] = {
        "branch": sl.audio.SpeechToText(model="openai/whisper-tiny@main"),
        "given": {record.id: "a"},
    }
    result = compare(tools, dataset, metric=lambda _, output: float(output != "a"), references={record.id: "a"})
    branch, given = result.scores
    assert (branch.refused, given.scored) == (1, 1)
    assert "name the model by its commit" in (result.tools[0].refusal or "")


@pytest.mark.usefixtures("offline")
def test_a_refused_license_comes_before_any_download(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The plan's fetch, its run and the command say so first; the command says what to add for each model."""
    with pytest.warns(UserWarning):
        planned = sl.plan(sl.audio.SceneQuality(), _recording(tmp_path))
    with pytest.raises(LicenseRefused, match="pyannote/brouhaha"):
        sl.fetch(planned)
    with pytest.raises(LicenseRefused, match="pyannote/brouhaha"):
        planned.run()
    arguments = shlex.split(planned.missing_text.splitlines()[-1])[1:]
    arguments[arguments.index("--profile") + 1] = "laptop"
    assert main(arguments) == 1
    assert "add: --accept pyannote/brouhaha" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists() and not (tmp_path / "envs").exists()


@pytest.mark.usefixtures("offline")
def test_the_encoder_a_fetch_keeps_is_the_one_the_maai_worker_finds(tmp_path: Path) -> None:
    """The worker looks for a file at a URL by its sha256, in the folder of the hub's library."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "encoder.pt").write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/encoder.pt"
    host = next(b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name) if b.env.kind == "host")
    try:
        ref = ModelRef.parse(f"url:{url}#sha256={digest}")
        assert fetch([Used(host, "cpu", (ref,))], ExecutionProfile.load()).fetched == (f"model {ref}",)
    finally:
        server.shutdown()
        server.server_close()

    def never(url: str, target: Path) -> None:
        raise AssertionError(f"{url} is asked for again")

    kept = stage_url(url, digest, Path(constants.HF_HOME) / "senselab", never, offline=True)
    assert kept.read_bytes() == b"weights"


def test_no_file_left_out_is_one_its_worker_reads() -> None:
    """A wrong pattern would let an offline run start that cannot load its model."""
    unused = {e.id: e.unused for e in CATALOGUE.entries if e.unused}
    assert unused.keys() == READ_BY.keys()
    for name, patterns in unused.items():
        assert not [file for file in READ_BY[name] for pattern in patterns if fnmatch(file, pattern)]
