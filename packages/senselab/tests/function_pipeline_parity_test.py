"""A pipeline (draft) is called as a tool is: each thing a user does with a call gives the same for both."""

import inspect
import pydoc
import re
from collections.abc import Callable, Iterator
from operator import attrgetter
from pathlib import Path
from typing import Any

import pytest
from pipeline_fixture import on_this_computer, recording
from senselab._api.call import ApiError
from senselab_core.cli import main
from senselab_core.kernel.signals import RegularSeries

import senselab as sl

pytestmark = pytest.mark.logic

TOOL = sl.signal.Resample(target_rate=8_000)


@sl.pipeline
def resample(series: RegularSeries, *, target_rate: int = 8_000) -> Any:  # noqa: ANN401
    """The tool alone, as a pipeline."""
    return {"series": sl.signal.resample(series, target_rate=target_rate).series}


Use = Callable[[Any, Path], object]
"""What a user does with a tool or a pipeline and a recording, and what is seen of it."""


RESULTS: dict[tuple[str, Path], Any] = {}
"""The result of the tool and of the pipeline on a recording."""


def _data(path: Path) -> Any:  # noqa: ANN401
    return sl.Dataset.from_mapping({"a": {"series": path}, "b": {"series": path}})


def _gave(results: Any) -> object:  # noqa: ANN401
    """Return the outputs each record gave, by the store's entry and the identity of each."""
    return [(r.id, list(o.outputs), dict(o.entries), dict(o.identities)) for r, o in results]


def _of_result(read: Callable[[Any], object]) -> Use:
    """Read the result of one call, made once for the module."""

    def use(target: Any, path: Path) -> object:  # noqa: ANN401
        key = (target.name, path)
        if key not in RESULTS:
            RESULTS[key] = target(path)
        return read(RESULTS[key])

    return use


def _described(target: Any, path: Path) -> object:  # noqa: ANN401, ARG001
    """Return what `describe` says of the inputs, the outputs, and the settings' names, types, and values.

    A port of a tool has a text of its own before that of its type, which a function has no place for.
    """
    said = sl.describe(target)
    for port in said["inputs"]["properties"].values():
        port["description"] = re.sub(r"^.* Give (.*)\.$", r"\1", port["description"])
    for port in said["outputs"]["properties"].values():
        port.pop("description", None)
    settings = {n: p["type"] for n, p in said["params"]["properties"].items()}
    ports = [{n: said[side][n] for n in ("properties", "required", "$defs")} for side in ("inputs", "outputs")]
    return _one_name(said["task"]), settings, ports


def _explained(target: Any, path: Path, capsys: pytest.CaptureFixture[str]) -> object:  # noqa: ANN401
    """Return the words of each line that `senselab explain` prints, without names, numbers, and times."""
    results = target.map(_data(path))
    [node] = {e.node for e in results.run.events() if e.node}
    capsys.readouterr()
    assert main(["explain", str(results.run.run_dir), node]) == 0
    return [[w for w in line.split() if w.isalpha() and w != node] for line in capsys.readouterr().out.splitlines()]


USES: dict[str, Use] = {
    "positional": lambda target, path: target(path),
    "by name": lambda target, path: target(series=path),
    "map": lambda target, path: _gave(target.map(_data(path))),
    "map with bind": lambda target, path: _gave(
        target.map(sl.Dataset.from_mapping({"a": {"left": path, "right": path}}), bind={"series": "left"})
    ),
    "sl.run": lambda target, path: _gave(sl.run(target, _data(path))),
    "sl.plan": lambda target, path: [n.task for n in sl.plan(target, _data(path)).graph.nodes],
    "with_params": lambda target, path: target.with_params(target_rate=4_000)(path),
    "the settings": lambda target, path: [dict(t.params) for t in (target, target.with_params(target_rate=4_000))],
    "a setting": lambda target, path: target.params.target_rate,
    ".outputs": _of_result(lambda result: result.outputs),
    "an output": _of_result(lambda result: result.series),
    **{
        f".{name}": _of_result(attrgetter(name))
        for name in (
            *("origins", "checksum", "entry", "context", "placement", "output_identity", "reused"),
            *("lineage_digest", "language", "reply_notes", "store"),
        )
    },
    ".given": _of_result(lambda result: result.given.given),
    "lineage": _of_result(lambda result: str(result.lineage())),
    "lineage of an output": _of_result(lambda result: str(result.lineage("series"))),
    "print of a result": _of_result(str),
    "describe": _described,
    "the signature": lambda target, path: [
        (p.name, p.kind) for p in inspect.signature(target).parameters.values() if p.name in ("self", "series")
    ],
    # each is refused
    "an unknown output": _of_result(lambda result: result.other),
    "lineage of an unknown output": _of_result(lambda result: result.lineage("other")),
    "a wrong type": lambda target, path: target(3),
    "a list for one value": lambda target, path: target([path]),
    "a dataset in the call": lambda target, path: target(_data(path)),
    "a result for its value": lambda target, path: target(target(path)),
    "a file that is not there": lambda target, path: target(path.with_name("none.wav")),
    "a file that is no sound": lambda target, path: target(Path(__file__)),
    "a missing input": lambda target, path: target(),
    "too many inputs": lambda target, path: target(path, path),
    "an unknown setting in the call": lambda target, path: target(path, speed=2),
    "an unknown setting": lambda target, path: target.with_params(speed=2),
    "map of a file": lambda target, path: target.map(path),
    "map of nothing": lambda target, path: target.map(),
    "sl.run with no dataset": lambda target, path: sl.run(target),
}


def _seen(use: Use, target: Any, path: Path) -> object:  # noqa: ANN401
    """Return what `use` gives, or the error it raises, with the tool's and the pipeline's name written as one.

    An error's `fix` is left out: it lists the names a call takes, and that of a pipeline takes its settings too.
    """
    try:
        seen = use(target, path)
    except ApiError as error:
        seen = {n: repr(v) for n, v in error.to_dict().items() if n != "fix"}
    except (AttributeError, LookupError) as error:
        seen = {type(error).__name__: str(error)}
    if isinstance(seen, dict) and all(isinstance(v, str) for v in seen.values()):
        return {n: _one_name(v) for n, v in seen.items()}
    return _one_name(seen) if isinstance(seen, str) else seen


def _one_name(said: str) -> str:
    return said.replace("signal.resample", "resample").replace("task 'resample'", "pipeline 'resample'")


@pytest.fixture(scope="module")
def talk(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A recording, in a store that holds what the tool gives of it: every use is served from there, for both."""
    root = tmp_path_factory.mktemp("parity")
    path = recording(root / "talk.wav")
    with on_this_computer(root / "store"):
        for made in (TOOL, TOOL.with_params(target_rate=4_000)):
            made(path)
        yield path


@pytest.mark.parametrize("use", USES)
def test_a_pipeline_is_used_as_a_tool_is(use: str, talk: Path) -> None:
    """What `use` gives, or how it is refused, is the same for a tool and a pipeline of that tool alone."""
    tool, function = (_seen(USES[use], target, talk) for target in (TOOL, resample))
    assert tool == function


def test_explain_and_help_say_the_same(talk: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`senselab explain` prints the same lines, and `help` the signature and the text of the function."""
    assert _explained(TOOL, talk, capsys) == _explained(resample, talk, capsys)
    for target in (sl.signal.resample, resample):
        said = pydoc.plain(pydoc.render_doc(target))
        unbroken = "".join(said.split())
        assert "resample(series:" in unbroken and "target_rate:int" in unbroken
        assert str(inspect.getdoc(target)).splitlines()[0] in said and "class Pipeline" not in said
