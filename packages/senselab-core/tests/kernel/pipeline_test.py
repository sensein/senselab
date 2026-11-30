"""The `Pipeline` builder: it builds a `graph@2.0` document, checks it at build time and lists it without running."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
from senselab_core.kernel.declare import Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import (
    Edge,
    Graph,
    LoopNode,
    PipelineNode,
    RouteNode,
    TaskNode,
    collected,
    graph_digest,
    read_graph,
)
from senselab_core.kernel.pipeline import Composable, Pipeline, PipelineError, UnknownPort


def _registry() -> Registry:
    registry = Registry()
    for name, inputs, outputs in (
        ("speech.diarize", {"audio": "Audio"}, {"segments": "Intervals"}),
        ("speech.chunk", {"audio": "Audio"}, {"clips": "list[Audio]"}),
        ("speech.to_text", {"audio": "Audio"}, {"note": "Annotation"}),
        ("speech.has_speech", {"audio": "Audio"}, {"ok": "bool"}),
        ("speech.pool", {"embeddings": "list[Embedding]"}, {"embedding": "Embedding"}),
        ("speech.embed", {"audio": "Audio"}, {"embedding": "Embedding"}),
        ("speech.converged", {"embedding": "Embedding"}, {"done": "bool"}),
        ("speech.refine", {"embedding": "Embedding", "audio": "Audio"}, {"embedding": "Embedding"}),
    ):
        registry.add_task(
            TaskSpec(name=name, version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams)
        )
    return registry


REGISTRY = _registry()


@dataclass(frozen=True)
class FakeTask:
    """A `Composable` over a declared task of `REGISTRY`."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    backend_params: Mapping[str, Any] = field(default_factory=dict)
    model: str | None = None

    @property
    def spec(self) -> TaskSpec:
        """The declaration of the task in `REGISTRY`."""
        return REGISTRY.spec(self.name)


def _pipeline(name: str = "p") -> Pipeline:
    return Pipeline(name, registry=REGISTRY)


def _to_text() -> Pipeline:
    inner = _pipeline("denoise_then_asr")
    text = inner.add(FakeTask("speech.to_text"), audio=inner.input("audio", "Audio"))
    inner.output(transcript=text.out.note)
    return inner


@pytest.mark.logic
def test_design_example_builds_and_validates() -> None:
    """The design's example: a fan-out per element, a nested pipeline and named outputs, valid as built."""
    p = _pipeline("conversation")
    audio = p.input("audio", "Audio")
    chunk = p.add(FakeTask("speech.chunk"), audio=audio)
    asr = p.add(FakeTask("speech.to_text", {"x": 1}, model="org/m@main"), audio=p.map(chunk.out.clips))
    clean = p.add(_to_text(), audio=audio)
    p.output(transcript=asr.out.note, clean=clean.out.transcript)
    graph = p.graph()
    assert graph.inputs == {"audio": "Audio"}
    assert [n.id for n in graph.nodes] == ["chunk", "to_text", "denoise_then_asr"]
    node = graph.nodes[1]
    assert isinstance(node, TaskNode) and node.task_version == "1" and node.params == {"x": 1}
    assert node.model == "org/m@main"
    assert Edge(source="chunk.clips", target="to_text.audio", kind="map") in graph.edges
    assert graph.outputs == {"transcript": "to_text.note", "clean": "denoise_then_asr.transcript"}
    assert read_graph(graph.model_dump_json()) == graph


@pytest.mark.logic
def test_pipeline_is_composable_node() -> None:
    """A `Pipeline` satisfies `Composable` and, added, is an inline pipeline node with its ports typed."""
    inner = _to_text()
    assert isinstance(inner, Composable)
    spec = inner.spec
    assert (spec.name, dict(spec.inputs), dict(spec.outputs)) == (
        "denoise_then_asr",
        {"audio": "Audio"},
        {"transcript": "Annotation"},
    )
    assert spec.version == graph_digest(inner.graph()) and not inner.params and not inner.backend_params
    assert inner.model is None
    outer = _pipeline("outer")
    ref = outer.add(inner, audio=outer.input("audio", "Audio"))
    node = outer.graph().nodes[0]
    assert isinstance(node, PipelineNode) and node.graph == inner.graph()
    assert ref.out.transcript.type == "Annotation"


@pytest.mark.logic
def test_from_graph_round_trips() -> None:
    """`from_graph` rebuilds a pipeline whose graph is the same document, with the same digest."""
    p = _pipeline("conversation")
    chunk = p.add(FakeTask("speech.chunk"), audio=p.input("audio", "Audio"))
    asr = p.add(FakeTask("speech.to_text"), audio=p.map(chunk.out.clips))
    p.output(transcript=asr.out.note)
    graph = p.graph()
    again = Pipeline.from_graph("conversation", graph, registry=REGISTRY)
    assert again.graph() == graph and graph_digest(again.graph()) == graph_digest(graph)
    outer = _pipeline("outer")
    outer.add(_to_text(), audio=outer.input("audio", "Audio"))
    rebuilt = Pipeline.from_graph("outer", outer.graph(), registry=REGISTRY)
    assert rebuilt.graph() == outer.graph()


@pytest.mark.logic
def test_list_into_item_port_without_map_is_type_error() -> None:
    """A `list[Audio]` wired into an `Audio` port without `map` is refused when the graph is built."""
    p = _pipeline()
    chunk = p.add(FakeTask("speech.chunk"), audio=p.input("audio", "Audio"))
    p.add(FakeTask("speech.to_text"), audio=chunk.out.clips)
    with pytest.raises(PipelineError) as error:
        p.graph()
    assert [i.code for i in error.value.issues] == ["unmapped_list"]
    assert p.graph(validate=False).nodes


@pytest.mark.logic
def test_unknown_port_suggests() -> None:
    """An output port the node lacks raises where it is named, with the closest declared names."""
    p = _pipeline()
    seg = p.add(FakeTask("speech.diarize"), audio=p.input("audio", "Audio"))
    with pytest.raises(UnknownPort, match="segmnts") as error:
        seg.out.segmnts  # noqa: B018
    assert error.value.suggestions == ("segments",)
    assert isinstance(error.value, AttributeError)


@pytest.mark.logic
def test_add_names_wrong_inputs_with_suggestions() -> None:
    """An input the node does not declare is refused with the closest declared name; a missing one is named."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    with pytest.raises(PipelineError, match="adio") as error:
        p.add(FakeTask("speech.diarize"), adio=audio)
    assert error.value.suggestions == ("audio",)
    with pytest.raises(PipelineError, match=r"no value for \['audio'\]"):
        p.add(FakeTask("speech.diarize"))


@pytest.mark.logic
def test_listing_shows_each_level_without_running() -> None:
    """`listing` is the tree of every level, nested pipelines, route cases and loop bodies included."""
    gate = _pipeline("with_speech")
    gate.output(ok=gate.add(FakeTask("speech.has_speech"), audio=gate.input("audio", "Audio")).out.ok)
    p = _pipeline("conversation")
    audio = p.input("audio", "Audio")
    ok = p.add(gate, audio=audio)
    route = p.route(ok.out.ok, _to_text(), audio=audio)
    p.output(transcript=route.out.transcript)
    assert p.listing() == "\n".join(
        [
            "pipeline conversation",
            "  input audio: Audio",
            "  node with_speech: pipeline",
            "    audio <- input.audio",
            "    pipeline",
            "      input audio: Audio",
            "      node has_speech: speech.has_speech v1",
            "        audio <- input.audio",
            "      output ok <- has_speech.ok",
            "  node route: route",
            "    audio <- input.audio",
            "    case then when with_speech.ok",
            "      input audio: Audio",
            "      node to_text: speech.to_text v1",
            "        audio <- input.audio",
            "      output transcript <- to_text.note",
            "  output transcript <- route.transcript",
        ]
    )


@pytest.mark.logic
def test_route_is_two_case_form_of_cases() -> None:
    """`route(when, then, otherwise)` builds the graph `cases(("then", when, then), otherwise=...)` builds."""

    def build(two_case: bool) -> Graph:
        p = _pipeline()
        audio = p.input("audio", "Audio")
        ok = p.add(FakeTask("speech.has_speech"), audio=audio)
        if two_case:
            ref = p.route(ok.out.ok, _to_text(), otherwise=_to_text(), audio=audio)
        else:
            ref = p.cases(("then", ok.out.ok, _to_text()), otherwise=_to_text(), audio=audio)
        p.output(transcript=ref.out.transcript)
        return p.graph()

    assert build(True) == build(False)
    route = build(True).nodes[1]
    assert isinstance(route, RouteNode) and [c.id for c in route.cases] == ["then"] and route.otherwise is not None


@pytest.mark.logic
def test_cases_take_an_id_per_case() -> None:
    """Each case carries its id into the route; `otherwise` and a repeated id are refused."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    ok = p.add(FakeTask("speech.has_speech"), audio=audio)
    ref = p.cases(("speech", ok.out.ok, _to_text()), ("fallback", ok.out.ok, _to_text()), audio=audio)
    route = p.graph().nodes[1]
    assert isinstance(route, RouteNode) and [c.id for c in route.cases] == ["speech", "fallback"]
    assert ref.id == "route"
    note = p.add(FakeTask("speech.to_text"), audio=audio).out.note
    with pytest.raises(PipelineError, match="not bool"):
        p.cases(("x", note, _to_text()), audio=audio)
    for first, second in (("otherwise", "x"), ("x", "x")):
        with pytest.raises(PipelineError):
            p.cases((first, ok.out.ok, _to_text()), (second, ok.out.ok, _to_text()), audio=audio, id=f"r_{first}")


@pytest.mark.logic
def test_list_of_ports_builds_collect_edges() -> None:
    """A list of ports into a `list[T]` port builds `collect` edges in list order."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    first = p.add(FakeTask("speech.embed"), audio=audio, id="first")
    second = p.add(FakeTask("speech.embed"), audio=audio, id="second")
    pool = p.add(FakeTask("speech.pool"), embeddings=[second.out.embedding, first.out.embedding])
    p.output(embedding=pool.out.embedding)
    graph = p.graph()
    assert collected(graph, "pool.embeddings") == ("second.embedding", "first.embedding")
    with pytest.raises(PipelineError, match="empty"):
        p.add(FakeTask("speech.pool"), embeddings=[], id="empty")
    with pytest.raises(PipelineError, match="collect"):
        p.add(FakeTask("speech.pool"), embeddings=[p.map(first.out.embedding)], id="mapped")  # type: ignore[list-item]


@pytest.mark.logic
def test_nested_graph_rules_are_reported_when_the_node_is_added() -> None:
    """A graph valid at the root is refused as a node when its output runs per element or it groups with `over`."""
    mapped = _pipeline("mapped")
    chunk = mapped.add(FakeTask("speech.chunk"), audio=mapped.input("audio", "Audio"))
    text = mapped.add(FakeTask("speech.to_text"), audio=mapped.map(chunk.out.clips))
    mapped.output(note=text.out.note)
    assert mapped.graph().outputs
    outer = _pipeline("outer")
    with pytest.raises(PipelineError) as error:
        outer.add(mapped, audio=outer.input("audio", "Audio"))
    assert [i.code for i in error.value.issues] == ["split_nested_output"]
    assert error.value.issues[0].node == "mapped/to_text"

    grouped = _pipeline("grouped")
    text = grouped.add(FakeTask("speech.to_text"), audio=grouped.input("audio", "Audio"), over="s")
    grouped.output(note=text.out.note)
    with pytest.raises(PipelineError, match="only the root graph groups"):
        outer.add(grouped, audio=outer.input("audio2", "Audio"))
    assert not outer.graph(validate=False).nodes


@pytest.mark.logic
def test_loop_always_carries_explicitly() -> None:
    """A loop's carry is required and names at least one pair; its outputs include the loop's own."""
    body = _pipeline("body")
    refined = body.add(
        FakeTask("speech.refine"), embedding=body.input("embedding", "Embedding"), audio=body.input("audio", "Audio")
    )
    done = body.add(FakeTask("speech.converged"), embedding=refined.out.embedding)
    body.output(embedding=refined.out.embedding, done=done.out.done)
    p = _pipeline()
    audio = p.input("audio", "Audio")
    start = p.add(FakeTask("speech.embed"), audio=audio)
    with pytest.raises(TypeError):
        p.loop(body, until="done", embedding=start.out.embedding, audio=audio)  # type: ignore[call-arg]
    with pytest.raises(PipelineError, match="carry"):
        p.loop(body, until="done", carry={}, embedding=start.out.embedding, audio=audio)
    ref = p.loop(
        body, until="done", carry={"embedding": "embedding"}, max_rounds=3, embedding=start.out.embedding, audio=audio
    )
    p.output(embedding=ref.out.embedding, rounds=ref.out.rounds)
    node = p.graph().nodes[1]
    assert isinstance(node, LoopNode) and dict(node.carry) == {"embedding": "embedding"} and node.max_rounds == 3
    assert ref.out.converged.type == "bool"


@pytest.mark.logic
def test_foreign_port_and_repeated_names_are_refused() -> None:
    """A port of another pipeline, a repeated input and a bad pipeline name or port type raise `PipelineError`."""
    other, p = _pipeline("other"), _pipeline()
    foreign = other.input("audio", "Audio")
    with pytest.raises(PipelineError, match="another pipeline"):
        p.add(FakeTask("speech.diarize"), audio=foreign)
    audio = p.input("audio", "Audio")
    with pytest.raises(PipelineError, match="expected a port"):
        p.output(x=p.map(audio))  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="already"):
        p.input("audio", "Audio")
    with pytest.raises(PipelineError):
        Pipeline("not a name", registry=REGISTRY)
    with pytest.raises(PipelineError, match="type"):
        p.input("x", "not a type")


@pytest.mark.logic
def test_default_ids_are_distinct() -> None:
    """The default id is the task's last name segment, made distinct by a numeric suffix."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    ids = [p.add(FakeTask("speech.diarize"), audio=audio).id for _ in range(3)]
    assert ids == ["diarize", "diarize_2", "diarize_3"]
