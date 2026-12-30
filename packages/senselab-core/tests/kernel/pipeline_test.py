"""The `Pipeline` builder: it builds a `graph@2.1` document, checks it at build time and lists it without running."""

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
    validate,
)
from senselab_core.kernel.graph_form import graph_digest, read_graph
from senselab_core.kernel.pipeline import Composable, Pipeline, PipelineError, Port, UnknownPort


def _registry() -> Registry:
    registry = Registry()
    for name, inputs, outputs in (
        ("audio.diarize", {"audio": "Audio"}, {"turns": "Intervals"}),
        ("speech.chunk", {"audio": "Audio"}, {"clips": "list[Audio]"}),
        ("speech.to_text", {"audio": "Audio"}, {"note": "Annotation"}),
        ("speech.has_speech", {"audio": "Audio"}, {"ok": "bool"}),
        ("speech.pool", {"embeddings": "list[Embedding]"}, {"embedding": "Embedding"}),
        ("speech.embed", {"audio": "Audio"}, {"embedding": "Embedding"}),
        ("speech.converged", {"embedding": "Embedding"}, {"done": "bool"}),
        ("speech.refine", {"embedding": "Embedding", "audio": "Audio"}, {"embedding": "Embedding"}),
        ("speech.merge", {"notes": "list[Annotation]"}, {"merged": "Annotation"}),
        ("speech.transcribe", {"audio": "Audio"}, {"transcript": "Transcript"}),
        ("speech.measure", {"audio": "Audio"}, {"metric": "Metric"}),
    ):
        registry.add_task(
            TaskSpec(name=name, version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams)
        )
    registry.add_task(
        TaskSpec(
            name="speech.floored",
            version="1",
            kind="transform",
            inputs={"audio": "Audio", "floor": "Audio"},
            optional=("floor",),
            outputs={"note": "Annotation"},
            params=TaskParams,
        )
    )
    for name, inputs, outputs, like in (
        ("text.normalize", {"text": "Text"}, {"text": "Text"}, {"text": "text"}),
        ("signal.crop", {"series": "Audio", "spans": "Intervals"}, {"clips": "list[Audio]"}, {"clips": "series"}),
        (
            "signal.place",
            {"elements": "list[Timed]", "spans": "Intervals"},
            {"placed": "Timed"},
            {"placed": "elements"},
        ),
    ):
        registry.add_task(
            TaskSpec(
                name=name, version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams, like=like
            )
        )
    registry.add_task(
        TaskSpec(
            name="speech.number",
            version="1",
            kind="transform",
            inputs={"notes": "list[Annotation]"},
            outputs={"note": "Annotation"},
            params=TaskParams,
            by_position=("notes",),
        )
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


def _pool() -> Pipeline:
    inner = _pipeline("pool")
    pooled = inner.add(FakeTask("speech.pool"), embeddings=inner.input("embeddings", "list[Embedding]"))
    inner.output(embedding=pooled.out.embedding)
    return inner


def _per_record(p: Pipeline) -> Port:
    """An embedding of each record of `p`, a node split over the records."""
    return p.add(FakeTask("speech.embed"), audio=p.map(p.input("audios", "list[Audio]")), id="per_record").out.embedding


def _to_text() -> Pipeline:
    inner = _pipeline("denoise_then_asr")
    text = inner.add(FakeTask("speech.to_text"), audio=inner.input("audio", "Audio"))
    inner.output(transcript=text.out.note)
    return inner


@pytest.mark.logic
def test_design_example_builds_and_validates() -> None:
    """Design §4.5's example: diarize, crop to a clip per segment, fan out per clip, gather, nest a pipeline."""
    p = _pipeline("conversation")
    audio = p.input("audio", "Audio")
    seg = p.add(FakeTask("audio.diarize"), audio=audio)
    clips = p.add(FakeTask("signal.crop"), series=audio, spans=seg.out.turns)
    asr = p.add(FakeTask("speech.to_text", {"x": 1}, model="org/m@main"), audio=p.map(clips.out.clips))
    merged = p.add(FakeTask("speech.merge"), notes=p.gather(asr.out.note))
    clean = p.add(_to_text(), audio=audio)
    p.output(transcript=merged.out.merged, clean=clean.out.transcript)
    graph = p.graph()
    assert graph.inputs == {"audio": "Audio"}
    assert [n.id for n in graph.nodes] == ["diarize", "crop", "to_text", "merge", "denoise_then_asr"]
    node = graph.nodes[2]
    assert isinstance(node, TaskNode) and node.task_version == "1" and node.params == {"x": 1}
    assert node.model == "org/m@main"
    assert Edge(source="crop.clips", target="to_text.audio", kind="map") in graph.edges
    assert Edge(source="to_text.note", target="merge.notes", kind="gather") in graph.edges
    assert graph.outputs == {"transcript": "merge.merged", "clean": "denoise_then_asr.transcript"}
    assert read_graph(graph.model_dump_json()) == graph


@pytest.mark.logic
def test_pipeline_is_composable_node() -> None:
    """A `Pipeline` has the `Composable` attributes and, added, is an inline pipeline node with its ports typed."""
    inner = _to_text()
    assert all(hasattr(inner, name) for name in ("spec", "params", "backend_params", "model"))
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
    """A `list[Audio]` wired into an `Audio` port without `map` is refused at `add`, leaving the pipeline as it was."""
    p = _pipeline()
    chunk = p.add(FakeTask("speech.chunk"), audio=p.input("audio", "Audio"))
    with pytest.raises(PipelineError) as error:
        p.add(FakeTask("speech.to_text"), audio=chunk.out.clips)
    assert [i.code for i in error.value.issues] == ["unmapped_list"]
    assert [n.id for n in p.graph().nodes] == ["chunk"]
    with pytest.raises(PipelineError) as mismatch:
        p.add(
            FakeTask("speech.to_text"), audio=p.add(FakeTask("speech.to_text"), audio=p.map(chunk.out.clips)).out.note
        )
    assert [i.code for i in mismatch.value.issues] == ["type_mismatch"]


@pytest.mark.logic
def test_gather_needs_a_mapped_node_and_builds_a_gather_edge() -> None:
    """`gather` of a mapped node's port builds a `gather` edge; of an unmapped one it is refused at `add`."""
    p = _pipeline()
    chunk = p.add(FakeTask("speech.chunk"), audio=p.input("audio", "Audio"))
    text = p.add(FakeTask("speech.to_text"), audio=p.map(chunk.out.clips))
    merged = p.add(FakeTask("speech.merge"), notes=p.gather(text.out.note))
    assert Edge(source="to_text.note", target="merge.notes", kind="gather") in p.graph().edges
    assert merged.out.merged.type == "Annotation"
    with pytest.raises(PipelineError) as error:
        p.add(FakeTask("speech.merge"), notes=p.gather(chunk.out.clips), id="again")
    assert [i.code for i in error.value.issues] == ["gather_without_map"]


@pytest.mark.logic
def test_gather_into_an_over_node_pools_each_groups_elements_and_refuses_records_at_add() -> None:
    """`gather` of a per-clip node into an `over` node is a `list[T]` per group; of a per-record node alone, refused."""
    p = _pipeline()
    clips = p.map(p.input("clips", "list[Audio]"))
    chunk = p.add(FakeTask("speech.chunk"), audio=clips)
    per_clip = p.add(FakeTask("speech.embed"), audio=p.map(chunk.out.clips))
    p.add(FakeTask("speech.pool"), over="session", embeddings=p.gather(per_clip.out.embedding))
    assert Edge(source="embed.embedding", target="pool.embeddings", kind="gather") in p.graph().edges
    per_record = p.add(FakeTask("speech.embed"), audio=clips, id="whole")
    with pytest.raises(PipelineError) as error:
        p.add(FakeTask("speech.pool"), over="session", embeddings=p.gather(per_record.out.embedding), id="again")
    assert [i.code for i in error.value.issues] == ["over_without_records"]


@pytest.mark.logic
def test_every_structural_rule_holds_at_add() -> None:
    """A reserved or repeated node id is refused at `add` as a `PipelineError`, and the pipeline stays usable."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    p.add(FakeTask("audio.diarize"), audio=audio)
    for taken in ("input", "diarize"):
        with pytest.raises(PipelineError):
            p.add(FakeTask("audio.diarize"), audio=audio, id=taken)
    assert [n.id for n in p.graph().nodes] == ["diarize"] and p.listing()
    outer = _pipeline("outer")
    with pytest.raises(PipelineError, match="input"):
        outer.add(_pipeline("input"), audio=outer.input("audio", "Audio"))


@pytest.mark.logic
def test_like_outputs_carry_the_wired_type() -> None:
    """A `like` output's port type is the type wired into its input, not the declared supertype."""
    p = _pipeline()
    normalised = p.add(FakeTask("text.normalize"), text=p.input("t", "PlainText"))
    assert normalised.out.text.type == "PlainText"
    assert p.add(FakeTask("text.normalize"), text=p.input("u", "Text")).out.text.type == "Text"


def _placed(result: str) -> Any:  # noqa: ANN401 - a pipeline's port reference
    p = _pipeline()
    audio = p.input("audio", "Audio")
    seg = p.add(FakeTask("audio.diarize"), audio=audio)
    clips = p.add(FakeTask("signal.crop"), series=audio, spans=seg.out.turns)
    task = "speech.transcribe" if result == "transcript" else "speech.measure"
    each = p.add(FakeTask(task), audio=p.map(clips.out.clips))
    return p.add(FakeTask("signal.place"), elements=p.gather(getattr(each.out, result)), spans=seg.out.turns)


@pytest.mark.logic
def test_a_placed_output_is_the_element_type_of_the_list_wired_in() -> None:
    """`signal.place` is `like` its `list[Timed]` input: wired a list of transcripts it gives a `Transcript`."""
    assert _placed("transcript").out.placed.type == "Transcript"


@pytest.mark.logic
def test_a_timed_port_refuses_a_result_with_no_times() -> None:
    """`Timed` is the results that carry `time_step_ns`; a list of metrics is refused at `add`."""
    with pytest.raises(PipelineError):
        _placed("metric")


@pytest.mark.logic
def test_an_existing_issue_does_not_block_an_unrelated_add() -> None:
    """Adding to a pipeline from a graph that already has an issue is refused only for the new node's own issues."""
    broken = Graph(nodes=(TaskNode(id="x", task="nope.nothing", task_version="1"),))
    p = Pipeline.from_graph("p", broken, registry=REGISTRY)
    p.add(FakeTask("audio.diarize"), audio=p.input("audio", "Audio"))
    assert [n.id for n in p.graph(validate=False).nodes] == ["x", "diarize"]


@pytest.mark.logic
def test_spec_never_raises_and_composable_is_a_static_protocol() -> None:
    """A pipeline's `spec` is a computation, not a check; `Composable` gives no interpreter-dependent `isinstance`."""
    with pytest.raises(TypeError):
        isinstance(_pipeline(), Composable)  # type: ignore[misc]
    half = _pipeline()
    half.input("audio", "Audio")
    assert (half.spec.name, dict(half.spec.inputs), dict(half.spec.outputs)) == ("p", {"audio": "Audio"}, {})
    broken = Pipeline.from_graph(
        "b", Graph(nodes=(TaskNode(id="x", task="nope.nothing", task_version="1"),)), registry=REGISTRY
    )
    assert dict(broken.spec.outputs) == {}


@pytest.mark.logic
def test_from_graph_refuses_a_later_minor() -> None:
    """A graph of a later minor has fields this reader may not hold, so it is not rebuilt."""
    with pytest.raises(PipelineError, match="later minor|graph@2"):
        Pipeline.from_graph("later", Graph(format="graph@2.9"), registry=REGISTRY)


@pytest.mark.logic
def test_input_absent_modes_are_set_on_input_and_kept() -> None:
    """`input(..., absent=)` sets a graph input's `accept` or `drop`; `propagate` and `fill` are refused."""
    p = _pipeline()
    p.input("note", "Annotation", absent="accept")
    p.input("notes", "list[Annotation]", absent="drop")
    assert dict(p.graph().input_absent) == {"note": "accept", "notes": "drop"}
    assert dict(Pipeline.from_graph("q", p.graph(), registry=REGISTRY).graph().input_absent) == dict(
        p.graph().input_absent
    )
    for mode in ("fill", "propagate"):
        with pytest.raises(PipelineError, match=mode):
            p.input("other", "Annotation", absent=mode)
    with pytest.raises(PipelineError, match="drop"):
        p.input("other", "Annotation", absent="drop")
    assert list(p.graph().inputs) == ["note", "notes"]


@pytest.mark.logic
def test_an_input_that_drops_is_not_wired_into_a_port_read_by_position() -> None:
    """The node is refused where it is added, also in a nested pipeline read from its graph; `accept` is not."""
    p = _pipeline("numbered")
    p.add(FakeTask("speech.number"), notes=p.input("accepted", "list[Annotation]", absent="accept"))
    dropped = p.input("dropped", "list[Annotation]", absent="drop")
    p.add(FakeTask("speech.merge"), notes=dropped)
    with pytest.raises(PipelineError, match="takes the absent value itself") as refused:
        p.add(FakeTask("speech.number"), notes=dropped)
    assert [i.code for i in refused.value.issues] == ["drop_moves_positions"]
    inner = p.graph().model_copy(update={"input_absent": {"accepted": "drop"}})
    outer = Graph(inputs=inner.inputs, nodes=(PipelineNode(id="n", kind="pipeline", graph=inner),))
    assert "drop_moves_positions" in {i.code for i in validate(outer, REGISTRY)}


@pytest.mark.logic
def test_node_options_reach_the_graph() -> None:
    """`over` on a pipeline node and `backend_params` of a task are carried into their nodes."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    p.add(_pool(), embeddings=_per_record(p), over="session")
    p.add(FakeTask("audio.diarize", backend_params={"fake": {"k": 1}}), audio=audio)
    _, grouped, diarize = p.graph().nodes
    assert isinstance(grouped, PipelineNode) and grouped.over == "session"
    assert isinstance(diarize, TaskNode) and dict(diarize.backend_params["fake"]) == {"k": 1}


@pytest.mark.logic
def test_output_is_atomic() -> None:
    """A repeated or foreign output name leaves the outputs as they were."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    p.output(a=audio)
    with pytest.raises(PipelineError, match="already"):
        p.output(b=audio, a=audio)
    with pytest.raises(PipelineError, match="another pipeline"):
        p.output(c=audio, d=_pipeline("other").input("x", "Audio"))
    with pytest.raises(PipelineError, match="outputs"):
        p.output(**{"not a name": audio})
    assert dict(p.graph().outputs) == {"a": "input.audio"}


@pytest.mark.logic
def test_unknown_port_suggests() -> None:
    """An output port the node lacks raises where it is named, with the closest declared names."""
    p = _pipeline()
    seg = p.add(FakeTask("audio.diarize"), audio=p.input("audio", "Audio"))
    with pytest.raises(UnknownPort, match="trns") as error:
        seg.out.trns  # noqa: B018
    assert error.value.suggestions == ("turns",)
    assert isinstance(error.value, AttributeError)
    assert dir(seg.out) == ["turns"]


@pytest.mark.logic
def test_add_names_wrong_inputs_with_suggestions() -> None:
    """An input the node does not declare is refused with the closest declared name; a missing one is named."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    with pytest.raises(PipelineError, match="adio") as error:
        p.add(FakeTask("audio.diarize"), adio=audio)
    assert error.value.suggestions == ("audio",)
    with pytest.raises(PipelineError, match=r"no value for \['audio'\]"):
        p.add(FakeTask("audio.diarize"))
    with pytest.raises(PipelineError, match=r"\['adio', 'mbedding'\]") as both:
        p.add(FakeTask("speech.refine"), adio=audio, mbedding=audio)
    assert both.value.suggestions == ("audio", "embedding")


@pytest.mark.logic
@pytest.mark.parametrize("given", [{}, {"floor": None}])
def test_a_step_may_leave_out_an_input_that_may_be(given: dict[str, None]) -> None:
    """An optional input that is not given, or given None, gets no edge; None for another input is refused."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    p.add(FakeTask("speech.floored"), id="f", audio=audio, **given)  # type: ignore[arg-type]
    assert [e.target for e in p.graph().edges] == ["f.audio"]
    with pytest.raises((PipelineError, TypeError)):
        p.add(FakeTask("speech.floored"), id="g", audio=None, floor=audio)  # type: ignore[arg-type]


@pytest.mark.logic
def test_the_builder_declares_an_optional_input_and_refuses_it_where_it_is_needed() -> None:
    """`optional=True` declares it; `add` refuses it at a port that needs it, naming the input, step and port."""
    p = _pipeline()
    audio, floor = p.input("audio", "Audio"), p.input("floor", "Audio", optional=True)
    with pytest.raises(PipelineError, match=r"input 'floor' may be left out.*step 'f'.*'audio'"):
        p.add(FakeTask("speech.floored"), id="f", audio=floor)
    p.add(FakeTask("speech.floored"), id="f", audio=audio, floor=floor)
    assert p.graph().optional == ("floor",)
    assert "  input floor: Audio (may be left out)" in p.listing().splitlines()
    assert Pipeline.from_graph("again", p.graph(), registry=p.registry).graph().optional == ("floor",)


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
def test_listing_shows_wiring_kinds_params_model_over_loops_and_otherwise() -> None:
    """The listing names map, gather and collect wiring, nested params, model, `over`, a loop and `otherwise`."""
    body = _pipeline("body")
    refined = body.add(
        FakeTask("speech.refine"), embedding=body.input("embedding", "Embedding"), audio=body.input("audio", "Audio")
    )
    done = body.add(FakeTask("speech.converged"), embedding=refined.out.embedding)
    body.output(embedding=refined.out.embedding, done=done.out.done)
    p = _pipeline("everything")
    audio = p.input("audio", "Audio")
    chunk = p.add(FakeTask("speech.chunk"), audio=audio)
    text = p.add(
        FakeTask("speech.to_text", {"a": {"b": 1}, "c": [1, 2]}, model="org/m@main"), audio=p.map(chunk.out.clips)
    )
    p.add(FakeTask("speech.merge"), notes=p.gather(text.out.note))
    first, second = (p.add(FakeTask("speech.embed"), audio=audio, id=i) for i in ("first", "second"))
    p.add(FakeTask("speech.pool"), embeddings=[second.out.embedding, first.out.embedding])
    p.add(_pool(), embeddings=_per_record(p), over="session", id="by_session")
    ok = p.add(FakeTask("speech.has_speech"), audio=audio)
    p.route(ok.out.ok, _to_text(), otherwise=_to_text(), audio=audio)
    p.loop(
        body,
        until="done",
        carry={"embedding": "embedding"},
        max_rounds=3,
        embedding=first.out.embedding,
        audio=audio,
    )
    lines = p.listing().splitlines()
    for expected in (
        '  node to_text: speech.to_text v1 model org/m@main params {"a": {"b": 1}, "c": [1, 2]}',
        "    audio <- map chunk.clips",
        "    notes <- gather to_text.note",
        "    embeddings <- [second.embedding, first.embedding]",
        "  node by_session: pipeline over session",
        "    case then when has_speech.ok",
        "    otherwise",
        "  node loop: loop until done carry embedding <- embedding max_rounds 3",
        "    body",
    ):
        assert expected in lines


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
    with pytest.raises(PipelineError, match="not gather"):
        p.add(FakeTask("speech.pool"), embeddings=[p.gather(first.out.embedding)], id="g")  # type: ignore[list-item]


@pytest.mark.logic
def test_a_mapped_port_is_a_member_of_a_list() -> None:
    """`[map(port), port]` builds a `map` edge and a `collect` edge, at their places in the list."""
    p = _pipeline()
    one = p.add(FakeTask("speech.embed"), audio=p.input("audio", "Audio"), id="one")
    many = p.input("many", "list[Embedding]")
    pool = p.add(FakeTask("speech.pool"), embeddings=[p.map(many), one.out.embedding], id="pool")
    p.output(embedding=pool.out.embedding)
    edges = [(e.source, e.kind, e.position) for e in p.graph().edges if e.target == "pool.embeddings"]
    assert sorted(edges) == [("input.many", "map", 0), ("one.embedding", "collect", 1)]
    assert "embeddings <- [map input.many, one.embedding]" in p.listing()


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
    pooled = grouped.add(FakeTask("speech.pool"), embeddings=_per_record(grouped), over="s")
    grouped.output(embedding=pooled.out.embedding)
    with pytest.raises(PipelineError, match="only the root graph groups"):
        outer.add(grouped, audios=outer.input("audio2", "list[Audio]"))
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
        p.add(FakeTask("audio.diarize"), audio=foreign)
    audio = p.input("audio", "Audio")
    with pytest.raises(PipelineError, match="expected a port"):
        p.output(x=p.map(audio))  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="already"):
        p.input("audio", "Audio")
    with pytest.raises(PipelineError):
        Pipeline("not a name", registry=REGISTRY)
    with pytest.raises(PipelineError, match=r"inputs\.x"):
        p.input("x", "not a type")
    with pytest.raises(PipelineError, match="Audoi"):
        p.input("y", "Audoi")
    assert list(p.graph().inputs) == ["audio"]


@pytest.mark.logic
def test_default_ids_are_distinct() -> None:
    """The default id is the task's last name segment, made distinct by a numeric suffix."""
    p = _pipeline()
    audio = p.input("audio", "Audio")
    ids = [p.add(FakeTask("audio.diarize"), audio=audio).id for _ in range(3)]
    assert ids == ["diarize", "diarize_2", "diarize_3"]


@pytest.mark.logic
def test_a_graph_carries_what_its_pipeline_was_built_with_outside_its_value() -> None:
    """The settings reach the graph at every depth; the digest, equality and the document are those without them."""
    found = []
    for settings in ({"gap_s": 1.0}, {"gap_s": 2.0}):
        inner = Pipeline("inner", registry=REGISTRY, settings=settings, defaults={"gap_s": 0.5})
        turns = inner.add(FakeTask("audio.diarize"), audio=inner.input("audio", "Audio"))
        inner.output(turns=turns.out.turns)
        outer = _pipeline("outer")
        outer.add(inner, id="n", audio=outer.input("audio", "Audio"))
        [node] = outer.graph().nodes
        assert isinstance(node, PipelineNode) and node.graph.built is not None
        assert node.graph.built.name == "inner" and node.graph.built.settings == settings
        assert node.graph.built.agrees(settings) and not node.graph.built.agrees({})
        found.append(outer.graph())
    first, second = found
    assert first == second and graph_digest(first) == graph_digest(second)
    assert first.model_dump_json() == second.model_dump_json() and "gap_s" not in first.model_dump_json()
    assert read_graph(first.model_dump_json()).built is None
