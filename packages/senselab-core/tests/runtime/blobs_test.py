"""Output files a worker wrote are kept in the store under their content, and the output video is stamped over them."""

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import blobs, video_io
from senselab_core.runtime.compare import RunConfigFile, compare, holds_content
from senselab_core.runtime.execution.portable import SenselabReuse, collect_store, open_store, recorded_blobs
from senselab_core.runtime.store import output_identity
from senselab_core.testing.synth_video import synth_video
from senselab_worker.faults import ContentFault
from senselab_worker.files import OUTPUT_DIR_KEY, video_wire

pytestmark = pytest.mark.logic

Store = Any
"""A `PortableStore`."""


def _open(root: Path) -> Store:
    root.mkdir(exist_ok=True)
    return open_store(root, root.parent / f"{root.name}-work")


def _blobs(store: Store) -> Path:
    return Path(store.path) / "sidecars" / "blobs@1"


def _written(incoming: Path, name: str, body: bytes, anchor: dict[str, Any]) -> dict[str, Any]:
    path = incoming / name
    path.write_bytes(body)
    return video_wire(path, anchor)


def _kept(store: Store, body: bytes, anchor: dict[str, Any], name: str = "a.mp4") -> dict[str, Any]:
    incoming = blobs.incoming_dir(store)
    kept: dict[str, Any] = blobs.keep(store, incoming, [_written(incoming, name, body, anchor)])[0]
    return kept


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """A store."""
    return _open(tmp_path / "store")


@pytest.fixture
def anchor(tmp_path: Path) -> dict[str, Any]:
    """The anchor of an input video."""
    anchor: dict[str, Any] = wire_form(synth_video(tmp_path / "in.avi", frames=3))["anchor"]
    return anchor


def test_a_worker_file_is_kept_in_the_stores_sidecar_under_its_content_and_stamped_there(
    store: Store, anchor: dict[str, Any]
) -> None:
    """The kept form names a file under the sidecar, whose stamp is the file's, on the worker's clock."""
    video = from_wire_form(_kept(store, b"encoded bytes", anchor))
    assert isinstance(video, Video) and video.anchor.model_dump() == anchor
    assert Path(video.source).parent.parent == _blobs(store)
    assert Path(video.source).read_bytes() == b"encoded bytes"
    assert video.identity == Video.identity_of(video_io.stamp(video.source).content)
    video_io.check(video.stamp, video.source)


def test_the_kept_file_and_its_directory_have_the_stores_policy_modes(store: Store, anchor: dict[str, Any]) -> None:
    """A shared store is read by its group: the modes are the policy's, not the process's umask."""
    video = from_wire_form(_kept(store, b"mode", anchor))
    assert isinstance(video, Video)
    path = Path(video.source)
    assert stat.S_IMODE(path.stat().st_mode) == store.policy.file_mode & 0o777
    assert stat.S_IMODE(path.parent.stat().st_mode) & 0o050 == store.policy.side_mode & 0o050 != 0


def test_a_second_writer_of_one_content_keeps_the_existing_file(store: Store, anchor: dict[str, Any]) -> None:
    """The inode under the name is the first writer's; the second's file is dropped."""
    first = Path(_kept(store, b"same", anchor, "a.mp4")["source"])
    inode = first.stat().st_ino
    second = Path(_kept(store, b"same", anchor, "b.mp4")["source"])
    assert second == first and second.stat().st_ino == inode
    assert [p for p in _blobs(store).rglob("*.mp4") if "incoming" not in p.parts] == [first]


def test_concurrent_writers_of_one_content_agree_on_one_file(store: Store, anchor: dict[str, Any]) -> None:
    """Many writers of one content install it without error and every form names the same file."""
    found: list[str] = []
    errors: list[BaseException] = []

    def write(n: int) -> None:
        try:
            found.append(_kept(store, b"racing bytes", anchor, f"{n}.mp4")["source"])
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors and len(found) == 8 and len(set(found)) == 1


def test_a_file_outside_the_incoming_directory_is_refused(store: Store, tmp_path: Path, anchor: dict[str, Any]) -> None:
    """A worker that names an input file is not obeyed: the store never moves a file it was not given."""
    incoming = blobs.incoming_dir(store)
    other = tmp_path / "elsewhere"
    other.mkdir()
    form = _written(other, "x.mp4", b"not yours", anchor)
    with pytest.raises(ContentFault, match="outside"):
        blobs.keep(store, incoming, [form])
    assert (other / "x.mp4").exists()


def test_a_stamp_that_does_not_describe_the_file_is_refused(store: Store, anchor: dict[str, Any]) -> None:
    """The host reads the bytes itself: a worker's claim of another content is a content fault."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "a.mp4", b"real bytes", anchor)
    (incoming / "a.mp4").write_bytes(b"other bytes")
    with pytest.raises(ContentFault, match="stamp"):
        blobs.keep(store, incoming, [form])


def test_an_existing_blob_of_other_bytes_is_replaced(store: Store, anchor: dict[str, Any]) -> None:
    """A blob whose bytes are not its name's is not served: the kept file has the bytes the worker wrote."""
    first = Path(_kept(store, b"good", anchor)["source"])
    first.chmod(0o644)
    first.write_bytes(b"rot!")
    second = _kept(store, b"good", anchor, "b.mp4")
    assert Path(second["source"]).read_bytes() == b"good"


def test_an_entry_holds_a_video_without_a_path_or_stat_fields_and_resolves_it_over_the_blob(
    store: Store, tmp_path: Path, anchor: dict[str, Any]
) -> None:
    """The stored form is canonical JSON; resolved against the moved store, it is a video over that store's blob."""
    from senselab_worker.canonical import jcs_dumps  # noqa: PLC0415 - the canonical form an entry is written in

    full = _kept(store, b"bytes", anchor)
    held = blobs.as_entry({"video": full, "list": [full]})
    text = jcs_dumps(held).decode()
    assert not [name for name in ("source", "mtime_ns", "inode", "device") if f'"{name}"' in text]
    Path(store.path).rename(tmp_path / "moved")
    moved = _open(tmp_path / "moved")
    back = from_wire_form(blobs.resolved(moved, held)["video"])
    assert isinstance(back, Video) and Path(back.source) == _blobs(moved) / held["video"]["blob"]
    video_io.check(back.stamp, back.source)
    listed = [from_wire_form(f) for f in blobs.resolved(moved, held)["list"]]
    assert [v.identity for v in listed if isinstance(v, Video)] == [back.identity]


def test_a_missing_or_truncated_blob_is_not_resolved_and_is_reported_missing(
    store: Store, anchor: dict[str, Any]
) -> None:
    """An entry whose file is gone, or is another size than its stamp's, does not read as a video."""
    full = _kept(store, b"twelve bytes", anchor)
    held = blobs.as_entry({"video": full})
    listed = blobs.listed(held)
    path = Path(full["source"])
    assert listed == [{"blob": held["video"]["blob"], "size": 12}] and not blobs.missing(store, listed)
    path.chmod(0o644)
    path.write_bytes(b"ten bytes!!")
    assert blobs.missing(store, listed)
    with pytest.raises(OSError, match="holds"):
        blobs.resolved(store, held)
    path.unlink()
    assert blobs.missing(store, listed)
    with pytest.raises(OSError, match="No such file"):
        blobs.resolved(store, held)


class _Candidate:
    def __init__(self, root: str, context: dict[str, Any]) -> None:
        self.entry = type("Entry", (), {"root": root})()
        self.rank, self.context = 0, context


def test_reuse_runs_the_job_again_when_a_blob_of_its_entry_is_lost(store: Store, anchor: dict[str, Any]) -> None:
    """The reuse rule treats an entry whose blob is gone as a miss, and one of another store's as one too."""
    held = blobs.as_entry({"video": _kept(store, b"reused", anchor)})
    context = {"senselab": {"blobs": blobs.listed(held)}}
    reuse = SenselabReuse()
    reuse.bind(store)
    here = _Candidate(str(store.path), context)
    assert recorded_blobs(context) == blobs.listed(held) and not reuse._lost_blobs(here)  # noqa: SLF001
    (_blobs(store) / held["video"]["blob"]).unlink()
    assert reuse._lost_blobs(here)  # noqa: SLF001
    assert reuse._lost_blobs(_Candidate("/elsewhere", context))  # noqa: SLF001
    assert not reuse._lost_blobs(_Candidate(str(store.path), {}))  # noqa: SLF001


def test_collect_removes_the_blobs_no_entry_names_and_stale_request_directories(
    store: Store, anchor: dict[str, Any]
) -> None:
    """An unnamed old blob and an old request directory go; a named, a young or a fresh one stays."""
    kept = _kept(store, b"kept", anchor)
    dropped = _kept(store, b"dropped", anchor, "b.mp4")
    stale, fresh = blobs.incoming_dir(store), blobs.incoming_dir(store)
    os.utime(stale, (0.0, 0.0))
    young = _kept(store, b"young", anchor, "c.mp4")
    assert blobs.collect(store, {kept["stamp"]["content"]}) == [f"incoming/{stale.name}"]
    for form in (kept, dropped):
        os.utime(Path(form["source"]).parent, (0.0, 0.0))
    removed = blobs.collect(store, {kept["stamp"]["content"]})
    assert removed == [dropped["stamp"]["content"]]
    assert Path(kept["source"]).exists() and Path(young["source"]).exists() and not Path(dropped["source"]).exists()
    assert fresh.exists() and not stale.exists()


def test_ports_that_are_not_a_video_pass_through(store: Store) -> None:
    """An absent form is returned as it is, with no file to keep."""
    absent = {"format": "absent@1.0", "cause_class": "content", "cause": "no-video", "source": None}
    assert blobs.keep(store, blobs.incoming_dir(store), [absent]) == [absent]


def test_video_ports_are_the_outputs_declared_as_a_video_or_a_list_of_them() -> None:
    """A task's video ports are found from its declaration."""

    class Spec:
        outputs = {"a": "Video", "b": "list[Video]", "c": "Audio", "d": "list[Audio]"}

    assert blobs.video_ports(Spec()) == ("a", "b")  # type: ignore[arg-type]


def test_a_task_with_a_video_port_is_sent_its_output_directory_and_no_other_task_is(store: Store) -> None:
    """Only a request of a task with a video output carries the directory; the params are otherwise as given."""

    class Videos:
        outputs = {"video": "Video"}

    class Audios:
        outputs = {"audio": "Audio"}

    params, incoming = blobs.request_params(Videos(), {"profile": "archival"}, store)  # type: ignore[arg-type]
    assert incoming is not None and params == {"profile": "archival", OUTPUT_DIR_KEY: str(incoming)}
    assert blobs.request_params(Audios(), {"x": 1}, store) == ({"x": 1}, None)  # type: ignore[arg-type]
    blobs.discard(store, incoming)
    assert not incoming.exists()


def test_the_video_ports_of_a_result_are_kept_and_the_other_ports_are_not_touched(
    store: Store, anchor: dict[str, Any]
) -> None:
    """A single port and a list port are kept item by item; an audio port is returned as it is."""

    class Spec:
        outputs = {"one": "Video", "many": "list[Video]", "other": "Audio"}

    incoming = blobs.incoming_dir(store)
    one = _written(incoming, "a.mp4", b"a", anchor)
    many = [_written(incoming, "b.mp4", b"b", anchor), _written(incoming, "c.mp4", b"c", anchor)]
    kept = blobs.keep_ports(Spec(), store, incoming, {"one": one, "many": many, "other": "x"})  # type: ignore[arg-type]
    assert kept["other"] == "x"
    sources = [Path(kept["one"]["source"]), *(Path(f["source"]) for f in kept["many"])]
    assert [p.read_bytes() for p in sources] == [b"a", b"b", b"c"]
    assert {p.parent.parent for p in sources} == {_blobs(store)}


def test_the_output_identity_of_a_video_is_its_content_and_clock_not_its_path(
    tmp_path: Path, anchor: dict[str, Any]
) -> None:
    """The same bytes kept under two stores are one output identity; other bytes, or another clock, are another."""

    def held(name: str, body: bytes, on: dict[str, Any]) -> dict[str, Any]:
        return blobs.as_entry({"video": _kept(_open(tmp_path / name), body, on)})

    one = held("one", b"bytes", anchor)
    assert output_identity(one) == output_identity(held("two", b"bytes", anchor))
    assert output_identity(one) != output_identity(held("three", b"BYTES", anchor))
    assert output_identity(one) != output_identity(held("four", b"bytes", {**anchor, "clock_id": "c"}))


def test_stored_and_resolved_videos_compare_by_content(store: Store, tmp_path: Path, anchor: dict[str, Any]) -> None:
    """Verify sampling compares two runs' videos by content, whatever the path or stat fields; empty ones hold none."""
    bounds = RunConfigFile.load().thresholds
    other_store = _open(tmp_path / "other")
    one = blobs.as_entry({"video": _kept(store, b"bytes", anchor)})
    same = blobs.as_entry({"video": _kept(other_store, b"bytes", anchor)})
    other = blobs.as_entry({"video": _kept(_open(tmp_path / "third"), b"BYTES", anchor)})
    assert compare(one, same, bounds).agree and not compare(one, other, bounds).agree
    full, again = blobs.resolved(store, one), blobs.resolved(other_store, same)
    assert full["video"]["source"] != again["video"]["source"]
    assert compare(full, again, bounds).agree and holds_content(full) and holds_content(one)
    assert not holds_content({"video": {**full["video"], "stamp": {**full["video"]["stamp"], "content": ""}}})


def test_collecting_a_store_keeps_the_blobs_the_contexts_of_its_entries_name(
    store: Store, anchor: dict[str, Any]
) -> None:
    """The referenced set is read from the entries' recorded contexts: a named blob stays, an unnamed old one goes."""
    named = _kept(store, b"named", anchor)
    stray = _kept(store, b"stray", anchor, "b.mp4")
    for form in (named, stray):
        os.utime(Path(form["source"]).parent, (0.0, 0.0))
    entry = Path(store.path) / "entries" / "00" / "x"
    entry.mkdir(parents=True)
    listed = blobs.listed(blobs.as_entry({"video": named}))
    (entry / "context.json").write_text(json.dumps({"context": {"senselab": {"blobs": listed}}}))
    assert collect_store(store) == [stray["stamp"]["content"]]
    assert Path(named["source"]).exists()
