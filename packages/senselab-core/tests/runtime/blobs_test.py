"""Output files a worker wrote are kept in the store under their content, and the output video is stamped over them."""

import os
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import blobs, video_io
from senselab_core.testing.synth_video import synth_video
from senselab_worker.faults import ContentFault
from senselab_worker.files import OUTPUT_DIR_KEY, video_wire

pytestmark = pytest.mark.logic


def _written(incoming: Path, name: str, body: bytes, anchor: dict[str, Any]) -> dict[str, Any]:
    path = incoming / name
    path.write_bytes(body)
    return video_wire(path, anchor)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A store root."""
    root = tmp_path / "store"
    root.mkdir()
    return root


@pytest.fixture
def anchor(tmp_path: Path) -> dict[str, Any]:
    """The anchor of an input video."""
    anchor: dict[str, Any] = wire_form(synth_video(tmp_path / "in.avi", frames=3))["anchor"]
    return anchor


def test_a_worker_file_is_kept_in_the_store_under_its_content_and_stamped_there(
    store: Path, anchor: dict[str, Any]
) -> None:
    """The kept form names a file under the store's blobs, whose stamp is the file's, on the worker's clock."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "a.mp4", b"encoded bytes", anchor)
    [kept] = blobs.keep(store, incoming, [form])
    video = from_wire_form(kept)
    assert isinstance(video, Video) and video.anchor.model_dump() == anchor
    assert Path(video.source).parent.parent == store / blobs.BLOBS
    assert Path(video.source).read_bytes() == b"encoded bytes"
    assert video.identity == Video.identity_of(video_io.stamp(video.source).content)
    video_io.check(video.stamp, video.source)
    assert not (incoming / "a.mp4").exists()


def test_the_same_content_is_kept_once(store: Path, anchor: dict[str, Any]) -> None:
    """Two outputs of one content are one file."""
    incoming = blobs.incoming_dir(store)
    first = _written(incoming, "a.mp4", b"same", anchor)
    second = _written(incoming, "b.mp4", b"same", anchor)
    [one, two] = blobs.keep(store, incoming, [first, second])
    assert one["source"] == two["source"]
    assert [p for p in (store / blobs.BLOBS).rglob("*") if p.is_file()] == [Path(one["source"])]


def test_a_file_outside_the_incoming_directory_is_refused(store: Path, tmp_path: Path, anchor: dict[str, Any]) -> None:
    """A worker that names an input file is not obeyed: the store never moves a file it was not given."""
    incoming = blobs.incoming_dir(store)
    other = tmp_path / "elsewhere"
    other.mkdir()
    form = _written(other, "x.mp4", b"not yours", anchor)
    with pytest.raises(ContentFault, match="outside"):
        blobs.keep(store, incoming, [form])
    assert (other / "x.mp4").exists()


def test_a_stamp_that_does_not_describe_the_file_is_refused(store: Path, anchor: dict[str, Any]) -> None:
    """The host reads the bytes itself: a worker's claim of another content is a content fault."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "a.mp4", b"real bytes", anchor)
    (incoming / "a.mp4").write_bytes(b"other bytes")
    with pytest.raises(ContentFault, match="stamp"):
        blobs.keep(store, incoming, [form])


def test_an_existing_blob_of_other_bytes_is_replaced(store: Path, anchor: dict[str, Any]) -> None:
    """A blob whose bytes are not its name's is not served: the kept file has the bytes the worker wrote."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "a.mp4", b"good", anchor)
    [kept] = blobs.keep(store, incoming, [form])
    Path(kept["source"]).write_bytes(b"rot!")
    again = _written(incoming, "b.mp4", b"good", anchor)
    [second] = blobs.keep(store, incoming, [again])
    assert Path(second["source"]).read_bytes() == b"good"


def test_an_entry_holds_a_video_without_a_path_or_stat_fields_and_resolves_it_over_the_blob(
    store: Path, tmp_path: Path, anchor: dict[str, Any]
) -> None:
    """The stored form is canonical JSON and the same in any store; resolved, it is a video over the store's blob."""
    from senselab_worker.canonical import jcs_dumps  # noqa: PLC0415 - the canonical form an entry is written in

    incoming = blobs.incoming_dir(store)
    [full] = blobs.keep(store, incoming, [_written(incoming, "a.mp4", b"bytes", anchor)])
    held = blobs.as_entry({"video": full, "list": [full]})
    text = jcs_dumps(held).decode()
    assert not [name for name in ("source", "mtime_ns", "inode", "device") if f'"{name}"' in text]
    copy = tmp_path / "moved"
    store.rename(copy)
    [back] = [from_wire_form(blobs.resolved(copy, held)["video"])]
    assert isinstance(back, Video) and Path(back.source) == copy / blobs.BLOBS / held["video"]["blob"]
    video_io.check(back.stamp, back.source)
    listed = [from_wire_form(f) for f in blobs.resolved(copy, held)["list"]]
    assert [v.identity for v in listed if isinstance(v, Video)] == [back.identity]


def test_a_blob_missing_from_the_store_is_not_resolved(store: Path, anchor: dict[str, Any]) -> None:
    """An entry whose file is gone does not read as a video."""
    incoming = blobs.incoming_dir(store)
    [full] = blobs.keep(store, incoming, [_written(incoming, "a.mp4", b"bytes", anchor)])
    held = blobs.as_entry({"video": full})
    Path(full["source"]).unlink()
    with pytest.raises(OSError, match="No such file"):
        blobs.resolved(store, held)


def test_ports_that_are_not_a_video_pass_through(store: Path) -> None:
    """An absent form is returned as it is, with no file to keep."""
    absent = {"format": "absent@1.0", "cause_class": "content", "cause": "no-video", "source": None}
    assert blobs.keep(store, blobs.incoming_dir(store), [absent]) == [absent]


def test_video_ports_are_the_outputs_declared_as_a_video_or_a_list_of_them() -> None:
    """A task's video ports are found from its declaration."""

    class Spec:
        outputs = {"a": "Video", "b": "list[Video]", "c": "Audio", "d": "list[Audio]"}

    assert blobs.video_ports(Spec()) == ("a", "b")  # type: ignore[arg-type]


def test_a_task_with_a_video_port_is_sent_its_output_directory_and_no_other_task_is(store: Path) -> None:
    """Only a request of a task with a video output carries the directory; the params are otherwise as given."""

    class Videos:
        outputs = {"video": "Video"}

    class Audios:
        outputs = {"audio": "Audio"}

    params, incoming = blobs.request_params(Videos(), {"profile": "archival"}, store)  # type: ignore[arg-type]
    assert incoming is not None and params == {"profile": "archival", OUTPUT_DIR_KEY: str(incoming)}
    assert blobs.request_params(Audios(), {"x": 1}, store) == ({"x": 1}, None)  # type: ignore[arg-type]


def test_the_video_ports_of_a_result_are_kept_and_the_other_ports_are_not_touched(
    store: Path, anchor: dict[str, Any]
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
    assert {p.parent.parent for p in sources} == {store / blobs.BLOBS}


def test_incoming_directories_are_private_to_the_request(store: Path) -> None:
    """Each request gets a directory of its own under the store, readable by its owner only."""
    one, two = blobs.incoming_dir(store), blobs.incoming_dir(store)
    assert one != two and one.parent == two.parent and one.is_relative_to(store)
    assert os.stat(one).st_mode & 0o077 == 0


def test_the_output_identity_of_a_video_is_its_content_and_clock_not_its_path(
    store: Path, tmp_path: Path, anchor: dict[str, Any]
) -> None:
    """The same bytes kept under two stores are one output identity; other bytes, or another clock, are another."""
    from senselab_core.runtime.store import output_identity  # noqa: PLC0415 - the unit under test beside `keep`

    def kept(root: Path, body: bytes, on: dict[str, Any]) -> dict[str, Any]:
        root.mkdir(exist_ok=True)
        incoming = blobs.incoming_dir(root)
        return blobs.as_entry({"video": blobs.keep(root, incoming, [_written(incoming, "a.mp4", body, on)])[0]})

    one = kept(store, b"bytes", anchor)
    two = kept(tmp_path / "other", b"bytes", anchor)
    assert output_identity(one) == output_identity(two)
    assert output_identity(one) != output_identity(kept(tmp_path / "third", b"BYTES", anchor))
    assert output_identity(one) != output_identity(kept(tmp_path / "fourth", b"bytes", {**anchor, "clock_id": "c"}))


def test_stored_and_resolved_videos_compare_by_content(store: Path, tmp_path: Path, anchor: dict[str, Any]) -> None:
    """Verify sampling compares two runs' videos by content, whatever the path or stat fields; empty ones hold none."""
    from senselab_core.runtime.compare import RunConfigFile, compare, holds_content  # noqa: PLC0415 - one use

    bounds = RunConfigFile.load().thresholds

    def held(root: Path, body: bytes) -> dict[str, Any]:
        root.mkdir(exist_ok=True)
        incoming = blobs.incoming_dir(root)
        return blobs.as_entry({"video": blobs.keep(root, incoming, [_written(incoming, "a.mp4", body, anchor)])[0]})

    one, same, other = held(store, b"bytes"), held(tmp_path / "other", b"bytes"), held(tmp_path / "third", b"BYTES")
    assert compare(one, same, bounds).agree and not compare(one, other, bounds).agree
    full = blobs.resolved(store, one)
    again = blobs.resolved(tmp_path / "other", same)
    assert full["video"]["source"] != again["video"]["source"]
    assert compare(full, again, bounds).agree and holds_content(full) and holds_content(one)
    assert not holds_content({"video": {**full["video"], "stamp": {**full["video"]["stamp"], "content": ""}}})
