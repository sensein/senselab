"""Output files a worker wrote are kept in the store under their content, and the output video is stamped over them."""

import ctypes
import errno
import json
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import FileStamp, StaleSource
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import blobs, clips, storage, video_io
from senselab_core.runtime.compare import RunConfigFile, compare, holds_content
from senselab_core.runtime.execution.portable import SenselabReuse, collect_store, open_store, recorded_blobs
from senselab_core.runtime.store import output_identity
from senselab_core.testing.synth_video import synth_video
from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.files import OUTPUT_DIR_KEY, TOUCH_KEY, clip_wire, keep_fresh, video_wire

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
    held = blobs.as_entry(store, {"video": full, "list": [full]})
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
    held = blobs.as_entry(store, {"video": full})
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
    held = blobs.as_entry(store, {"video": _kept(store, b"reused", anchor)})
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
    assert blobs.collect(store, lambda: {kept["stamp"]["content"]}) == [f"incoming/{stale.name}"]
    for form in (kept, dropped):
        os.utime(Path(form["source"]).parent, (0.0, 0.0))
    removed = blobs.collect(store, lambda: {kept["stamp"]["content"]})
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
        inputs: dict[str, str] = {}
        like: dict[str, str] = {}
        outputs = {"a": "Video", "b": "list[Video]", "c": "Audio", "d": "list[Audio]"}

    assert blobs.video_ports(Spec()) == ("a", "b")  # type: ignore[arg-type]


def test_a_task_with_a_video_port_is_sent_its_output_directory_and_no_other_task_is(store: Store) -> None:
    """Only a request of a task with a video output carries the directory; the params are otherwise as given."""

    class Videos:
        inputs: dict[str, str] = {}
        like: dict[str, str] = {}
        outputs = {"video": "Video"}

    class Audios:
        inputs: dict[str, str] = {}
        like: dict[str, str] = {}
        outputs = {"audio": "Audio"}

    params, incoming = blobs.request_params(Videos(), {"profile": "archival"}, store)  # type: ignore[arg-type]
    assert incoming is not None and params == {
        "profile": "archival",
        OUTPUT_DIR_KEY: str(incoming),
        TOUCH_KEY: store.policy.ages.staging / blobs.TOUCH_FRACTION,
    }
    assert blobs.request_params(Audios(), {"x": 1}, store) == ({"x": 1}, None)  # type: ignore[arg-type]
    blobs.discard(store, incoming)
    assert not incoming.exists()


def test_a_cut_of_a_video_is_sent_no_output_directory(store: Store) -> None:
    """A clip is a span of its source, so a task whose outputs are only `like` a video input writes no file."""

    class Cut:
        inputs = {"series": "Sequenced"}
        like = {"clips": "series"}
        outputs = {"clips": "list[Sequenced]"}

    assert blobs.video_ports(Cut()) == ()  # type: ignore[arg-type]
    assert blobs.request_params(Cut(), {"pad_s": 0.0}, store) == ({"pad_s": 0.0}, None)  # type: ignore[arg-type]


def test_the_video_ports_of_a_result_are_kept_and_the_other_ports_are_not_touched(
    store: Store, anchor: dict[str, Any]
) -> None:
    """A single port and a list port are kept item by item; an audio port is returned as it is."""

    class Spec:
        inputs: dict[str, str] = {}
        like: dict[str, str] = {}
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
        store = _open(tmp_path / name)
        return blobs.as_entry(store, {"video": _kept(store, body, on)})

    one = held("one", b"bytes", anchor)
    assert output_identity(one) == output_identity(held("two", b"bytes", anchor))
    assert output_identity(one) != output_identity(held("three", b"BYTES", anchor))
    assert output_identity(one) != output_identity(held("four", b"bytes", {**anchor, "clock_id": "c"}))


def test_stored_and_resolved_videos_compare_by_content(store: Store, tmp_path: Path, anchor: dict[str, Any]) -> None:
    """Verify sampling compares two runs' videos by content, whatever the path or stat fields; empty ones hold none."""
    bounds = RunConfigFile.load().thresholds
    other_store = _open(tmp_path / "other")
    one = blobs.as_entry(store, {"video": _kept(store, b"bytes", anchor)})
    same = blobs.as_entry(other_store, {"video": _kept(other_store, b"bytes", anchor)})
    third = _open(tmp_path / "third")
    other = blobs.as_entry(third, {"video": _kept(third, b"BYTES", anchor)})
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
    listed = blobs.listed(blobs.as_entry(store, {"video": named}))
    (entry / "context.json").write_text(json.dumps({"context": {"senselab": {"blobs": listed}}}))
    assert collect_store(store) == [stray["stamp"]["content"]]
    assert Path(named["source"]).exists()


def _aged(store: Store, form: dict[str, Any]) -> None:
    os.utime(Path(form["source"]).parent, (0.0, 0.0))


def _claimed(store: Store) -> list[str]:
    return sorted(p.name for p in _blobs(store).glob(f"{blobs.CLAIM}*"))


def test_a_writer_that_reaches_a_content_the_collector_has_claimed_leaves_its_blob_in_place(
    store: Store, anchor: dict[str, Any]
) -> None:
    """A writer arriving between the claims and the re-check installs its own copy; the old directory is dropped."""
    old = _kept(store, b"raced", anchor)
    _aged(store, old)
    reads: list[int] = []

    def referenced() -> set[str]:
        reads.append(1)
        if len(reads) == 2:  # every claim is made: a writer arrives, and an entry now names the content
            _kept(store, b"raced", anchor, "b.mp4")
            return {old["stamp"]["content"]}
        return set()

    blobs.collect(store, referenced)
    assert Path(old["source"]).read_bytes() == b"raced" and not _claimed(store)


def test_the_references_are_read_once_before_the_claims_and_once_after_all_of_them(
    store: Store, anchor: dict[str, Any]
) -> None:
    """The set an entry walk builds is read twice however many content directories there are."""
    for n in range(5):
        _aged(store, _kept(store, f"b{n}".encode(), anchor, f"{n}.mp4"))
    reads: list[int] = []

    def referenced() -> set[str]:
        reads.append(1)
        return set()

    assert len(blobs.collect(store, referenced)) == 5
    assert len(reads) == 2


def test_a_collector_puts_back_a_claimed_content_that_was_touched_or_is_named_again(
    store: Store, anchor: dict[str, Any]
) -> None:
    """Between claim and removal the content's age and references are read again; a young or named one is restored."""
    old = _kept(store, b"touched", anchor)
    name = old["stamp"]["content"]
    _aged(store, old)
    reads: list[int] = []

    def touched() -> set[str]:
        reads.append(1)
        if len(reads) == 2:
            [claim] = _claimed(store)
            os.utime(_blobs(store) / claim)
        return set()

    assert blobs.collect(store, touched) == []
    assert Path(old["source"]).read_bytes() == b"touched" and not _claimed(store)
    _aged(store, old)
    named = [set(), {name}]
    assert blobs.collect(store, lambda: named.pop(0) if named else set()) == []
    assert Path(old["source"]).exists() and not _claimed(store)


def test_a_second_collector_leaves_the_claim_of_the_first_alone_whatever_the_age_of_its_content(
    store: Store, anchor: dict[str, Any]
) -> None:
    """A claim is aged by the time in its name, not by the old content's mtime, so a collector in between keeps it."""
    old = _kept(store, b"two", anchor)
    _aged(store, old)
    inner: list[list[str]] = []
    reads: list[int] = []

    def referenced() -> set[str]:
        reads.append(1)
        if len(reads) == 2:
            inner.append(blobs.collect(store, set))  # the second collector, while the first holds its claim
        return set()

    assert blobs.collect(store, referenced) == [old["stamp"]["content"]]
    assert inner == [[]]


@pytest.mark.parametrize("named", [False, True])
def test_a_collector_whose_claim_was_removed_by_another_neither_raises_nor_reports_it(
    store: Store, anchor: dict[str, Any], named: bool
) -> None:
    """A claim gone at the re-check, whether to remove or to put back, is another collector's."""
    old = _kept(store, b"gone", anchor)
    _aged(store, old)
    reads: list[int] = []

    def referenced() -> set[str]:
        reads.append(1)
        if len(reads) == 2:
            for claim in _claimed(store):
                shutil.rmtree(_blobs(store) / claim)
            return {old["stamp"]["content"]} if named else set()
        return set()

    assert blobs.collect(store, referenced) == []
    assert not Path(old["source"]).exists()


def test_a_stale_claim_is_removed_by_the_time_in_its_name(store: Store) -> None:
    """A claim a dead collector left goes once the time its name carries is older than the staging age."""
    now = time.time()
    stale = _blobs(store) / f"{blobs.CLAIM}{int(now - store.policy.ages.staging - 10)}-{'a' * 32}"
    fresh = _blobs(store) / f"{blobs.CLAIM}{int(now)}-{'b' * 32}"
    for claim in (stale, fresh):
        claim.mkdir(parents=True)
        os.utime(claim, (now, now))  # an mtime that says nothing
    blobs.collect(store, set)
    assert not stale.exists() and fresh.exists()


def test_a_writer_whose_content_directory_is_claimed_after_its_check_starts_again(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim landing after the writer checked the directory, before the file moves in, is seen by the re-check."""
    old = _kept(store, b"again", anchor)
    holder = Path(old["source"]).parent
    fired: list[int] = []
    utime = os.utime

    def claiming(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - os.utime's own signature
        if not fired:
            fired.append(1)
            holder.rename(holder.with_name(blobs.CLAIM + "0-" + "c" * 32))
        utime(*args, **kwargs)

    monkeypatch.setattr(os, "utime", claiming)
    kept = _kept(store, b"again", anchor, "c.mp4")
    assert fired and Path(kept["source"]).parent == holder and Path(kept["source"]).read_bytes() == b"again"


def test_a_writer_whose_content_directory_is_claimed_after_it_moved_the_file_in_carries_it_to_a_new_one(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim landing after the move-in is found by the check after the link; the file is taken to a new directory."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "d.mp4", b"carried", anchor)
    content = from_wire_form(form).stamp.content  # type: ignore[attr-defined]
    holder = _blobs(store) / content
    fired: list[int] = []
    fsync = os.fsync

    def claiming(fd: int) -> None:
        if not fired:
            fired.append(1)
            holder.rename(holder.with_name(blobs.CLAIM + "0-" + "d" * 32))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", claiming)
    kept = blobs.keep(store, incoming, [form])[0]
    assert fired and Path(kept["source"]).read_bytes() == b"carried" and Path(kept["source"]).parent == holder


def test_a_put_back_never_replaces_the_directory_a_writer_made_under_the_name(
    store: Store, anchor: dict[str, Any]
) -> None:
    """A claim put back while a writer has made its own empty directory keeps the writer's and merges its file in."""
    old = _kept(store, b"merged", anchor)
    name = old["stamp"]["content"]
    holder = Path(old["source"]).parent
    _aged(store, old)
    reads: list[int] = []
    made: list[int] = []

    def referenced() -> set[str]:
        reads.append(1)
        if len(reads) == 2:  # the claim is made; a writer makes an empty directory; an entry now names the content
            holder.mkdir()
            made.append(holder.stat().st_ino)
            return {name}
        return set()

    assert blobs.collect(store, referenced) == []
    assert holder.stat().st_ino == made[0] and not _claimed(store)
    assert Path(old["source"]).read_bytes() == b"merged"


def test_a_writer_whose_destination_vanished_before_the_move_in_retries_while_its_source_exists(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination removed after the writer's touch is not the source's fault: the install starts again."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "e.mp4", b"retried", anchor)
    holder = _blobs(store) / from_wire_form(form).stamp.content  # type: ignore[attr-defined]
    fired: list[int] = []
    utime = os.utime

    def removing(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - os.utime's own signature
        utime(*args, **kwargs)
        if not fired:
            fired.append(1)
            shutil.rmtree(holder)

    monkeypatch.setattr(os, "utime", removing)
    kept = blobs.keep(store, incoming, [form])[0]
    assert fired and Path(kept["source"]).read_bytes() == b"retried"


def test_a_writer_whose_source_is_gone_is_a_content_fault(store: Store, anchor: dict[str, Any]) -> None:
    """Only a source that is no longer there is the item's fault."""
    incoming = blobs.incoming_dir(store)
    form = _written(incoming, "f.mp4", b"vanished", anchor)
    video = from_wire_form(form)
    assert isinstance(video, Video)
    taken = video_io.stamp(video.source)
    (incoming / "f.mp4").unlink()
    with pytest.raises(ContentFault, match="gone"):
        blobs._install(store, incoming, "f.mp4", taken, video_io.stamp)  # noqa: SLF001


def test_the_content_directory_is_touched_without_explicit_times(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user who only has write permission may touch it: `utime` is called with no times, never with a pair."""
    calls: list[tuple[Any, ...]] = []
    utime = os.utime

    def recording(path: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        calls.append((*args, kwargs.get("times")))
        utime(path, *args, **kwargs)

    monkeypatch.setattr(os, "utime", recording)
    _kept(store, b"touch", anchor)
    assert calls and all(c[0] is None for c in calls)


def test_a_request_directory_touched_after_its_claim_is_put_back(store: Store) -> None:
    """A worker's touch landing between the claim and the re-check keeps its request directory."""
    live = blobs.incoming_dir(store)
    os.utime(live, (0.0, 0.0))
    reads: list[int] = []

    def touched() -> set[str]:
        reads.append(1)
        if len(reads) == 2:
            [claim] = [p for p in live.parent.iterdir() if p.name.startswith(blobs.CLAIM)]
            os.utime(claim)
        return set()

    assert blobs.collect(store, touched) == []
    assert live.exists()


def test_the_output_directory_is_touched_while_the_body_runs_and_not_when_the_request_gives_no_interval(
    tmp_path: Path,
) -> None:
    """`keep_fresh` refreshes the directory's mtime from a thread each interval; without `TOUCH_KEY` it does nothing."""
    os.utime(tmp_path, (0.0, 0.0))
    with keep_fresh({OUTPUT_DIR_KEY: str(tmp_path)}):
        pass
    assert tmp_path.stat().st_mtime == 0.0
    with keep_fresh({OUTPUT_DIR_KEY: str(tmp_path), TOUCH_KEY: 0.01}):
        deadline = time.monotonic() + 60  # a hang cap
        while tmp_path.stat().st_mtime == 0.0 and time.monotonic() < deadline:
            threading.Event().wait(0.01)
    assert tmp_path.stat().st_mtime > 0.0


def test_a_rename_with_no_replace_refuses_an_existing_name_even_an_empty_directory(tmp_path: Path) -> None:
    """The put-back's rename leaves a directory that is there, empty or not, and moves into a free name."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        storage.rename_no_replace(tmp_path, "a", "b")
    storage.rename_no_replace(tmp_path, "a", "c")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b", "c"]
    with pytest.raises(FileNotFoundError):
        storage.rename_no_replace(tmp_path, "a", "d")


class _NoNoReplaceRename:
    """A libc with neither `renameat2` nor `renamex_np`, as a file system without the syscalls is reached."""


def _fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda *_, **__: _NoNoReplaceRename())


def test_with_neither_syscall_the_rename_reads_no_errno_and_takes_the_checked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An errno left by an earlier call does not decide a rename that made no syscall."""
    _fallback(monkeypatch)
    (tmp_path / "a").mkdir()
    ctypes.set_errno(errno.EEXIST)
    storage.rename_no_replace(tmp_path, "a", "b")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b"]


def test_on_the_checked_path_a_put_back_merges_into_a_directory_a_writer_filled_after_the_check(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's directory, made and filled between the name check and the rename, is kept and merged into."""
    _fallback(monkeypatch)
    old = _kept(store, b"filled", anchor)
    name = old["stamp"]["content"]
    holder = Path(old["source"]).parent
    _aged(store, old)
    lexists = os.path.lexists
    made: list[int] = []

    def filling(path: Any) -> bool:  # noqa: ANN401 - os.path.lexists's own signature
        found = lexists(path)
        if Path(path) == holder and not made:
            holder.mkdir()
            (holder / "w.part").write_bytes(b"writer")
            made.append(holder.stat().st_ino)
        return found

    monkeypatch.setattr(os.path, "lexists", filling)
    named = [set(), {name}]
    assert blobs.collect(store, lambda: named.pop(0) if named else {name}) == []
    assert made and holder.stat().st_ino == made[0] and not _claimed(store)
    assert Path(old["source"]).read_bytes() == b"filled" and (holder / "w.part").read_bytes() == b"writer"


def test_a_release_that_fails_does_not_leave_the_other_claims_hidden(
    store: Store, anchor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each claim is put back whatever happened to the one before; the failure is raised after."""
    _fallback(monkeypatch)
    forms = [_kept(store, body, anchor, f"{n}.mp4") for n, body in enumerate((b"one", b"two"))]
    for form in forms:
        _aged(store, form)
    names = {f["stamp"]["content"] for f in forms}
    rename = os.rename
    failed: list[str] = []

    def failing_once(src: Any, dst: Any, **kwargs: Any) -> None:  # noqa: ANN401 - os.rename's own signature
        if not Path(dst).name.startswith(blobs.CLAIM) and not failed:
            failed.append(Path(dst).name)
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(dst))
        rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", failing_once)
    named = [set(), names]
    with pytest.raises(OSError, match=os.strerror(errno.EIO)):
        blobs.collect(store, lambda: named.pop(0) if named else names)
    assert len(failed) == 1 and len(_claimed(store)) == 1
    [other] = [f for f in forms if f["stamp"]["content"] != failed[0]]
    assert Path(other["source"]).exists()


def _rereading(stale: int, delegate: Any = video_io.stamp) -> tuple[Any, list[Path]]:  # noqa: ANN401 - a stamp function
    """A stamp function that reads a source once, then raises `StaleSource` for the next `stale` reads."""
    calls: list[Path] = []

    def stamp(path: Any) -> FileStamp:  # noqa: ANN401 - a path
        calls.append(Path(path))
        if 1 < len(calls) <= 1 + stale:
            raise StaleSource(f"{path} changed while it was read")
        found: FileStamp = delegate(path)
        return found

    return stamp, calls


def _second_writer(store: Store, body: bytes, anchor: dict[str, Any], stamp: Any) -> dict[str, Any]:  # noqa: ANN401
    incoming = blobs.incoming_dir(store)
    kept: dict[str, Any] = blobs.keep(store, incoming, [_written(incoming, "b.mp4", body, anchor)], stamp=stamp)[0]
    return kept


def test_a_kept_blob_that_changed_while_read_is_read_again_and_kept(store: Store, anchor: dict[str, Any]) -> None:
    """A blob whose ctime changed under one read is read once more, and the writer returns it."""
    first = Path(_kept(store, b"same", anchor)["source"])
    inode = first.stat().st_ino
    stamp, calls = _rereading(1)
    second = _second_writer(store, b"same", anchor, stamp)
    assert Path(second["source"]) == first and first.stat().st_ino == inode
    assert calls[1:] == [first, first]


def test_a_reread_that_finds_other_bytes_installs_the_writers(store: Store, anchor: dict[str, Any]) -> None:
    """The read after the stale one sees bytes not of the name's content; the writer's file replaces them."""
    first = Path(_kept(store, b"good", anchor)["source"])
    first.chmod(0o644)
    first.write_bytes(b"rot!")
    stamp, calls = _rereading(1)
    second = _second_writer(store, b"good", anchor, stamp)
    assert Path(second["source"]).read_bytes() == b"good" and calls[1:] == [first, first]


def test_a_blob_that_changes_under_every_read_is_an_infrastructure_fault_at_the_bound(
    store: Store, anchor: dict[str, Any]
) -> None:
    """Reads stop at the configured count and the writer raises a typed fault naming the file."""
    first = Path(_kept(store, b"busy", anchor)["source"])
    bound = blobs.KeepPolicy.load_default().stale_reads_max
    stamp, calls = _rereading(bound + 1)
    with pytest.raises(InfrastructureFault, match=re.escape(str(first))) as raised:
        _second_writer(store, b"busy", anchor, stamp)
    assert isinstance(raised.value, blobs.BlobUnsettled) and len(calls) == 1 + bound


SPAN = (40_000_000, 120_000_000)
ROOT = "ab" * 32


def test_an_entry_holds_a_clip_of_a_kept_blob_as_that_blob_and_its_span(store: Store, anchor: dict[str, Any]) -> None:
    """A clip of a kept file is stored over the blob with its span and root, and resolving it records the clip."""
    kept = _kept(store, b"a kept source", anchor)
    clip = clip_wire(kept, SPAN, ROOT, None)
    held = blobs.as_entry(store, {"clips": [clip]})
    [form] = held["clips"]
    assert form["format"] == "video-blob@3.0" and form["span"] == {"start_ns": SPAN[0], "end_ns": SPAN[1]}
    assert blobs.listed(held) == [{"blob": form["blob"], "size": kept["stamp"]["size"]}]
    [back] = blobs.resolved(store, held)["clips"]
    assert from_wire_form(back) == from_wire_form({**clip, "stamp": kept["stamp"]})
    assert clips.recorded(kept["stamp"]["content"], SPAN, ROOT)


def test_an_entry_holds_a_clip_of_another_file_at_its_path_and_resolves_it_as_the_file_is_now(
    store: Store, tmp_path: Path
) -> None:
    """A clip of another file is held with its stamp; resolved, it has the file's stat now; gone, it is lost."""
    source = synth_video(tmp_path / "src.avi", frames=4)
    clip = clip_wire(wire_form(source), SPAN, ROOT, None)
    held = blobs.as_entry(store, {"clips": [clip]})
    assert [from_wire_form(f) for f in held["clips"]] == [from_wire_form({**clip, "stamp": wire_form(source)["stamp"]})]
    listed = blobs.listed(held)
    assert [(f["source"], FileStamp.model_validate(f["stamp"])) for f in listed] == [(source.source, source.stamp)]
    assert not blobs.missing(store, listed)
    os.utime(source.source, (1.0, 1.0))
    [back] = blobs.resolved(store, held)["clips"]
    assert back["stamp"]["mtime_ns"] == 1_000_000_000 and back["stamp"]["content"] == source.stamp.content
    video_io.check(FileStamp.model_validate(back["stamp"]), source.source)
    assert clips.recorded(source.stamp.content, SPAN, ROOT)
    entry = Path(store.path) / "entries" / "00" / "y"
    entry.mkdir(parents=True)
    (entry / "context.json").write_text(json.dumps({"context": {"senselab": {"blobs": listed}}}))
    assert blobs.referenced_by(Path(store.path)) == set()
    Path(source.source).unlink()
    assert blobs.missing(store, listed)
    with pytest.raises(OSError, match="No such file"):
        blobs.resolved(store, held)


def test_a_clips_source_rewritten_in_place_at_its_size_makes_the_entry_lost(store: Store, tmp_path: Path) -> None:
    """Changed stat fields send the file to be hashed again: other bytes are a lost entry, the same bytes are kept."""
    source = synth_video(tmp_path / "src.avi", frames=4)
    held = blobs.as_entry(store, {"clips": [clip_wire(wire_form(source), SPAN, ROOT, None)]})
    listed = blobs.listed(held)
    path = Path(source.source)
    body = path.read_bytes()
    path.write_bytes(body)
    [same] = blobs.resolved(store, held)["clips"]
    assert same["stamp"]["content"] == source.stamp.content and not blobs.missing(store, listed)
    path.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
    assert blobs.missing(store, listed)
    with pytest.raises(OSError, match="other bytes"):
        blobs.resolved(store, held)


def test_clips_of_equal_frames_in_other_files_compare_equal_and_other_frames_do_not(
    store: Store, tmp_path: Path
) -> None:
    """Verify sampling compares a clip by its identity: the frames', whatever file and span hold them."""
    bounds = RunConfigFile.load().thresholds
    one, two = synth_video(tmp_path / "a.avi", frames=4), synth_video(tmp_path / "b.avi", frames=5)

    def held(video: Video, span: tuple[int, int], root: str) -> dict[str, Any]:
        return blobs.as_entry(store, {"clips": [clip_wire(wire_form(video), span, root, None)]})

    first = held(one, SPAN, ROOT)
    assert compare(first, held(two, (0, 80_000_000), ROOT), bounds).agree
    assert not compare(first, held(one, SPAN, "cd" * 32), bounds).agree


@pytest.mark.parametrize(
    "tag", ["video@1.0", "video-blob@1.0", "video@1.1", "video-blob@1.1", "video@2.0", "video-blob@2.0"]
)
def test_an_entry_in_a_retired_video_format_is_not_read_and_its_job_runs_again(tag: str) -> None:
    """A stored video or blob of a format before clips were spans of their source is refused as retired."""
    from senselab_core.kernel.wire import WireFormatRetired  # noqa: PLC0415
    from senselab_core.runtime.execution.outputs import read_port  # noqa: PLC0415

    with pytest.raises(WireFormatRetired, match="retired format"):
        from_wire_form({"format": tag})
    with pytest.raises(WireFormatRetired):
        read_port("t", "video", "Video", {"format": tag})


def test_an_entry_that_recorded_a_retired_wire_format_is_run_again(store: Store, anchor: dict[str, Any]) -> None:
    """Reuse replaces an entry that recorded an output in a retired format, of any type, and serves the rest."""
    from senselab_core.runtime.execution.outputs import wire_formats_in  # noqa: PLC0415

    reuse = SenselabReuse()
    reuse.bind(store)
    here = str(store.path)
    old = _Candidate(here, {"senselab": {"formats": ["video-blob@1.0"]}})
    older = _Candidate(here, {"senselab": {"formats": ["absent@1.0", "intervals@1.0"]}})
    current = _Candidate(here, {"senselab": {"formats": ["absent@1.0", "video-blob@3.0"]}})
    assert reuse._retired(old) and reuse._retired(older)  # noqa: SLF001
    assert not reuse._retired(current) and not reuse._retired(_Candidate(here, {}))  # noqa: SLF001
    held = blobs.as_entry(store, {"video": _kept(store, b"formats", anchor), "other": [{"format": "absent@1.0"}, 3]})
    assert wire_formats_in(held) == ["absent@1.0", "video-blob@3.0"]
