# ADR-005: Signal and time model

**Status:** accepted, 2026-10-30.

## Context
Architect review §7 (R-43): a `Signal` was one array with one sampling rate, spans had no units,
and time maps came only from synchronisation. That cannot cover mixed-rate wearables,
variable-frame-rate video or long recordings.

## Decision
- **The data model is protocol-shaped.**
  - Tasks accept protocols, not concrete classes: `RegularSeries`, `IrregularSeries`,
    `FrameSequence`, `Text`.
  - Concrete types (`Audio`, `ECG`, `Video`, …) implement them and validate units and layout.
- **A `Recording`** holds named **channel groups**.
  - Each group is regular (its own sampling rate) or irregular (per-sample timestamps).
  - A wearable with ECG at 250 Hz and accelerometry at 50 Hz is one recording with two groups.
- **Time** is integer nanoseconds on a named `clock_id`.
  - A `TimeAnchor` ties a clock to absolute time (it may be date-shifted for privacy).
  - A `TimeMap` (offset plus drift, or piecewise, with uncertainty) relates two clocks. It can come
    from metadata or from a synchronisation task, and is used as a declared input (ADR-002).
- **Spans** carry `{start_ns, end_ns, clock_id}`. Durations and values carry units.
- **Video** with a variable frame rate is a `FrameSequence` with frame timestamps.
- **Long recordings** are accessed lazily, by time range and in chunks. Identity is chunked
  (ADR-002), so a multi-day recording is never hashed or loaded whole.

## Consequences
- Generic tasks (P-26) are written against the protocols and run on any group that implements
  them.
- Integer time removes float drift in long recordings.
- Frame-rate and sample-rate conversions are explicit tasks.

## Alternatives rejected
- **One class with a single rate.** It cannot express mixed-rate recordings.
- **Float seconds.** Precision loss over days.

## Note 2026-11-01: where whole-file hashing lives

Stamping a file on read hashes every byte, and that now lives in the runtime (`runtime/audio_io.py`), not the
kernel. It still conflicts with "never hashed whole" above; that conflict remains R-109 and is decided in
Phase 2.

## Amendment 2026-11-01: chunked stamps resolve the whole-file conflict

- A source stamp records the per-chunk sha256 digests of the file on the `content_identity` grid (64 MiB) beside
  their root, which stays the recording's identity. Taking a stamp hashes the file once, to take its identity; a
  windowed read then verifies only the chunks the decoder reads, each read whole, hashed and compared before any of
  its bytes is decoded, and `check` of a stamp taken elsewhere verifies the same way, reading only the chunks the
  sound header lies in. A `cp -p` rewrite inside a chunk a read touches still raises `StaleSource`; one in a chunk it
  does not touch is caught by the next read that touches it, or by `check` of a stamp this process took (its ctime).
  The stamp change bumps the signal wire formats to `recording@2.0`, `audio@2.0` and `regular-group@2.0` (ADR-006).
  This closes the note above (R-109, P2-21; Phase 2 Task 11b).

## Amendment 2026-11-02: NaN in signals (H-R38)

This states in the ADR a rule that `design.md` §2 held alone (R-130).

- No signal holds an infinite sample.
- A regular group, audio included, refuses NaN when built and when decoded: a NaN in audio is a producer defect
  (0/0 on silence).
- An irregular group holds NaN as its missing-sample marker (pose and physiological dropouts), as the one quiet
  NaN of ADR-006. `Events.value` admits NaN.

## Amendment 2026-11-02: decoded samples and their stamp (Phase 2 Task 34a)

- Held samples and a file's stamp are exclusive unless the reader issues both: `RegularGroup.decoded_from(group,
  reader)` decodes a source group and holds the samples with the stamp and `decoded`, their `npy@1` digest. Only such
  a group is identified as its file is; validation checks the held samples still have `decoded`. Otherwise a held
  group's identity comes from its samples (R-171). Signal wire formats `@2.1` (ADR-006).

## Amendment 2026-11-03: the channel layout is in a source's identity (Phase 3 Task 2)

- Supersedes the 2026-11-01 amendment's "their root, which stays the recording's identity". A file-backed audio's
  identity is `"content:" + identity_digest("audio-file@1", {content: <root>, channels: <layout>})`, and a
  `Recording` of one stamped group takes the groups digest. Every file-backed audio takes a new identity, clock id and
  cache keys (ADR-006 amendment 2026-11-03).

## Amendment 2026-12-13: accelerometry, table series and one stamping (Phase 4 Task 10)

- `Accelerometry` is a `Recording` of one regular group named `accel`: one or three channels of type `accel`, all in
  one unit, `g` or `m/s^2` (`ACCEL_UNITS`, the one source of the set). A regular group holds no NaN, so
  accelerometry holds none; an irregular group is not accelerometry. Its wire format is `accelerometry@1.0`. It
  compares and hashes exact: audio's `samples` threshold is in full-scale units and is a different physical
  tolerance in `g` and `m/s^2` (R-346).
- `Audio` and `Accelerometry` share `RegularRecording` (one regular group, the `RegularSeries` reads). It is not a
  port type.
- The chunked stamp of the 2026-11-01 amendment is one implementation, `runtime/stamping.py`, over a `Codec` that
  opens a file's bytes as a format and describes it (frames, rate, channel count, header digest). `audio_io` supplies
  the sound codec and `series_io` the table codec; neither holds stamping code. A table file is read whole through
  the chunk-checked file, so a rewrite keeping size, mtime and inode still raises `StaleSource`.
- `series_io.open_series(path, layout, kind=...)` reads a CSV or Parquet file as a `SeriesLayout` declares. A layout
  with a rate is regular and stamped. A layout with a time column is irregular and holds int64 nanosecond
  timestamps; its NaN cells are missing samples. A layout with both is refused. The clock is the layout's `clock_id`.
- A table channel is named by the column it is read from, so the stamp's channels, which are in the group's identity,
  are the columns read, in order, and a decode takes them from the value. A layout that reads column `y` as channel
  `x` is refused; two selections of one file are two identities.
- A time column states its `time_unit` (`s`, `ms`, `us`, `ns`), a required `SeriesLayout` field when there is a time
  column. An integer column converts exactly; a float is rounded to the nearest nanosecond. A time past int64
  nanoseconds in its unit, a missing time, and a column that is not numbers (ISO datetimes included; they are not
  parsed) are `TimeColumnUnreadable`.
- A table-backed source group is not yet a task input: `bind_input` raises `TableBackedInput`, and `job.stale` reports
  an `UndecodableSource` as a fault. Carrying the codec in the stamp, so `stale` and the wire pick the reader, is the
  way out and is not done.
- The parse of a stamped table file is kept per process by (path, stamp digest) (`PARSED`, four entries), and a later
  window checks the stamp by `os.stat` alone. Measured on a 65.5 MB, three-column, 2-million-row CSV (a loaded
  laptop, so an upper bound): opening 0.54 s, the first 1 s window 0.49 s (hash and parse of the whole file), each
  later window 0.08 ms; before, every window cost the first. The file is still read whole, once.

## Amendment 2026-12-20: Video, and audio on the video's clock (Phase 4 Task 29b)

- `Video` is a stamped container file: its absolute path, a `FileStamp` (the stat fields, the chunked content digests and
  their root, and a `header` that is the constant digest of an empty description) and a `TimeAnchor`. The host reads the
  bytes and nothing else: no container library is imported in the caller's process, and the main env never needs `av`
  (owner decision Q4, P-25). Streams and frames are read by the task that decodes the file, in its own env. A `Video` is
  not a `Recording`: a recording is channel groups of samples. Its wire format is `video@1.0` and it is a port type.
- The identity of a video is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
  identity>})`, derived by validation, so one file at two paths is one identity and its clock is named by it. The path is
  made absolute when the file is opened (a worker does not share the caller's directory) and is not in the identity. A
  rewritten file is detected as an audio file's is: `os.stat` and the ctime for a stamp this process took, a full
  comparison of the chunk digests for one it did not (`video_io.check`), and, in a worker, every chunk it reads
  (`senselab_worker.chunked.ChunkChecked`, the one reader the sound files also use; a chunk that differs is a content
  fault, never decoded).
- A video's wire form carries its path and stamp, where an audio's carries its samples: a worker reads the file. The
  context records no decoder for a video: the env that decodes it is in the env lock, which is already in the context.
- `multimodal.demux` gives a video's audio stream, in its rate and channels as float32 full scale, on the video's clock:
  the output's anchor is the video's. The worker probes the container itself. The container's start is the earliest
  stream start (FFmpeg's convention; a stream with no start time starts at zero), and the clock's zero is there. The
  audio is placed at its first decoded timestamp: the silence in front of its samples is that timestamp less the
  container's start, rounded half to even to whole samples and never negative, so sample `k` is `k / sampling_rate`
  seconds after the container's start. The silence is samples that were not recorded.
- Timestamps are the true times rounded to a tick of the stream's time base, so a frame may lie off its samples by up to a
  tick; Matroska and WebM tick in milliseconds (22 samples at 44.1 kHz). A timestamp that is further than one sample
  period plus one tick of that stream's time base from where the samples before it end is a content fault, and so is a
  first decoded timestamp that far from the stream's declared start: a jump is not closed up, and a decoder that began
  late is not placed early.

### Alternatives rejected
- **A second output carrying the offset, the audio starting at its first sample.** An `Audio` has one clock origin; every
  task downstream would read audio whose sample 0 is not the clock's zero and take the offset from a port it need not
  read.
- **Probing on the host, in the main env or through the env.** `av` in the main env is unlocked state and brings the GPL
  codec libraries into it; a probe through the env starts a worker to read what the decoding worker reads anyway.
- **A one-sample timestamp tolerance.** It refuses ordinary Matroska and WebM audio, whose timestamps are whole
  milliseconds.

## Amendment 2026-12-20: a video is an output, kept as a blob (Phase 4 Task 29d)

- A task may output a `Video`. Its backend's worker writes the encoded file into a directory the request names
  (`_output_dir`, a reserved request key beside `_fault`, set only for a task with a `Video` output port), and returns the
  `video@1.0` wire form of that file. The wire form's stat fields (`mtime_ns`, `inode`, `device`) are zero: the worker
  states what it wrote, and the host stamps the file it keeps, so the form is the same for the same bytes.
- The host keeps the file in the store under its content: `<store>/sidecars/blobs/<content>/<content>.mp4`, `<content>` the root
  of the file's content identity. It reads the bytes itself and refuses (a content fault) a file outside the request's
  directory and a file whose size or content differs from the worker's stamp; a blob of that name whose bytes differ is
  replaced, and two outputs of one content are one file. The output `Video` is stamped over the kept file.
- A store entry holds the output as `video-blob@1.0` (`VideoBlob`, a wire type that is no port value, over a `BlobStamp`:
  the stamp without the stat fields, which `FileStamp` extends): the blob's path under `sidecars/blobs`, the stamp and
  the anchor. It names no absolute path and no inode, so the output identity (`output@3` over the entry's
  form) is the same wherever the store is and whoever wrote it; reading the entry resolves the form back to the
  `video@1.0` form over the blob, its stat fields read from the file (`blobs.resolved`). An entry whose blob is gone is not
  read: the job runs again. The entry's recorded context lists each blob it names with its size (`senselab.blobs`), and
  reuse checks that each is present in the store at that size; a blob that is gone or cut short makes the job a miss, which
  is recomputed and re-keeps the file.
- The host installs a blob with the store's sidecar API and the store policy's modes: the file is synced, linked under
  its content name only if none is there (a file of the same content already there is kept, one of other bytes is
  replaced), and the directory synced. Outputs of one request are written under `sidecars/blobs/incoming/<request>/`,
  which the request removes when it ends.
- Retention. A blob is kept while a recorded entry context names it. `collect_store` removes a blob no entry names and
  a request directory left by a crashed host, each only when older than the policy's `ages.staging`, so a blob whose
  entry is not yet committed is not removed.
  A collector reads the references once before its claims and once after all of them. It claims a candidate by renaming
  it to a name that carries the time (`gc-<seconds>-<id>`), reads its age again, and removes it only if still old and
  unnamed; otherwise it puts it back. A claim whose directory is gone belongs to another collector, and a claim a dead
  collector left is removed by the time in its name. A writer touches the content directory (no times given, so write
  permission suffices), and after linking checks that the content name still is its directory, else carries the file to
  a new one. The worker touches the request directory while it runs.
- The encode mode (`remux`, `audio-only` or `encode`) and the encoder are a note of the item's result (`EncodeMode`,
  beside `Unplaced`), recorded in the context (`senselab.encoding`) and the provenance attribute `senselab:encoding`.
  A remux is taken only of a source that is H.264 High, so the output is High whatever the mode.
- An output `Video` is on its input's clock (`like=` the input): the worker returns the input's anchor, so a re-encode of a
  recording is the same recording on the same clock and a `multimodal.demux` of either is on that clock. The clock is not
  renamed after the new file's identity.
- A file that has no video stream, no decodable frame or that cannot be read is an `Absent` output of cause `no-video`,
  `no-frames` or `unreadable` (content class: the file cannot have the value, so the absence is a result and is reused).
  A file that is empty, whose encode fails or times out, or whose output fails the check is a content fault.
- The worker verifies the input against its stamp by reading it whole before it hands the path to `ffmpeg`, which cannot
  read through the chunk-checked reader of a seekable container, and again after the encode: an input that changed during
  the encode is a content fault, and no output is returned.

### Alternatives rejected
- **A pydra file output (`pathlib.Path` in the job's work directory).** The store would copy the file into the entry, but
  the work directory of a pool job is pydra's and not known where a backend's result is read; the request's own directory
  under the store needs no knowledge of it and moves the file by one rename.
- **The `video@1.0` wire form in the entry.** It holds an absolute path and the stat fields of the writing host, which
  are not in the I-JSON range of the canonical form and would make the output identity depend on them.
- **Naming the output's clock after its own identity.** The re-encode would be a new recording as far as every clock
  consumer is concerned, and its audio would not align with the original's.
