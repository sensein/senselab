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

## Amendment 2026-12-20: one task cuts a series or a video (Phase 4 Task 29e)

- `Sequenced` is a port protocol (a `time_axis`: `samples` for a regular series, `frames` for a `Video`), and `RegularSeries`
  extends it. `signal.windows` and `signal.crop` take a `Sequenced` series, so a video is cut by the tasks that cut a
  series (P-26, P-37); `RegularSeries` ports are unchanged. `crop`'s `clips` are `like` the series.
- A backend declares the concrete type it reads through a protocol port (`BackendSpec.input_types`, `{"series": "Video"}`);
  it may retype only a port the task declares as a protocol, to a type that port accepts. The runtime decides a request's
  video ports (its output directory, the blobs kept) from the placed backend's input types, the rule the generated contract
  cases use. The `numpy` backends read series and refuse a video, and the `pyav` backends read a video and refuse anything
  else, each with `UnsupportedInput` naming the other.
- **One stack per task per run.** A backend is chosen by the profile's `stack_preferences` and placement is per task, so
  one run cuts either the series or the videos of its inputs, not both: a pipeline that crops the audio and the video of one
  recording is two runs, or a placement that reads input types (R-384).
- A `Video` may carry `frames_root`, the content root (`content_root` over chunks of the stream on the `content_identity`
  chunk grid) of its decoded frames, tagged `video-frames@2`: the stream is a header (time grid, pixel layout, size), then each frame's time in ns
  from the first frame (little-endian int64) and its pixel bytes as decoded (native layout), then the frame count. A frame's
  time is its container time rounded to a millisecond (Matroska's tick, the coarsest container time base in use), rounded
  on the container's own clock and then taken from the first frame's, so one stream in an MP4 and in a Matroska file is one
  stream. A video with a root is identified by it (`"content:" + identity_digest("video-frames@2", {"frames": root})`,
  derived by validation) instead of by its file's bytes, so equal frames in two files are one value and one key (P4-14).
- A root is a worker's result, not an input's. A wire mapping that states one is refused when it is bound as an input
  (`InputUnreadable`), and so is a `Video` object whose root the host did not record for its bytes: `blobs.keep` records
  the root beside each clip's blob (`<content>.root`), and `bind_input` accepts a rooted video only over such a blob whose
  record equals its root, so a clip the runtime returned chains into the next call and no other pairing of bytes and root
  is keyed. A worker that reads a video that states a root also decodes it and checks the root against its frames, a
  mismatch being a content fault. The kernel validates the form only; it never decodes.
- `video@2.0` and `video-blob@2.0` carry the root; `video@1` and `video-blob@1` are retired. An entry records the wire
  formats of its outputs, and reuse replaces an entry that recorded a retired one (any type), so its job runs again;
  entries from before the record are of `video.standardize`, whose task and backend versions are bumped so they miss. `video@2` compares by `identity`, `frames_root` and `anchor` (stamp and path `ignored`).
- Equal frames share a root when their container timestamps round to the same cell of the 1 ms grid at the same phase:
  times are rounded on the container's clock and then taken from the first frame's, so a stream copy of one timeline agrees
  in any container, and the same frames at another absolute offset (a re-stamped trim) agree only if the offset leaves each
  frame's rounded time at the same distance from the first's (at 30 fps the rounded steps cycle 33, 34, 33 ms). It is
  deterministic and never shares wrongly; whether P4-14's "equal frames" should be position-free is the owner's (R-385).
- A video whose frames fall in one cell of the grid (over 1000 fps) cannot be cropped: it is refused with `UnsupportedInput`
  naming the grid and the frame rate, since a clip would merge frames. A finer grid is another tag (R-385).
- A clip is the frames of a span, at or after its start and before its end, widened by `pad_s` and stopped at the video's
  start and end; it is the video stream only. It is re-encoded losslessly (H.264 in an MP4, `yuv420p`, x264 `crf` 0, `preset`, `threads`,
  a fixed nominal `frame_rate`, frame times on the millisecond grid and a time base of `1/ticks_per_second`, backend param
  `settings`): stream copy cuts at keyframes, so a clip would hold frames outside its span. The settings are in the call's
  identity, and the encode is a note of the result (mode `encode`, encoder `libx264`). The clip's root is of the frames its
  file decodes to, digested in the worker after the encode, so it names what was kept; because the encode is lossless those
  are the source's own frames in the span, and equal frames from two containers share a clip's identity whatever the encoder
  did (a lossy encode was not reproducible from one run to the next on a CPU node).
  A frame of an odd width or height is a content fault (yuv420p needs even sides; `video.standardize` crops to even).
- A clip is on a clock of its own, its identity; its absolute start is the video's plus its first frame's instant, and
  `extents` (the first frame's instant to the next frame's or the video's end, on the spans' clock) are what `signal.place`
  reads, as for a series. A span that starts before the video, ends after it or is on another clock is a content fault. A
  span that holds no frame (over a gap of a variable-rate video, between two frames or of no length) has an `Absent`
  clip, cause `no-frames`, and its own extent; the item goes on.
- Frame times are those of the frames the first video stream decodes to, in ns from the container's start (the earliest
  stream start): a file with an edit list (a lossless trim) lists packets that never decode, so packet times are not used.
  The step is their median spacing and the video ends one step after its last frame. `signal.windows` plans over `[0, end)`
  as for a series; `align="frames"` moves each edge to the first frame time at or after it, and a window left with no frame
  (over a gap) has zero length and keeps its label, so `windows` then `crop` is `Absent` for it. Only the video backend takes
  `frames`.
- A path for a `Sequenced` port opens as audio if it is a sound file and as a video otherwise; a wire mapping is bound by
  its format tag. Anything else is `InputUnreadable`.
- `frames.sample(times, fps, end)` is the one frame-sampling rule: instants from the first frame every `1/fps` s while a whole
  period fits before the end, each taking the latest frame at or before it; 1.x's `_resample_indices` at #646 is its parity
  reference.

### Alternatives rejected
- **Stream copy at keyframes.** It cannot cut at a frame, so a clip would not be the frames of its span.
- **A lossy encode (x264 `crf` 18).** It was the first choice, for file size, and its output was not the same from one run of a
  worker to the next on a CPU node (about 1 clip in 2000 of the generated batch-invariance case, with one thread and with four),
  so equal frames did not reliably share an identity. Lossless costs file size, and an H.264 profile (High 4:4:4 Predictive) that
  other decoders refuse; a clip is read by PyAV.
- **A second pair of tasks for video.** One behaviour in two tasks (P-37).
- **Choosing the backend per item from its input's type.** Placement does not read values; it is R-384.
- **Digesting the container's frame times as they are.** One stream in two containers would be two identities, since their
  time bases round the same times differently (33 ms and 33.333 ms at 30 fps).
