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

- `Video` is a stamped container file: its path, a `FileStamp` (the stat fields, the chunked content digests and their
  root, and `header`, the digest of the streams), the metadata of its streams and a `TimeAnchor`. No frame is decoded and
  the kernel holds none. It is not a `Recording`: a recording is channel groups of samples, and a video's frames are read
  by a task through the container's reader, as this ADR's protocols already say. Its wire format is `video@1.0` and it is
  a port type.
- A stream is a `VideoStream` (width, height, frame rate and count when the container states them) or an
  `AudioStream` (sampling rate, channel count), each with its container index, codec, start and duration in integer
  nanoseconds. A stream whose container states no start starts at zero, as FFmpeg's container does. The container's
  start, `Video.start_ns`, is the earliest start of its streams, and the video's clock has its zero there.
- The identity of a video is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
  identity>})`, derived by validation, so one file at two paths is one identity and its clock is named by it. The
  streams and the path are not in it. A rewritten file is detected as an audio file's is: `os.stat` and the ctime for a
  stamp this process took, a full comparison of the chunk digests for one it did not (`video_io.check`), and, in a
  worker, every chunk it reads against the stamp (`senselab_worker.chunked.ChunkChecked`, the one reader the sound files
  also use; a chunk that differs is a content fault, never decoded).
- A video's wire form carries its path and stamp, where an audio's carries its samples: a worker reads the file, and
  decoding a video into its wire form is not possible. The identity policies hash a video by its own identity, so the
  path never reaches a key.
- Streams are read by `senselab_worker.container.probe` (PyAV, stdlib and numpy otherwise). `open_video` calls it in the
  calling process, which therefore needs `av` (the `av` env has it); without it the call raises `ModuleNotFoundError`
  naming the package. The `pyav` backend of `multimodal.demux` reads its own probe in its env and never trusts the
  wire form's streams, so a probe by another version of `av` cannot move an output.
- `multimodal.demux` gives a video's audio stream, in its rate and channels as float32 full scale, on the video's clock:
  the output's anchor is the video's. An audio stream has a start offset from the container's start,
  `audio.start_ns - Video.start_ns`, never negative. The offset is added as silence in front of the samples, rounded
  half to even to whole samples, so sample `k` is `k / sampling_rate` seconds after the container's start and the audio's
  time origin is the container's. The silence is samples that were not recorded; a task that must know where recorded
  audio begins reads it from the video's streams. A timestamp jump of more than one sample inside the stream is a content
  fault, not a gap closed up.

### Alternatives rejected
- **A second output carrying the offset, the audio starting at its first sample.** An `Audio` has one clock origin; every
  task downstream would read audio whose sample 0 is not the clock's zero and take the offset from a port it need not
  read.
- **Trusting the host's probe in the worker.** Two versions of `av` can read a start time differently, and the file is
  already verified against the stamp; the worker reads what it decodes.
