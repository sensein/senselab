# Usage reports off by default

Some libraries that senselab runs send usage reports. Until now senselab turned them off only for workers, and only
with `SENSELAB_BLOCK_NETWORK=1`.

## What was sent

| Library | Report | Recipient | Off switch |
|---|---|---|---|
| `pyannote.audio` 4.x | on each pipeline call: audio duration, requested number of speakers, version, pipeline name, session id; also a count of model and pipeline loads | `otel.pyannote.ai` | `PYANNOTE_METRICS_ENABLED=false` |
| `pyannote.audio` 4.x | about once a minute after import, OpenTelemetry's metric about its own collection, even with metrics off | `otel.pyannote.ai` | shut the exporter down |
| `huggingface_hub` | names and versions of libraries, pipeline and file type in the user agent of Hub requests; `send_telemetry` | Hugging Face | `HF_HUB_DISABLE_TELEMETRY=1`, which reduces the user agent: hub, `transformers`, Python and torch versions and a session id remain |
| `transformers` | the id of a model without safetensors weights, to a conversion service | Hugging Face | `DISABLE_SAFETENSORS_CONVERSION=true` |
| vLLM | engine and host description | vLLM's usage server | `VLLM_NO_USAGE_STATS=1` |
| Ultralytics | task, model name (`custom` if not one of theirs), device, CPU, version, a hashed machine id | Google Analytics | no variable; `events.enabled = False` |
| MediaPipe from 0.10.35 on | a log record per landmarker, from native code that `SENSELAB_BLOCK_NETWORK` cannot stop | `play.googleapis.com/log` | none found; use an older release |

`transformers` 4.57 accepts only the exact value `true`; 5.x accepts any true value.

## Decisions

- One list, `NO_USAGE_REPORTS_ENV`, which `OFFLINE_ENV` includes. It holds no offline variable, so downloads work.
- `DO_NOT_TRACK` is not in it. The specific variables cover the same libraries, and in the user's process it would
  reach unrelated tools and would override an explicit `HF_HUB_DISABLE_TELEMETRY=0`. It stays in `OFFLINE_ENV`.
- Workers: senselab's values win. A worker is senselab's own process, and pyannote writes `true` into the parent's
  environment when it is imported, so an inherited value need not be a person's choice.
- The user's process: a value the user has set stays. `senselab/__init__.py` applies the list, which costs no import of
  a library.
- Libraries imported before senselab: `huggingface_hub` reads its variable once, so its constant is set. pyannote
  reads its variable at each call, but has by then written its own default there. That default and a user's `true` look
  the same, so senselab sets it to `false`.
- pyannote's exporter thread starts at import whatever the variable says. `stop_pyannote_exporter` closes the exporter
  and then the provider, at each place where senselab imports `pyannote.audio` and when pyannote was imported first.
  The order matters: the provider's shutdown collects once more and would send what is waiting. It cannot be started
  again, so `set_telemetry_metrics(True)` has no effect afterwards. `OTEL_SDK_DISABLED` would also stop a user's own
  OpenTelemetry.
- The workers that hold pyannote (`brouhaha`, `diarizen`) lock older code without the telemetry module; neither lock
  holds OpenTelemetry.
- MediaPipe is pinned to 0.10.33 in the `mediapipe-face` worker. PyPI wheels from 0.10.21 to 0.10.33 have no logging
  client. Its results differ slightly from those of 1.1.1 (table below). It has no Linux aarch64 wheel, so face geometry
  no longer runs there. The results are not cached and have no stage version; they record `mediapipe_version`. The lock's date moved by five days because PyAV 19.0.1 was yanked.
- The pose Docker image is bounded below 0.10.30, not pinned to 0.10.33: from 0.10.30 on MediaPipe has no
  `mediapipe.solutions`, which the visualization worker uses. The published image predates 0.10.30.
- Ultralytics keeps its choice in a settings file shared by all its users on the machine. senselab does not write that
  file; it disables the in-process sender when it builds a YOLO estimator.

## MediaPipe 0.10.33 against 1.1.1

Largest difference on Linux x86_64, with the median in parentheses. Each version repeats itself exactly.

| Measure | Video mode | Image mode |
|---|---|---|
| Landmarks, share of the picture size | 7.9e-4 (1.2e-5) | 3.3e-5 |
| Blendshapes | 0.015 (9e-5) | 0.0012 |
| Head translation | 0.04 (0.0012) | not given |

Through `extract_face_geometry` the largest differences were 0.018 in a blendshape, 0.09 degrees in head angle and 0.18
degrees in gaze, with the same faces, tiles and missing values.

## Not covered

- Ultralytics looks up `one.one.one.one` when it is imported, to see whether it is online.
- A user who imports pyannote after senselab, and uses no senselab task that imports it, still has its exporter thread.
- `transformers` 4.57 ignores its variable when a caller passes `use_safetensors=True`; senselab does not pass it.
- Gradio reports only when a Gradio app is built, which senselab's workers do not do.
- A process that inherits `PYANNOTE_METRICS_ENABLED=true` from a parent that imported pyannote without senselab keeps
  it, as if the user had set it.
