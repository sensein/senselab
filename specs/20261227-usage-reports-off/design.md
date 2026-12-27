# Usage reports off by default

Some libraries that senselab runs send usage reports. Until now senselab turned them off only for workers, and only
with `SENSELAB_BLOCK_NETWORK=1`.

## What was sent

| Library | Report | Recipient | Off switch |
|---|---|---|---|
| `pyannote.audio` 4.x | on each pipeline call: audio duration, requested number of speakers, version, pipeline name, session id; also a count of model and pipeline loads | `otel.pyannote.ai` | `PYANNOTE_METRICS_ENABLED=false` |
| `huggingface_hub` | library names and versions in the user agent of Hub requests; `send_telemetry` | Hugging Face | `HF_HUB_DISABLE_TELEMETRY=1` |
| `transformers` | the id of a model without safetensors weights, to a conversion service | Hugging Face | `DISABLE_SAFETENSORS_CONVERSION=true` |
| vLLM | engine and host description | vLLM's usage server | `VLLM_NO_USAGE_STATS=1` |
| Ultralytics | task, model name (`custom` if not one of theirs), device, CPU, version, a hashed machine id | Google Analytics | no variable; `events.enabled = False` |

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
  the same, so senselab sets it to `false`; `set_telemetry_metrics(True)` after the import turns it on again.
- Ultralytics keeps its choice in a settings file shared by all its users on the machine. senselab does not write that
  file; it disables the in-process sender when it builds a YOLO estimator.

## Not covered

- `transformers` 4.57 ignores its variable when a caller passes `use_safetensors=True`; senselab does not pass it.
- Gradio reports only when a Gradio app is built, which senselab's workers do not do.
- A process that inherits `PYANNOTE_METRICS_ENABLED=true` from a parent that imported pyannote without senselab keeps
  it, as if the user had set it.
