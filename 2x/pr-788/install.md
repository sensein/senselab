# Install

senselab 2.x runs on Python 3.11 to 3.15. It has no release on PyPI yet, so install it from the `2.x` branch.

## From source

You need [uv](https://docs.astral.sh/uv/) on your `PATH`, and git.

```bash
git clone https://github.com/sensein/senselab.git
cd senselab
git checkout 2.x
uv sync --locked --extra torch
uv run python docs_site/quickstart.py
```

The last line runs the [quick start](quickstart.html). The `torch` extra installs PyTorch and transformers into your
environment, for the backends that run in your own Python; leave it out if you only need the others.

Once the first 2.x pre-release is published, `pip install --pre "senselab[torch]"` will install it.

## What else is installed, and when

- **Backend environments.** Many backends run in their own environment, built the first time a task needs it, under
  `~/.cache/senselab/venvs`. senselab builds each one with uv from a lock committed in the package, on a Python that
  uv manages; it never uses your system Python. If uv has no Python of the version a lock names, the error tells you
  to run `uv python install <version>`.
- **Video encoding.** `video.standardize` runs ffmpeg in an environment built with [pixi](https://pixi.sh), which
  must be on your `PATH`.
- **The cache root.** Models, stored results and run state live under `~/.cache/senselab/hf`. Set
  `SENSELAB_CACHE` to an absolute path to put them elsewhere. A model is downloaded from the Hugging Face Hub the
  first time it is used, at the commit the catalogue pins.
- **Gated models.** Some models, such as pyannote's diarization and Brouhaha, are gated: accept their terms on the
  Hub, then set `HF_TOKEN` to a token of that account. The Gated column of each task's model table says which.

## Platforms and GPUs

| Platform | Status | Devices |
|---|---|---|
| Linux, x86-64 | Supported. CI runs here. | CPU; NVIDIA GPUs through CUDA |
| macOS, Apple silicon | Partial: backends that declare `mps` use the GPU; others run on CPU | CPU; Apple GPU (`mps`) |
| Windows | Partial: not tested in CI | CPU; NVIDIA GPUs through CUDA where a backend's environment installs |

senselab picks the device for each task from your execution profile: by default the first of `cuda`, `mps` and
`cpu` that the machine has and the backend supports. A backend's environment installs PyTorch from the wheel index
that matches the machine's CUDA version.

The backends below run in an environment of their own or can use a GPU. Every other backend is plain CPU code in
your own Python. GPU memory is listed where a backend declares it.

| Task | Backend | Runs in | Devices | GPU memory |
|---|---|---|---|---|
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `transformers` | this Python | cuda, cpu | - |
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `crisperwhisper` | own env `crisperwhisper` | cuda, mps, cpu | - |
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `qwen-asr` | own env `qwen-asr` | cuda, cpu | - |
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `canary-qwen` | own env `nemo` | cuda, cpu | - |
| [`audio.align`](tasks/audio.align.html) | `qwen-aligner` | own env `qwen-asr` | cuda, cpu | - |
| [`audio.align`](tasks/audio.align.html) | `mms` | this Python | cuda, cpu | - |
| [`audio.align`](tasks/audio.align.html) | `pasketti-phonetic` | this Python | cuda, cpu | - |
| [`audio.diarize`](tasks/audio.diarize.html) | `pyannote` | own env `pyannote` | cuda, mps, cpu | - |
| [`audio.diarize`](tasks/audio.diarize.html) | `sortformer` | own env `nemo` | cuda, cpu | - |
| [`audio.embeddings`](tasks/audio.embeddings.html) | `speechbrain` | own env `speechbrain` | cuda, mps, cpu | - |
| [`audio.embeddings`](tasks/audio.embeddings.html) | `transformers` | this Python | cuda, cpu | - |
| [`audio.classify`](tasks/audio.classify.html) | `transformers` | this Python | cuda, cpu | - |
| [`audio.classify`](tasks/audio.classify.html) | `yamnet` | own env `yamnet` | cpu | - |
| [`audio.enhance`](tasks/audio.enhance.html) | `sepformer` | own env `speechbrain` | cuda, cpu | - |
| [`audio.scene_quality`](tasks/audio.scene_quality.html) | `brouhaha` | own env `brouhaha` | cuda, cpu | - |
| [`text.pii_spans`](tasks/text.pii_spans.html) | `vllm` | server env `vllm-server` | cuda | 42.6 GB |
| [`text.pii_spans`](tasks/text.pii_spans.html) | `transformers` | own env `pii-spans` | cuda | 76.6 GB |
| [`signal.crop`](tasks/signal.crop.html) | `pyav` | own env `av` | cpu | - |
| [`signal.windows`](tasks/signal.windows.html) | `pyav` | own env `av` | cpu | - |
| [`audio.voice_features`](tasks/audio.voice_features.html) | `praat` | own env `praat` | cpu | - |
| [`audio.voice_features`](tasks/audio.voice_features.html) | `opensmile` | own env `opensmile` | cpu | - |
| [`multimodal.demux`](tasks/multimodal.demux.html) | `pyav` | own env `av` | cpu | - |
| [`video.standardize`](tasks/video.standardize.html) | `libx264` | own env `ffmpeg` | cpu | - |
| [`video.standardize`](tasks/video.standardize.html) | `nvenc` | own env `ffmpeg` | cuda | - |
| [`video.embeddings`](tasks/video.embeddings.html) | `transformers` | own env `video-transformers` | cuda, cpu | - |
| [`video.localize_events`](tasks/video.localize_events.html) | `vllm` | own env `vllm-video` | cuda | - |

## Licences

Each backend environment and each model has a licence record; the task pages list them. Some are for
non-commercial use only, for example openSMILE in `audio.voice_features`. See [Concepts](concepts.html#licences).
