# What senselab sends and downloads

senselab turns off every report we know of about you, your recordings or your use of it. It uses the network to
download what a call needs. Your recordings and results stay on the computers you run it on.

## What is downloaded, and when

| What | From | When |
|---|---|---|
| The packages of a backend's environment, and its Python | PyPI, the PyTorch wheel index, GitHub or conda-forge | The first time a task needs that environment |
| The files of a model | The Hugging Face Hub, or the site the model's page names | The first time the model is used |
| The commit of a model you named by branch or tag | The Hugging Face Hub | Once per run, when it is not in your cache |

**What these sites see** besides your network address and what you download. The rows for uv, pixi and the Hub were
measured: the requests of uv 0.11, pixi 0.49 and huggingface_hub 2.4 were sent to a server of our own from a Mac, and
read there. Other versions and systems may differ. The last row was read in the code.

| Program | Sites | What it says about you and your computer |
|---|---|---|
| uv | PyPI, the PyTorch index, GitHub | Its version and the command; the version of Python; the name and version of the operating system and its kernel; on Linux, the C library; the type of processor; whether it runs in a continuous integration service. It has fields for the versions of OpenSSL, setuptools and Rust, which were empty |
| pixi | conda-forge | Its version |
| huggingface_hub, transformers | The Hugging Face Hub | The versions of both, of Python and of PyTorch; a random number for each request, and one for each process; your token, if you have set one, so the Hub knows your account |
| senselab, for the audio encoder of MaAI | `dl.fbaipublicfiles.com` | The version of its HTTP library; a random number for each request |

**The name of a model reaches the Hub, also when the model is private.** If a name must stay secret, do not load that
model from the Hub.

Some backends also ask the Hub whether a file they already have is complete. With `network: offline` in the
[execution profile](concepts.html), nothing is downloaded, and a run or call that lacks something is refused at its start.

## Run without internet, as on many clusters

Computers that run the jobs of a cluster often have no internet access. Fetch what a plan needs once, on a computer that
has access and sees the same disk, such as a login node or a node for downloads:

1. Set `network: offline` in your execution profile. senselab cannot tell by itself that the computers of the jobs are cut
   off.
2. Plan as usual. `sl.plan` warns when a model or environment is missing.
3. Fetch it with `sl.fetch(plan)`, or with the command at the end of the warning.
4. Run, now or later. Nothing is downloaded any more.

```python
from pathlib import Path

import senselab as sl
from senselab_core.runtime.profiles import ExecutionProfile

sl.use(execution=ExecutionProfile.load("laptop", {"network": "offline"}))  # or the path of your own profile
dataset = sl.Dataset.layout(Path("study"))
plan = sl.plan(sl.audio.SpeechToText(), dataset)
print(sl.fetch(plan))  # downloads although the profile is offline
results = sl.run(sl.audio.SpeechToText(), dataset)
```

The command needs neither your recordings nor the plan. It holds the names of tasks, backends and models only, so you can
paste it elsewhere:

```bash
senselab fetch audio.speech_to_text/transformers:cuda=openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --profile YOUR_PROFILE.yaml
```

- **A second fetch does nothing** and asks no site. One that was cut off goes on where it stopped.
- **`sl.fetch(plan)` needs no file for the profile**, so use it when you changed the profile in Python.
- **Licenses come first.** What your run config does not accept is not fetched; the command takes `--accept NAME`.
- **Files.** A model is its whole repository at the commit, less the files known not to be read. `facebook/mms-1b-all`
  comes with the files of all its languages. Your own offline `snapshot_download` of a model with files left out fails, as
  it asks for all of them; name the files you need with `allow_patterns`.
- **A cache shared by a group.** When the folder of the Hub cache gives its group rights, new files and folders get the
  same ones. Files that were there are left as they are.
- **Environments cannot be moved.** They work only in the folder they were built in, so fetch where the cluster sees them
  under the same path.
- **A model you named by a branch or tag** needs the Hub to find its commit. Name it by its commit in an offline plan. The
  command takes a branch and prints the commit.
- **A result in the result store** needs no model, so a run that computes nothing new is not refused for a missing model.
  On Slurm this cannot be told before the jobs start, and the model is needed.
- **Limit:** a model that a run downloaded earlier, without `fetch`, counts as there when its folder holds files and shows
  no download that was cut off. A warning names the files that may be missing. If one is needed, the job fails when the model
  is loaded.

## How reports are turned off

Some libraries senselab uses report how they are used unless told not to. senselab turns off every usage report we
know of, in each process it starts to run a model, on your computer or on a cluster, online or offline.
**These settings always win:** if you set one of the variables below to another value, senselab's value is used.

| Library | What it would send | Variable |
|---|---|---|
| Hugging Face Hub client and its downloader | Library versions, the name of an AI agent running it, speed of downloads | `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` |
| vLLM | The computer's hardware, the model's type and some settings, then a sign every 10 minutes that it runs | `VLLM_NO_USAGE_STATS=1` |
| pyannote.audio 4 | The length of each recording, the numbers of speakers asked for, the pipeline's name | `PYANNOTE_METRICS_ENABLED=false` |
| wandb, which NeMo brings | Its own errors | `WANDB_ERROR_REPORTING=false` |
| pydra | A question to its makers' server whether a newer version exists, with its own version | `NO_ET=1` |
| Libraries that use OpenTelemetry | Figures about their own work | `OTEL_SDK_DISABLED=true` |
| transformers | The name of a model that has no `safetensors` file, to a service that converts it | `DISABLE_SAFETENSORS_CONVERSION=true` |

`OTEL_SDK_DISABLED` also turns off OpenTelemetry tracing of your own inside the workers, not in your own Python process.

In that process senselab runs no model and sets none of these. It never asks pydra to look for a newer version.

MediaPipe has no such setting, so senselab uses a release from before its reports were added.

Development versions of senselab 2.x from before this page did not set these variables, so these reports could go out.
That includes the name of a model, which may matter if you used a private one.

## How this is checked

A check runs each backend, at the versions senselab installs, on a computer cut off from the network, and records every
attempt to reach another computer. Offline, a backend must answer and then stay loaded for 130 seconds, and try none.
Online, it may try only the Hub. The check runs on a cluster when we start it, not on every change.

It covers one short item for each backend, with its default settings and the first of its models. It does not cover what
runs only on request, such as the aligner that Qwen's speech recognition loads for the times of words.

It last ran on December 27, 2026, on Linux, on CPUs and NVIDIA GPUs: 111 runs, some backends on both. Offline, none tried
to reach another computer. Online, 95 tried none and 16 tried only the Hub. Four of these 16, the backends that start a
vLLM server, stopped there.

The `pyfeat` backend on a CPU did not start in that run. It was repaired and run alone the same day, and tried to reach
nothing. The `glimmer` backend of `video.localize_events` was added later and run alone the same day: offline it tried to
reach nothing, and online only the Hub. It is not in these numbers.

## Limits

- This is a check of the libraries as they are now. senselab does not block the network, so a worker could reach it.
- A report first sent more than 130 seconds after a backend's answer would not show in the check.
- The online check ends with the answer; it does not wait the 130 seconds.
- A report that a library sends only after another request succeeds would not show in the online check, because no
  request succeeds there. The backends that start a vLLM server stop at that request. For this we rely on the offline
  check and on reading the libraries' code.
- We searched the code of the libraries for reports, but not all of it. Not read: PyTorch, TensorFlow, the NVIDIA
  libraries, `opencv-contrib-python`, a few packages that come only as source code, and most of vLLM.
- Code of your own, and other libraries you use in the same Python, are not covered.
