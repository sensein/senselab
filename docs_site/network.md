# What senselab sends and downloads

senselab sends no reports about you, your recordings or your use of it. It uses the network to download what a call
needs. Your recordings and results stay on the computers you run it on.

## What is downloaded, and when

| What | From | When |
|---|---|---|
| The packages of a backend's environment, and its Python | PyPI, the PyTorch wheel index, GitHub or conda-forge | The first time a task needs that environment |
| The files of a model | The Hugging Face Hub, or the site the model's page names | The first time the model is used |
| The commit of a model you named by branch or tag | The Hugging Face Hub | Once per run, when it is not in your cache |

Some backends also ask the Hub whether a file they already have is complete. With `network: offline` in the
[execution profile](concepts.html), nothing is downloaded, and a call that needs a download fails.

## How reports are turned off

Some libraries senselab uses report how they are used unless told not to. senselab turns off every usage report we
know of, in each process it starts, on your computer or on a cluster, online or offline.
**These settings always win:** if you set one of the variables below to another value, senselab's value is used.

| Library | What it would send | Variable |
|---|---|---|
| Hugging Face Hub client and its downloader | Library versions, the name of an AI agent running it, speed of downloads | `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` |
| vLLM | The computer's hardware, the model's type and some settings, then a sign every 10 minutes that it runs | `VLLM_NO_USAGE_STATS=1` |
| pyannote.audio 4 | The length of each recording, the numbers of speakers asked for, the pipeline's name | `PYANNOTE_METRICS_ENABLED=false`, `OTEL_SDK_DISABLED=true` |
| transformers | The name of a model that has no `safetensors` file, to a service that converts it | `DISABLE_SAFETENSORS_CONVERSION=true` |

MediaPipe has no such setting, so senselab uses a release from before its reports were added.

Development versions of senselab 2.x from before this page did not set these variables, so these reports could go out.
That includes the name of a model, which may matter if you used a private one.

## How this is checked

Each backend, at the versions senselab installs, was run on a computer cut off from the network while every attempt to
reach another computer was recorded. Offline, it was watched for 130 seconds after its answer and tried none; online,
it tried only the Hub. The check runs on a cluster, not on every change.

## Limits

- This is a check of the libraries as they are now. senselab does not block the network, so a worker could reach it.
- A report first sent more than 130 seconds after a backend's answer would not show in the check.
- A report that a library sends only after another request succeeds would not show in the online check, because no
  request succeeds there; some backends stop at that request. For this we rely on the offline check and on reading the libraries' code.
- The sites you download from see your network address, what you download, and the version of the program that asks.
  With a token set, the Hub knows your account.
- Code of your own, and other libraries you use in the same Python, are not covered.
