# Install

senselab 2.x runs on Python 3.11 to 3.15. `pip install senselab` gives 1.x. Install a test build, or work from source.

To stay on 1.x with its pre-releases, ask for `senselab~=1.4.0a4`, or add `<2`. Without a limit, `senselab>=1.4.0a4` and
`--pre` also take a test build of 2.x.

## A test build

**A test build is for trying senselab, not for a study.** The API, above all that of pipelines, will still change before the
first release, and stored results may be computed again.

You need [uv](https://docs.astral.sh/uv/) on your `PATH`, also later: senselab builds the environments of its tools with
it. Then, in a new folder outside any checkout of senselab:

```bash
uv venv --python 3.13
uv pip install "senselab>=2.0.0.dev0"
```

This takes the newest test build from PyPI, `2.0.0.devN`, where N goes up by one with each upload. If it finds no such
version, the first one is not up yet: use the wheels below.

### From wheels

A test build is three wheels, `senselab`, `senselab-core` and `senselab-worker`, that need each other at the same
version. For a build that is not on PyPI, get them into a folder `senselab-test/dist`,
outside any checkout of senselab, in one of two ways:

- **Download them** from a finished
  [run of 2x-publish](https://github.com/sensein/senselab/actions/workflows/2x-publish.yaml), the newest for the newest
  state. The file `senselab-dist-<commit>` is at the foot of its page. Take no file from a run of another workflow: those
  of pull requests hold code that nobody has reviewed. You must be signed in to GitHub, and GitHub deletes the file
  after 90 days.
- **Build them** in a checkout of the branch `2x/phase-4`:
  `uv build --all-packages --out-dir ../senselab-test/dist`.

Then install all three:

```bash
cd senselab-test
uv venv --python 3.13
uv pip install dist/*.whl
```

### Try it

For the tools that run PyTorch in your own Python, write `"senselab[torch]>=2.0.0.dev0"`, or add `"senselab[torch]"` after
the wheels. Save the script of the [quick start](quickstart.html) (`docs_site/quickstart.py` in the repository) as
`quickstart.py` and run it; it needs no model. The second line prints the version, which belongs in every report of a problem:

```bash
.venv/bin/python quickstart.py
.venv/bin/python -c "from importlib.metadata import version; print(version('senselab'))"
```

A version such as `2.0.0.dev3` is a test build from PyPI, and `2.0.0.dev3+5.g0123abcde` is a build of the commit
`0123abcde`, five after it.

## From source

You need [uv](https://docs.astral.sh/uv/) on your `PATH`, and git.

```bash
git clone https://github.com/sensein/senselab.git
cd senselab
git checkout 2x/phase-4   # the newest state; the tag v2.0.0.devN is the test build of that version
uv sync --locked --extra torch
uv run python docs_site/quickstart.py
```

The last line runs the [quick start](quickstart.html). The `torch` extra installs PyTorch and transformers into your
environment, for the backends that run in your own Python; leave it out if you only need the others.

## What else is installed, and when

- **Backend environments.** Many backends run in their own environment, built the first time a task needs it, under
  `~/.cache/senselab/venvs`. senselab builds each one with uv from a lock committed in the package, on a Python that
  uv manages; it never uses your system Python. If uv has no Python of the version a lock names, the error tells you
  to run `uv python install <version>`.
- **Old environments are not removed.** An update of senselab that changes a tool's environment builds a new one
  beside the old, and so does each computer that shares the directory and cannot use the ones already there. One with
  PyTorch takes gigabytes, so together they can take many. Each is a directory, `<name>-<id>`, with a file
  `<name>-<id>.json` beside it, in `~/.cache/senselab/venvs` and `~/.cache/senselab/servers`, or where your profile's
  `env_roots` says. A directory without that file is a build that was stopped or is still going on. While no senselab
  run is going, on any computer that shares the directory, you can delete one with its file, or all of them: what is
  needed is built again, which takes the network.
- **Local and cluster runs need directories of their own.** On a cluster, senselab cannot try an environment on the
  node that will use it, so it takes the newest. If a local run built that one for its own computer, the nodes may not
  be able to run it. Give the two profiles different `env_roots`; senselab warns when it has to choose.
- **Video encoding.** `video.standardize` runs ffmpeg in an environment built with [pixi](https://pixi.sh), which
  must be on your `PATH`.
- **The cache root.** Models, stored results and run state live under `~/.cache/senselab/hf`. Set
  `SENSELAB_CACHE` to an absolute path to put them elsewhere. A model is downloaded from the Hugging Face Hub the
  first time it is used, at the commit the catalog pins. For computers without internet access, such as the nodes of
  many clusters, [fetch models and environments ahead](network.html#run-without-internet-as-on-many-clusters).
- **Gated models.** Some models, such as pyannote's diarization and Brouhaha, are gated: accept their terms on the
  Hub, then set `HF_TOKEN` to a token of that account. The default model of `audio.diarize` needs no sign-up. The
  Sign-up column of each task's model table says which.

## Platforms and GPUs

| Platform | Status | Devices |
|---|---|---|
| Linux, x86-64 | Supported. CI runs here. | CPU; NVIDIA GPUs through CUDA |
| macOS, Apple silicon | Partial: backends that declare `mps` use the GPU; others run on CPU | CPU; Apple GPU (`mps`) |
| Windows | Not tested for the first release. senselab does not start natively; use [WSL 2](https://learn.microsoft.com/windows/wsl/install), which is Linux and not tested by us either | As WSL 2 gives them |

senselab picks the device for each task from your execution profile: by default the first of `cuda`, `mps` and
`cpu` that the machine has and the backend supports. A backend's environment installs PyTorch from the wheel index
that matches the machine's CUDA version.

The backends below run in an environment of their own or can use a GPU. Every other backend is plain CPU code in
your own Python. GPU memory is listed where a backend declares it.

<!-- generated: backends -->

## Licenses

Each backend environment and each model has a license record; the task pages list them. Some are for
non-commercial use only, for example openSMILE in `audio.voice_features`. A run refuses these until
you allow them. See [Concepts](concepts.html#licenses).
