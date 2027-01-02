# senselab 2.x

senselab processes behavioural data, primarily voice and speech, through reproducible pipelines.
In 2.x a user or an agent declares what to compute, a planner turns that into an inspectable plan for
a site and its hardware, and an executor runs it. Every task records provenance and caches its
results the same way, with models pinned to commits and backends run in locked, isolated
environments.

## How senselab is built

### The idea

Everything you run is a function, `y = f(x)`: named, typed inputs in, named, typed outputs out, each one value or
many. A tool is such a function, and so is a pipeline. A tool may wrap one model, a few lines of code or a whole
pipeline someone else made; a pipeline is a function made of other functions, and can be a step in another one. pydra
has these ideas already (tasks, workflows, splitting and combining), and senselab builds on them.

| Part | What it is |
|---|---|
| Data types | The `x` and `y`: recordings, videos, text, intervals, embeddings, with their time and identity |
| Functions | Tools and pipelines, all declared and traced the same way; a pipeline is cached step by step |
| Engine | What runs them: pydra for the graph, caching and running; senselab adds model environments, licenses and provenance |

What holds for every function:

- It does what it says. What a wrapped tool decides inside is its own; senselab says so and adds no choices of its own
  without saying so.
- It may have defaults and rules. They are written down, and you can change senselab's own.
- It holds nothing specific to one study. A project lives outside senselab and can bring its own functions.

The engine is not to interpret the data or repeat what pydra does.

### Components

| Component | Its job | Where |
|---|---|---|
| Data types | `Audio`, `Video`, `Intervals`, transcripts, embeddings and others, and how tools and graphs are declared | `packages/senselab-core/src/senselab_core/kernel/` |
| Tools | Sound, video, text, signals, labels, metrics, and taking the sound out of a video | `packages/senselab/src/senselab/<area>/tasks/` |
| Backends | The model or library behind a tool; a tool can have several | beside each tool |
| Pipelines | Functions made of tools and other pipelines | `packages/senselab/src/senselab/pipelines/` |
| Evaluation | Compare tools on your own recordings, and check that they run | `packages/senselab/src/senselab/evaluation/` |
| Model list | Which models, each at a fixed commit and with the short name of `sl.<tool>.models` | `packages/senselab/src/senselab/data/catalogue.yaml` |
| Environments | One locked environment per group of backends | `packages/senselab/src/senselab/data/env_locks/` |
| Datasets, licenses, results, provenance | What is known of each recording, who may use a model, what came out and from what | `packages/senselab-core/src/senselab_core/runtime/` |
| Runner | Connects senselab to pydra, on a computer or a cluster | `packages/senselab-core/src/senselab_core/runtime/execution/` |
| pydra | Graph, caching, scheduling | `packages/senselab-core/src/senselab_core/vendor/pydra/` |
| Worker | The small program inside an environment that runs the model | `packages/senselab-worker/` |

### Not there yet

- Tools are still to be checked for choices senselab added (#1116).
- A tool can be called directly on a value; a packaged pipeline is run over a dataset or used in another pipeline. A
  pipeline written as a function (`sl.pipeline`) can be called on one too; it is a draft, and may change (#1117).
- `voice_activity` refuses recordings that are not mono at 16 kHz; it is to convert them itself (#1117).
- Pipelines do not list their rules and defaults in one place yet (#1117).
- Some defaults and rules cannot be changed yet, and some are written only in the code (#922, #923).
- pydra does not record which result an input came from; senselab does this itself for now (#1119).
- The runner still checks, reads and fingerprints recordings before a run, which belongs to the tools or to pydra.

## Status

2.x has no release yet. To try it on your own recordings, install a test build:
[how to get and install one](docs_site/install.md#a-test-build). It runs on Linux and macOS; Windows is not tested for
the first release: use WSL 2 there.

- Phase 1 delivered `senselab-worker`, the subprocess worker runtime (standard library and numpy), and
  `senselab-core`, the kernel (values, identity, formats) and the runtime (result store, data fetch, locks,
  provenance, worker client).
- Phase 2 adds `senselab`, the public package: declared tasks and backends (today `audio.speech_to_text`,
  `audio.diarize`, `audio.embeddings`, `text.pii_spans`, `signal.resample` and `metrics.*`), a catalogue of models
  pinned by commit, the benchmark harness and its smoke suite. A backend is a code path; a model is a catalogue entry.
- Phase 3 adds plans and executors: `senselab.plan` turns a task and a dataset into a plan with one hash under every
  execution profile, `Plan.explain` shows where each node runs, `Plan.run` starts a run, and `senselab.resume`
  continues one. A run's jobs run on pydra's warm worker pool: workers started locally or one Slurm job each load a
  backend's model once and run job after job, and results go to a pydra `PortableStore` under senselab's identity.
- Phase 4 namespaces every task and its generated API (`sl.audio.speech_to_text`, `sl.signal.resample`,
  `sl.metrics.wer`, ...); `signal.resample` is version 3 (torchaudio's `kaiser_best`
  kernel summed in float64), its output the same series type with float32 samples. A bare name is refused naming its
  replacement. A backend may declare the param values it supports, checked at plan time. A `map` over a task's list
  output runs one job per element, each keyed by the element's own content, so equal elements run once. A dataset
  profile (`dataset-profile@1.0`) holds a dataset's entities, sidecar mapping, views, fitted values (which may nest)
  and artifacts; a task reads one only as a declared slice, whose path may take a `{param}` from the node, and which
  keys only that task's jobs. A node reading an unfitted value is absent at plan time.
  `scripts/check_dataset_coupling.py` keeps dataset facts out of task, backend and pipeline code. A dataset is a BIDS-like
  layout tree read as a profile declares (not a BIDS validator) (every audio file is a record or counted in `ignored` with a reason; `derivatives/`
  are annotation layers), or records from rows, a mapping, a frame or Hugging Face rows; `groups(by)` is closed
  under an entity. `Audio` is linear samples in units of full scale; an envelope is a `RegularRecording`, a series that
  is no sound. `Accelerometry` is a recording of one regular group of one or three `accel` channels in g or m/s^2;
  CSV and Parquet files open as series (`open_series`), regular ones stamped and read lazily, timed ones held with
  their timestamps. `audio.classify` scores each window of a recording against a model's labels (AST and emotion
  models on the host, YAMNet in its own TensorFlow env), and `labels.membership` keeps the top labels of each
  window, or of each span of text scores; changing `top_k` never reruns the model. `audio.vocal_affect` scores the valence,
  arousal, and dominance heard in a voice, window by window, in the whole recording or in spans you give. `text.classify` scores a text against a model's labels
  (sentiment and English emotion models on the host), in overlapping windows when it is longer than the model takes, and
  `text.decide` gives the probability of each answer to typed questions about a text (Clef, in its own env),
  `text.judge_masking` lists the names, dates, and numbers that a masking left in a text (Gemma 4), and
  `text.valence` reduces sentiment scores to one signed number per span, and `text.embeddings` gives a vector for each
  text, in the space of the model that produced it.
  `text.pii_patterns` marks private details of a fixed form, such as e-mail addresses, with no model; it finds no names.
  `audio.speech_probability` gives the
  probability of speech in each 32 ms of a recording (Silero VAD, on the CPU). `audio.enhance` returns speech with its noise suppressed in the
  input's rate, length and clock (FRCRN, in the ClearVoice env, or SepFormer, in the SpeechBrain env), with the
  residual when asked, and `audio.separate` gives the two voices of overlapping speech as two channels of one
  audio (MossFormer2_SS_16K, in the ClearVoice env); `audio.scene_quality` gives a row per model
  frame with voice activity, SNR and C50 (Brouhaha, in its own env). `audio.describe` describes a recording in words,
  from a prompt (Qwen3-Omni in the vLLM env, on an NVIDIA GPU, or Audio Flamingo 3 on the host, refused until you allow
  its non-commercial license); the text is written by a language model and may be wrong. `Video` is a container file read lazily, stamped
  and identified by its content, with the metadata of its streams and no decoded frame; `multimodal.demux` takes its
  audio on the video's clock (PyAV, in its own env). `video.track_people` finds the people in a video and follows each
  one, with a number and a box in each frame (SAM 3, in the env of the video encoders, on an NVIDIA GPU, refused until you allow its license). `audio.speaker_enrollment` pools the embeddings of one speaker's recordings into one unit enrollment vector
  (called on a list of them, mapped over a dataset of one list per person, or run over a participant key in a
  pipeline), `audio.speaker_similarity` scores two embeddings by cosine, and `audio.embedding_mean` and
  `audio.embedding_centre` centre them; all run on the host and rerun no model.
  `audio.word_consensus` makes one transcript of several recognizers' and says for each word how many read it and how
  far apart they place it, by an alignment on the host.
  `metrics.expected_words` compares a transcript with an expected text, such as a reading passage: which words were
  said as expected, replaced, left out, or added, and when.
  `signal.group_embeddings` sorts embeddings into groups, such as one per person, and says which are unsure. For a
  dialogue of two, `signal.mask_by_label`
  gives each speaker a channel by masking the mix with their turns (any number of speakers), `audio.backchannels` finds the short units said inside
  the other's turn, `audio.turn_taking` projects who will speak in every 100 ms frame (MaAI, in its own env), and
  `audio.turn_taking_events` reads the shifts, pauses and backchannel opportunities off it. `text.turns` divides a transcript of timed words into the turns,
  inter-pausal units and backchannels of its speakers; `text.dialogue_acts` (rules on the host, or a served language
  model), `text.disfluencies` and `text.turn_markers` measure those turns, `labels.floor_transfers` and
  `labels.overlaps` their timing, and `labels.entrainment` how measurements of them move together. `text.syntax`
  measures the words, parts of speech, clauses and word variety of a text, or of each turn, with spaCy (or Stanza) in its own
  env.
  `labels.check_rules` applies written rules to measures and answers yes or no, with a row of evidence for each rule. Four pipelines
  are packaged: `voice_activity`, `speech_pii`, `localize_events` and `sweep_events`; the pipelines of 1.x are not ported yet.
- The docs site is organized by the questions a recording answers. Install notes, a quick start that CI runs
  (`docs_site/quickstart.py`), concepts and the 1.x mapping (`docs_site/from_1x.yaml`) are in `docs_site/`; a
  page per question and per task, the pipelines, `tasks.json`, `llms.txt` and `llms-full.txt` are generated from
  the declarations, the catalogue and `senselab._api.information` (what each output measures, its units and time
  resolution, research use, limits and backend choice); then the API and developer references.
  `scripts/build_docs.py <dir>` builds it with Zensical, in the look of `docs_style/` (needs the `docs` group), and
  fails on a broken link or a page that loads something from another host (`scripts/docs_check.py`).
- `scripts/release_gate.py dist --build --dev` builds the wheel and sdist of each of the three distributions and checks
  them: one version, exact pins, the tracked files and no other, and that each installs. The version is that of the last
  `v2.*` tag (`hatch_version.py`). CI also installs the wheels outside the checkout and runs them (`2x-build.yaml`).
- `2x-publish.yaml` uploads a merge into `2x/phase-4` that changed the packages to PyPI, once the tests and the install check
  of that commit have passed: as `2.0.0.dev1`, `2.0.0.dev2`, and so on, with a tag of that name on the commit. Nobody
  approves it, so whoever can merge there can publish. The label `skip-release` on the pull request, set before the
  merge, keeps the change off PyPI until the next merge without the label, even one that changes only documents.
  One merge is tested and uploaded at a time, and a newer merge replaces one that waits: the newest is always tested, and
  its upload holds the changes of those it replaced. All of this is off until the repository variable `PUBLISH_TEST_BUILDS` is `true`.
- senselab turns off every usage report of the libraries it runs that we know of; `docs_site/network.md` says which, what is
  downloaded and when, and how this is checked.
- `senselab.evaluation` judges predictions made anywhere. `Table.of` names the columns of a data frame, a mapping or a
  list of rows; `classification_report` scores them beside chance (balanced accuracy, macro-F1, MCC, AUROC, PR-AUC,
  recall per label) with notes on how to read them, and refuses a table whose own split has a person on two sides, or
  ids on two sides that differ only in case, spacing or idle zeros (`01`, `1.0`). Each metric has an
  interval over people, and `compare_classifiers` gives the difference between two models on the same rows with its
  interval and p-value. With one row per person, `delong` compares two AUROCs by DeLong's method. `holm` adjusts the
  p-values of one family.
- `sl.evaluation.detection_report` scores the detected events of a whole dataset against the true ones: mean average
  precision, matches by overlap and by time, which recordings each label is found in and how often, and which labels
  are confused. Beside each score is what shuffled detections and whole recordings get. It has no confidence intervals yet.
- `sl.evaluation.compare` runs several tools on your own recordings (packaged tasks, Python functions, or
  outputs you already have), scores them by a `metrics.*` task or a function, and reports each tool's value with an
  interval over people, the differences between tools, the recordings they disagree on, and every failure.
- `sl.evaluation.check_robustness` runs tools on generated recordings of many kinds (noise, echo, clipping, silence,
  rates, channels, formats; frame sizes, uneven rates, no sound) or on your own, and says where each ran, refused,
  failed or did not end, and whether a second run gave the same. It does not measure accuracy.
- Environments are built with uv-managed Python interpreters only.
- 1.x is developed on the `alpha` branch and released on PyPI as `senselab` 1.x. On this branch
  `src/` is the frozen 1.x source pool that use cases are ported from, one at a time; triage's
  tasks and pipelines port like any other use case, and its decision layer is superseded by the
  flywheel.

## Development

The repository is a uv workspace; the packages are under `packages/`. The interpreter is pinned in
`.python-version`.

```bash
git clone https://github.com/sensein/senselab.git
cd senselab
git checkout 2x/phase-4
uv sync --locked --all-extras --group dev --group test --group benchmarks   # uv sync removes what it is not told to keep: pass the full set
uv run pre-commit install
```

Run the tests of the package you changed, serially:

```bash
uv run pytest packages/senselab-core/tests/runtime -q
uv run pytest packages/senselab-worker/tests -q
```

Each test carries one tier marker (`logic`, `contract`, `limits`, `usecase`, `env`); select tiers
with `-m`, for example `-m "not network"`. Do not use `pytest -n auto`.

Lint with `uv run lint-imports` and `uv run pre-commit run --all-files`.

## Design and documentation

- Working state: [`specs/20261030-140022-senselab-2x-api/STATE.md`](specs/20261030-140022-senselab-2x-api/STATE.md)
- Principles: [`principles.md`](specs/20261030-140022-senselab-2x-api/principles.md)
- Decisions: [the ADR index](specs/20261030-140022-senselab-2x-api/adr/ADR-000-index.md)
- Docs of 2.x, a draft that follows each merge: <https://sensein.group/senselab/2x/dev/>
- Docs of a pull request: `https://sensein.group/senselab/2x/pr-<N>/`

## License

Apache License 2.0; see [`LICENSE.md`](LICENSE.md).
