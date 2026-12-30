# DRAFT: a pipeline written as a function

A **draft** of another way to write a pipeline: as a Python function (#1124, #1117), beside today's `sl.Pipeline`, which does not change. Whether senselab takes it is decided after real pipelines were written with it. It is called as a tool is: `clips("talk.wav").placed`, `clips.map(data)`, `clips.with_params(model=m)`.

Two points of #1117: a function can be called directly on a value, which a packaged pipeline cannot. `sl.describe(speech_pii)` gives a function's inputs, settings with their defaults, outputs, and steps; `sl.describe("speech_pii")`, by name, does not work yet and would follow when the packaged pipelines move, but the rules a pipeline applies still need a place where they are stated.

## The five pipelines, as they run

The files in `pipelines/draft/` have more settings and docstrings, and give the same results.

```python
import senselab as sl
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio

WHISPER = "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
QWEN = "Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5"
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
MASK = {"pad_s": 0.3, "fill": "silence", "expand_to_neighbors": True, "mask_doubtful_times": True}

@sl.pipeline
def voice_activity(audio: Audio, *, model: str | None = None):       # today's; same results
    mono = sl.signal.channels(audio, op="mean")
    ready = sl.signal.resample(mono.channels, target_rate=16_000)
    turns = sl.audio.diarize(ready.series, model=model)
    return {"voice": sl.signal.spans([turns.turns], op="union", label="voice").spans}

@sl.pipeline
def speech_pii(video: Video, *, language: str | None = None):        # today's; same results
    sound = sl.multimodal.demux(video)
    mono = sl.signal.channels(sound.audio, op="mean")
    ready = sl.signal.resample(mono.channels, target_rate=16_000)
    heard = sl.audio.speech_to_text(ready.series, language=language, timestamps="segment")
    placed = sl.audio.align(ready.series, heard.transcript, model=ALIGNER, language=language)
    found = sl.text.pii_spans(placed.transcript)
    named = sl.audio.redact(sound.audio, found.spans, placed.transcript, **MASK)
    turns = sl.audio.Diarize(backend_params={"pyannote": {"exclusive": False}})(audio=ready.series)
    listed = sl.audio.unwritten_speech(turns.turns, placed.transcript, margin_s=0.3)
    spans = [named.masked, listed.gaps, listed.overlaps]     # speech not written, and several at once
    masked = sl.audio.mask_spans(sound.audio, spans, pad_s=0.0, fill="silence")
    return {"audio": masked.audio, "masked": masked.masked, "spans": found.spans, "transcript": placed.transcript,
            "gaps": listed.gaps, "overlaps": listed.overlaps}

@sl.pipeline
def masked_activity(video: Video, *, model: str | None = None):      # the two above, as steps
    found = speech_pii(video)
    return {"audio": found.audio, "masked": found.masked, "voice": voice_activity(found.audio, model=model).voice}

@sl.pipeline
def clips(audio: Audio, *, model: str | None = None):                # a tool on each turn
    turns = sl.audio.diarize(audio, model=model)
    cut = sl.signal.crop(audio, turns.turns)
    heard = sl.audio.diarize(sl.each(cut.clips), model=model)
    return {"placed": sl.signal.place(sl.gather(heard.turns), cut.extents).placed}

@sl.pipeline
def mask_all(audio: Audio, *, recognizers: tuple[str, ...] = (WHISPER, QWEN)):   # mask what any of them finds
    masks = []
    for model in recognizers:
        heard = sl.audio.speech_to_text(audio, model=model, timestamps="segment")
        found = sl.text.pii_spans(heard.transcript)
        masks.append(sl.audio.redact(audio, found.spans, heard.transcript, **MASK).masked)
    return {"masked": sl.signal.spans(masks, op="union").spans}
```

A step may leave out an input that a tool can do without. An input of a pipeline typed `T | None`, which may default to
None, can be given None or be missing from a record; a step that needs it is refused. Every other input is required.

## What is awkward, and why

- **A step's output has no value while the function runs**, since the function runs once, before any recording is read. `if`, `len`, and a loop over an output are refused; the message names `sl.route(gate, then=...)` and `sl.each(x)`. A loop over a setting, as in `mask_all`, works.
- **`each` needs a `gather`.** Without it, nothing says where the items are joined.
- **Only the class form can name a step**, `sl.signal.Channels(op="mean").named("mono")`, because a name in the short form would be one more argument of every tool. The files in the repository use it to match today's step names.
- **Some shapes are refused with a message:** an output that is directly an input's or a route's, `each` in `each`, `each` over an input that is a list, and a route in a route. Today's graph or runner has no form for them. There is no loop.
- **A model needs its commit**, as `WHISPER` above, in tools and pipelines alike. *I recommend* that a plain name from the catalogue is accepted and the exact version stored. It takes one lookup of the catalogue where a tool reads `model=`; today's `speech_pii` already has such a lookup. Keys and lineage keep the full version, so stored results stay valid. The cost: the same code uses a newer version when a new senselab changes its catalogue. A name outside the catalogue would still need its commit.
- **There is no public way to ask for a tool's sampling rate.** The page writes 16,000 Hz; the files read it from senselab's own catalogue.
- **Steps on each item cannot be joined again:** where `m` is one clip of an `each`, `crop(m, diarize(m).turns)` is refused, because it reads two steps for each item.
- **Lineage stops at the pipeline.** A value that an earlier call gave, handed to a pipeline, or one a pipeline gave, handed to a tool, is "a value given to the call; no earlier result is known for it". Between tools, the lineage goes on.
- **A step whose output nobody uses still runs**, and costs its time.
- **A function cannot say how to run without a step.** The packaged `speech_pii` passes `without=` to `sl.Pipeline`, so a user who may not download the diarizer is told how to set `mask_unwritten` to `"none"`. A run of the function is refused without that advice.
- **A function does not read the run config.** As with a pipeline built before `sl.use`, a run whose config gives it other settings is refused: give them with `with_params`. Today's `build()` reads them from the config.
- **A wrong model given to `with_params`** is refused when the pipeline is called, but by a tool at once, because only the function knows which step takes the setting.

## Three choices, with a recommendation

1. **What runs:** senselab's graph, read off the function (as built), or the function's own pydra workflow. *Keep the graph.* `resume`, `explain`, licenses, and stored results work through it, and a second path would repeat them.
2. **One `Result` for tools and pipelines** (as built): `origins["voice"]` has the step, entry, context, and placement of an output; `result.entry` works when one step gave all outputs, and otherwise the error names `origins`. *Keep it.*
3. **Output names:** `result.voice` means that an output cannot be named `store`, `entry`, or another name a result has. *Keep it.* The cost is that a field added to `Result` later takes a name from authors.
