"""What the `signal.*` tasks give you: preparing, cutting, timing and summarizing series of any modality."""

from senselab._api.information.types import CODE_EXAMPLES, About, Output

_NS = "`start_ns`/`end_ns`, integer nanoseconds on the input's clock"
_NO_MODEL = {"numpy": "The only backend: plain signal processing, no model."}
_PYAV = "Cuts a video without re-encoding it, in its own PyAV environment."
_TRACK = "The sound itself is refused: give its level, from `signal.envelope`."
_SERIES = "The series' own units, as the input."
_BY_ID = (
    'In a pipeline over the records of each person (`over="person"`), the inputs are in the order of the record ids '
    "sorted as text, not in that of the dataset: `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to "
    'have them in the order of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]` '
    "is the record at a position of that person's list."
)
"""How the tasks that go by the position of an input count the records of a group."""

_ONE_START = (
    "The first samples are taken as one instant. Inputs whose absolute starts are known and more than half a sample "
    "apart are refused: cut them to one start with `signal.crop`, or give them without a start. A file has no "
    "known start, nor has a clip of one."
)


def _series(measures: str) -> Output:
    return Output(measures=measures, units=_SERIES, resolution="Sample by sample.")


def _spans(measures: str, units: str = f"{_NS}.") -> Output:
    return Output(measures=measures, units=units, resolution="Sample-exact edges.")


ABOUT: dict[str, About] = {
    "signal.resample": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sound or other evenly sampled series to resample.",
        },
        outputs={"series": _series("The series at a new sampling rate.")},
        use="Bringing recordings to the rate a model or a measure expects, such as 16 kHz for most speech models.",
        limits=("Downsampling removes everything above half the new rate.",),
        backends={"numpy-sinc": "The only backend: a windowed-sinc resampler computed in float64."},
    ),
    "signal.pad": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sound or other evenly sampled series to make longer.",
        },
        outputs={
            "padded": _series("The series with zeros added at one end, so that it lasts `length_s`."),
            "added": Output(
                measures="The stretch of added zeros, on the timeline of `padded`; empty when nothing was added.",
                units="`start_ns`/`end_ns`, integer nanoseconds from the start of `padded`.",
                resolution="Sample-exact edges.",
            ),
        },
        use="Bringing recordings to one length, for a model that takes a fixed length.",
        limits=(
            "Added zeros are silence that was not recorded: leave out `added` when measuring levels or pauses.",
            'With `side="left"` the recording starts later in the result, where `added` ends.',
            "A longer recording is not cut; use `signal.crop`.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.concatenate": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sounds or other evenly sampled series to join, in the order they follow one another.",
        },
        outputs={
            "joined": _series("The series one after another, on a new timeline from zero."),
            "extents": Output(
                measures="Where each input is in `joined`, one interval for each in the order given, labeled with its "
                "position from 0. " + _BY_ID,
                units="`start_ns`/`end_ns`, integer nanoseconds from the start of `joined`.",
                resolution="Sample-exact edges.",
            ),
        },
        use="Making one recording of several parts. To lead a time in `joined` back to its recording, take the "
        "interval of `extents` that holds it and subtract its start.",
        limits=(
            "Time that passed between two recordings is not kept: the next one starts right after the last sample.",
            "All inputs have one sampling rate and the same channels; use `signal.resample` or `signal.channels` "
            "first.",
            "Sound can jump where two recordings meet, which can be heard as a click.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.stack": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sounds or other evenly sampled series that were recorded together, in the order wanted.",
        },
        outputs={
            "stacked": _series(
                "One series with every channel of every input. A channel is named by the position of its input in the "
                "list and its own name: `1:ch0` is `ch0` of the second. " + _BY_ID
            ),
        },
        use="Making one recording of several devices, such as one microphone for each speaker.",
        limits=(
            _ONE_START,
            "Two devices rarely start or run exactly together, and without known starts nothing is refused; "
            "`signal.synchronize` measures by how much.",
            "Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or `signal.pad`.",
            "The three axes of two accelerometers cannot be stacked: an accelerometer has one or three channels.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.mix": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sounds or other evenly sampled series to add up, of one channel each.",
        },
        outputs={
            "mixed": _series(
                "The sum in one channel, on the timeline of the first input. `gains` go by the position of an input in "
                "the list. " + _BY_ID
            ),
        },
        use="Adding noise to a clean voice at a level you choose, to test how well a tool copes with it.",
        limits=(
            "A sum of sound can be above full scale. It is kept as it is: `signal.qc` gives the share of such samples, "
            "and `write_audio` refuses to write them until you say how.",
            "`gains` are factors, not a signal-to-noise ratio, which also depends on how loud each input is.",
            _ONE_START,
            "Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or `signal.pad`.",
            "An input of several channels is refused: use `signal.channels` first.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.channels": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sound or other evenly sampled series whose channels to pick or combine.",
        },
        outputs={
            "channels": _series(
                "One channel mixed from several (mean or vector magnitude), or re-referenced channels.",
            )
        },
        use="Mixing stereo audio to mono, or taking the magnitude of three-axis accelerometry.",
        limits=("Mixing two microphones can cancel or blur sound picked up at different delays.",),
        backends=_NO_MODEL,
    ),
    "signal.filter": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The sound or other evenly sampled series to filter.",
        },
        outputs={
            "filtered": _series(
                "The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time.",
            )
        },
        use="Removing hum, drift or out-of-band noise before measuring.",
        limits=("Filtering changes the signal that voice measures are computed from; record the settings used.",),
        backends=_NO_MODEL,
    ),
    "signal.rescale": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The evenly sampled series whose units to convert.",
        },
        outputs={"rescaled": _series("The series converted to other units of the same kind.")},
        use="Putting sensor data from different devices into common units.",
        limits=("Only units of one family convert; full-scale audio has no physical unit.",),
        backends=_NO_MODEL,
    ),
    "signal.crop": About(
        questions=("preparing-recordings", "events-in-video"),
        inputs={
            "series": "The sound, other series, or video to cut.",
            "spans": "The parts to cut out, on its clock.",
        },
        outputs={
            "clips": Output(
                measures="One piece of the recording or video per interval, each on its own timeline from zero.",
                units="As the input.",
                resolution="Sample- or frame-exact.",
            ),
            "extents": _spans(
                "The intervals actually cut, to put results back in place with `signal.place`.",
            ),
        },
        use="Measuring only the participant's turns, a task segment or the windows of interest.",
        limits=(
            "An interval outside the recording is refused.",
            "A clip of a damaged video file can show wrong pictures, with nothing to mark it.",
        ),
        backends={"numpy": "Cuts a series in memory.", "pyav": _PYAV},
    ),
    "signal.merge_windows": About(
        questions=("events-in-video", "preparing-recordings"),
        inputs={
            "elements": "The intervals or events found in each window, with times from its start.",
            "windows": "The windows, one per element: the `extents` of `signal.crop`.",
        },
        outputs={
            "merged": Output(
                measures="Intervals or events found in overlapping windows, joined into one result on the whole "
                "recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into "
                "one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is "
                "dropped. With `score`, each has a score: `agreement` is the number of windows that hold a piece of "
                "it, divided by the number of windows with a result that cover its middle, at most 1; `max` and `mean` "
                "join the scores of its pieces, however long each is.",
                units="`Intervals` with `start_ns`/`end_ns`, or `Events` with `time_ns` when the elements are events; "
                "integer nanoseconds on the windows' clock. With `score`, a column `score` (of events, their `value`): "
                "from 0 to 1 for `agreement`, else in the unit of the pieces' scores.",
                resolution="The elements' own time step, unchanged (for example the model's grid in the "
                "`localize_events` pipeline).",
            ),
            "absent": Output(
                measures="The windows without a result, each labeled with why; empty when every window has one.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the windows' clock.",
                resolution="The windows as given.",
            ),
        },
        use="Combining event detections made clip by clip on a long recording into one list.",
        limits=(
            "Spans or instants of one label closer than `gap_s` are merged, so two nearby events may become one.",
            "`agreement` says how far the windows agree, and is no confidence of a model. It is 1 where one window "
            "alone covers an event, so it means little where windows do not overlap. A long event can score 1 "
            "although windows over it found nothing, so compare the scores of events no longer than a window.",
            "Without `score`, scores of the pieces are left out.",
            "A window without a result adds nothing to `merged`; read `absent` to tell it from a window where nothing "
            "was found.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.merge_windows"],
    ),
    "signal.place": About(
        questions=("preparing-recordings",),
        inputs={
            "elements": "The results of the parts, one per span, with times from the start of each part.",
            "spans": "Where each part starts in the recording: the `extents` of `signal.crop`.",
        },
        outputs={
            "placed": Output(
                measures="Results computed on clips, joined back on the original recording's timeline.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the original clock.",
                resolution="The coarsest grid of the joined results.",
            ),
            "absent": Output(
                measures="The spans whose clip gave no result, each labeled with why; empty when every clip did.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the original clock.",
                resolution="The spans as given.",
            ),
        },
        use="Analyzing pieces separately and reporting times in the whole recording.",
        limits=(
            "Takes the `extents` of `signal.crop`, in order.",
            "Transcripts whose languages differ join to one whose language is `und`, which `audio.align` refuses. A "
            "short clip is easily heard in a wrong language, so give `language` to `audio.speech_to_text`.",
            "A clip without a result adds nothing to `placed`; read `absent` to tell it from a clip where nothing "
            "was found.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.place"],
    ),
    "signal.envelope": About(
        questions=("how-the-voice-sounds", "speech-rate-and-pauses"),
        inputs={
            "series": "The sound or other evenly sampled series.",
        },
        outputs={
            "envelope": _series(
                "How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale.",
            )
        },
        use="Loudness contours, and finding where sound starts and stops with `signal.activity`.",
        limits=(
            "Full-scale dB depends on recording gain; it is not sound pressure level.",
            "The result is not a sound: tasks for sound, `write_audio`, and listening pages do not take it.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.loudness": About(
        questions=("how-the-voice-sounds", "recording-quality"),
        inputs={"audio": "The audio to measure, one or more channels."},
        outputs={
            "loudness": Output(
                measures="The integrated loudness of the whole recording, K-weighted and gated as in ITU-R BS.1770-4.",
                units="LUFS; NaN when the recording has no loudness.",
                resolution="One row over the whole recording.",
            )
        },
        use="Comparing recordings by loudness, and checking one against a target such as -23 LUFS.",
        limits=(
            "A recording shorter than 400 ms, silent, or with no block over -70 LUFS has no loudness: NaN.",
            "Loudness in LUFS is relative to full scale, not a sound pressure level.",
            "Channel order is not read from the file: up to three channels weigh 1 each, and more need "
            "`channel_weights`.",
            "It measures the whole recording, not momentary or short-term loudness, loudness range, or true peak.",
            "The sampling rate must be above 3364 Hz. The standard prints its filters at 48 kHz; the gain at lower "
            "rates is higher by up to 0.5 dB at 8 kHz and 0.15 dB at 16 kHz, so noise up to 3.6 kHz reads 0.2 to "
            "0.3 LU high at 8 kHz and 0.1 LU at 16 kHz.",
            "The same sound in two channels reads 3 LU louder than in one: the standard sums the channels' power.",
            "The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 0.9 GB.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.windows": About(
        questions=("preparing-recordings", "events-in-video"),
        inputs={
            "series": "The sound, other series, or video to divide.",
        },
        outputs={"windows": _spans("Fixed-length windows across a recording or video.")},
        use="Windowed analyses: scores, spectra or embeddings every few seconds.",
        limits=("The last partial window follows the `tail` rule.",),
        backends={"numpy": "Windows a series.", "pyav": "Windows a video by its frame times."},
    ),
    "signal.segment": About(
        questions=("preparing-recordings", "speech-rate-and-pauses"),
        inputs={
            "series": "The sound or other evenly sampled series to divide.",
        },
        outputs={"segments": _spans("Pieces of at most `max_s`, covering the series in order.")},
        use="Cutting a long recording into pieces of at most `max_s`, at pauses where one fits.",
        limits=(
            "A pause is a run of at least `min_pause_s` with RMS level over `frame_s` below `threshold` in every "
            "channel; the cut is the middle of the last pause within `max_s` of the previous cut.",
            "Where no pause fits, the cut is the quietest sample in the second half of the longest piece.",
            "`threshold` is in the series' units, so it depends on the recording's gain.",
            "A series with no samples, or a `max_s` shorter than one sample, is refused.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.spectrum": About(
        questions=("how-the-voice-sounds", "recording-quality"),
        inputs={
            "series": "The sound or other evenly sampled series to measure.",
            "spans": "The windows to measure, as `signal.windows` gives them.",
        },
        outputs={
            "measures": Output(
                measures="Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.",
                units="dB, Hz or unitless, per column.",
                resolution="One row per window you give.",
            )
        },
        use="Describing where the energy of a sound lies, and comparing bands across conditions.",
        limits=("Band power is in the samples' units, so it depends on recording gain.",),
        backends=_NO_MODEL,
    ),
    "signal.spectrogram": About(
        questions=("how-the-voice-sounds", "recording-quality"),
        inputs={
            "series": "The sound or other evenly sampled series to transform.",
        },
        outputs={
            "spectrogram": Output(
                measures="Power per frame: bins (`linear`), mel bands (`mel`) or MFCC coefficients (`mfcc`).",
                units="The samples' units squared for `linear` and `mel`; unitless for `mfcc`.",
                resolution="One row per frame, a hop-wide cell centered on the frame's center, on the input's clock.",
            )
        },
        use="How a sound's power moves through frequency over time, and mel or MFCC features for a model.",
        limits=(
            "`linear` and `mel` power is in the samples' units, so it depends on recording gain.",
            "Frames at the ends are reflected, so they read the sound mirrored.",
            "A mel band holding no bin is zeros, as in torchaudio, and the result's notes count them; fewer "
            "`n_mels` or a longer `frame_s` fills them.",
            "All frames of all channels are held in memory, about 3 to 4 GiB for an hour of one channel at 16 kHz.",
            "`mfcc` floors mel power at 1e-10, then at 80 dB below the highest value in each channel.",
            "A series too short to reflect a window is refused.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.mel_filter_bank": About(
        questions=("how-the-voice-sounds",),
        inputs={
            "spectrogram": "A `linear` spectrogram from `signal.spectrogram`, one `bin` column per frequency.",
        },
        outputs={
            "mel_spectrogram": Output(
                measures="The bins weighted into HTK mel bands, one column per band.",
                units="The input's unit, unchanged.",
                resolution="One row per frame, as the input.",
            )
        },
        use="Making mel bands from a linear spectrogram already computed, without recomputing the frames.",
        limits=(
            "`rate` must be the sampling rate the spectrogram was made at: its rows do not carry one.",
            "A mel band holding no bin is zeros, and the result's notes count them.",
            "A table without `bin` columns is refused.",
            "Bins must run `0, 1, 2, ...` in order, the same count in every channel.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.activity": About(
        questions=("speech-rate-and-pauses", "recording-quality"),
        inputs={
            "series": "The track to search, one channel, such as a level.",
            "floor": "Without it, the floor is that of the track itself. The track whose `floor_percentile` is the "
            "floor, in the same units, for levels that are `relative`: the level of the whole recording for one part "
            "of it, or a group of channels for each of them.",
        },
        outputs={
            "spans": _spans(
                "Where a level track (such as an envelope in dB) is above a threshold, with "
                "hysteresis, with its highest value in each span (`peak`) and the seconds the span takes to it "
                "(`rise_s`).",
            )
        },
        use="Sound and pause detection from loudness, without a model: number and length of pauses.",
        limits=(
            _TRACK,
            "Any loud noise counts as activity; it does not tell speech from other sound.",
            "`rise_s` ends where a track in dB is first within 1 dB of its highest value, as the highest value itself "
            "can be anywhere on a steady sound; with other units it ends at the highest value. It is missing (NaN) for "
            "a span that begins with the recording.",
            "`rise_s` starts where the span does. A lower `off_level`, or an earlier sound joined by `min_gap_s`, "
            "makes it longer. It is no finer than one step of the track, and the `smooth_s` of a level blurs it.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.background_level": About(
        questions=("recording-quality", "speech-rate-and-pauses"),
        inputs={
            "series": "A level track, such as `signal.envelope` gives with `rms` and `dbfs`.",
            "leave_out": "Without it, the whole track is searched. Spans to stay out of, such as those of speech.",
        },
        outputs={
            "background": Output(
                measures="The quietest stretch of each channel of a level track: where it is, its mean level, and how "
                "long it is (0 when no stretch could be measured).",
                units="The track's units for `level`, NaN where not measured; `s` for `measured_s`.",
                resolution="One row per channel, labeled by its index.",
            )
        },
        use="How noisy a recording is when nothing happens, and a level to find sound above: give `signal.activity` an "
        "`on_level` some decibels higher.",
        limits=(
            _TRACK,
            "With no pause as long as `window_s`, it is the level of the quietest speech, not of the background.",
            "`level` is a mean of decibels, which is at or below the level of the mean power.",
            "Digital silence is left out only where the track reads the lowest level. Measure the level with `rms`: a "
            "`hilbert` envelope reads other low levels there, and they would be taken for the background.",
            "On a linear track digital silence reads 0.0 and does count as background.",
            "`signal.summarize` gives the lowest pause with `min`: NaN, with a `count` of 0, when no pause was as "
            "long as `window_s`.",
            "The `rms` level falls within `smooth_s` of digital silence, so keep `smooth_s` well below `window_s`.",
            "Full-scale dB depends on recording gain; it is not sound pressure level.",
            "It is one level for the whole recording. Where the noise changes on the way, take "
            "`signal.above_background`, which follows it.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.background_level"],
    ),
    "signal.above_background": About(
        questions=("recording-quality",),
        inputs={
            "series": "The evenly sampled track to measure, such as a level in dBFS.",
            "within": "The spans in which to read the background: the whole recording, or what is left of it without "
            "the events.",
        },
        outputs={
            "above": Output(
                measures="How far each sample of a track, such as a level, is above the background around it: the "
                "percentile you name of the track within the window you name.",
                units="`dB` for a level in `dBFS`; else the track's units. A level track stays at its lowest level "
                "(about -138.5), which other tools take for no level, where the sound is digital silence.",
                resolution="The rate, length, and channels of the track.",
            )
        },
        use="How far a sound stands out where the noise changes: give `above` and the spans of the sounds to "
        "`signal.track_movement` and read `highest`, or let `signal.activity` find what is some decibels above it. The "
        "example measures each sound this way. It also finds short knocks and clicks, but only in quiet recordings "
        "without speech: it found 9 in 21 s of conversation without any knock, and 257 in 132 s of a rocket launch.",
        limits=(
            _TRACK,
            "`within` says where the background is read. With `signal.windows` over the whole recording a sound that "
            "fills much of the window becomes its own background and seems low. Take the sounds out with "
            "`signal.spans`, as in the example, or make the window several times as long as a sound.",
            "The background may be in one part of the window only. For the highest value of a sound it is read around "
            "its highest moment, not on both sides of its span.",
            "Nothing holds the background up: in a stretch much quieter than the rest, a faint sound stands far out.",
            "In a sound longer than the window, the background is a straight line between those before and after it. "
            "At the start and the end of the track the window is cut short, so the background rests on fewer samples.",
            "The percentile is taken over about 200 points of the window. On recordings of speech and of "
            "knocking it was within 0.6 dB (root mean square) of that over every sample. Where the background jumps it "
            "can be several dB off for a moment.",
            "A level measured with `rms` falls within its `smooth_s` of digital silence, and those low values do count "
            "as background.",
            "The knocks of the example are sounds that stand out, rise within 0.01 s (`rise_s` of `signal.activity`), "
            "and are over within 0.1 s. The three limits are settings: knocks on wood took up to 0.016 s to rise, and "
            "bursts of speech, such as a `t`, can be as fast. A knock within `min_gap_s` of another sound joins it "
            "and can be lost, and so is one that the recording begins in.",
            "It subtracts, so a pitch track in Hz gives a difference in Hz, not in semitones.",
            "For one level for the whole recording, take `signal.background_level`.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.above_background"],
    ),
    "signal.track_movement": About(
        questions=("how-the-voice-sounds",),
        inputs={
            "track": "The track to measure, such as a pitch or a level; a missing reading is NaN.",
            "spans": "The spans to measure it in, such as words or turns.",
        },
        outputs={
            "movement": Output(
                measures="How a track, such as a pitch or a level, moves within each span: the largest `rise` from a "
                "value to a later one, the largest `fall`, the `largest_step` from one reading to the next, and the "
                "`median`, `lowest`, and `highest` value.",
                units="The track's units; with `scale='semitones'`, semitones for `rise`, `fall`, and `largest_step`. "
                "NaN in a span without a reading.",
                resolution="One row per span, in the order and with the labels of `spans`.",
            ),
            "readings": Output(
                measures="What the movement rests on: `measured`, the share of the track's times in the span that have "
                "a reading, and with `max_step` also `jumps`, the number of steps over it.",
                units="`1` for both: a share from 0 to 1, NaN when the track has no time in the span; and a count, "
                "NaN in a span without a reading.",
                resolution="One row per span, as `movement`.",
            ),
        },
        use="How a sung or held note goes: how far a glide moves and in which direction, how steady a hold is, and how "
        "much of it is voiced. The example finds the holds and the breaks from the level, so a rough or breathy voice "
        "is part of them. It also fits a level or a movement sensor.",
        limits=(
            _TRACK,
            "It says how a track moves, not whether that is good or what was meant: a held note and a failed glide can "
            "read the same.",
            "`rise` and `fall` follow the order in time, so they are not the highest less the lowest value. Vibrato "
            "rises and falls by its width, however many waves there are.",
            "A movement across a gap counts, as when a voice breaks off low and goes on high: the readings on both "
            "sides follow one another. To leave gaps out, give each stretch between them as a span of its own.",
            "A pitch tracker can jump by an octave, and that counts as movement: look for a `largest_step` near 12 "
            "semitones. `max_step` leaves such steps out and counts them, but also a real leap of the voice, and a "
            "step across a gap. A tracker that is an octave off throughout does not show.",
            "With `max_step`, movements add up across a step that is left out. A voice that sinks by 7 semitones, "
            "jumps back up, and sinks again has a `fall` of 14, so `rise` and `fall` can be more than `highest` less "
            "`lowest`.",
            "The example compares the level with the quietest moment, so a note that fills the recording has no hold.",
            "Without `smooth_s` one wrong reading is a rise and a fall. With it, turns shorter than about half of it "
            "are lost, so keep it well under a wave of vibrato, about 0.2 s.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.track_movement"],
    ),
    "signal.spans": About(
        questions=("preparing-recordings", "who-is-speaking-and-when"),
        inputs={
            "spans": "The sets of intervals to combine, all on one clock.",
        },
        outputs={
            "spans": _spans(
                "Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.",
            )
        },
        use="Combining speaker turns into talk time, removing one speaker's turns, or merging short gaps.",
        limits=("All inputs must be times of one recording; `signal.place` moves those found in its clips to it.",),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.spans"],
    ),
    "signal.select_rows": About(
        questions=("preparing-recordings", "who-is-speaking-and-when"),
        inputs={
            "rows": "The rows to choose from, with their labels and value columns.",
        },
        outputs={
            "rows": _spans("The rows that fulfill the rule, whole and in their order, with all their columns."),
        },
        use="Keeping the rows of one speaker, of one person's track, or with a value over a limit, for the next tool. "
        "The rule stands in your pipeline, where a reader sees it, and it is yours: no limit is built in or "
        "recommended.",
        limits=(
            "The columns and their units are in `value_names` and `value_units` of the rows; the page of the tool that "
            "made them says what they mean. `unit` has to be the column's own: `1` for a number without one.",
            "A row without a value in the column (NaN, or the lowest level in dB) is left out; `if_missing=True` keeps "
            "it. The result does not say how many were left out: compare the numbers of rows.",
            "When no row fulfills the rule the result is empty and is no error. A label that no row has gives the "
            "same, so look at a misspelled label first.",
            "One rule at a time: for two that must both hold, select twice. `==` is exact, so use it for numbers of "
            "things, not for measurements.",
            "Embeddings are paired with their rows by position. Select both with `signal.select_embeddings`.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.select_rows"],
    ),
    "signal.not_requested": About(
        questions=("preparing-recordings",),
        inputs={"recording": "The recording that nobody looked in."},
        outputs={"rows": _spans("Nothing: the value is absent, with the cause `not-requested`.")},
        use="Naming the output of a step that your pipeline leaves out by a setting, so that a reader sees that "
        "nothing was looked for. An empty list would say that nothing was found.",
        limits=("It looks at nothing in the recording.",),
        backends=_NO_MODEL,
    ),
    "signal.select_embeddings": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "rows": "The rows to choose from, with their labels and value columns.",
            "embeddings": "One embedding per row, in the same order, as `video.face_embeddings` gives them.",
        },
        outputs={
            "rows": _spans("The rows that fulfill the rule, whole and in their order, with all their columns."),
            "embeddings": Output(
                measures="The embeddings of those rows, in the same order, with the reason where one is missing.",
                units="None; those of the embeddings given.",
                resolution="One row per row of `rows`.",
            ),
        },
        use="Leaving out small or doubtful faces, or keeping one person's, before their embeddings are grouped or "
        "compared. The rule is the one of `signal.select_rows`; it is yours, and no limit is built in or recommended.",
        limits=(
            "Rows and embeddings are paired by position alone: give the two outputs of one tool, unchanged. Another "
            "number of embeddings than rows is refused, but as many in another order are not noticed.",
            "A row without a value in the column is left out; `if_missing=True` keeps it. That is about the column, "
            "not the embedding: a row whose embedding is missing stays, with the reason.",
            "When no row fulfills the rule both outputs are empty, and `signal.group_embeddings` refuses them.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.select_embeddings"],
    ),
    "signal.qc": About(
        questions=("recording-quality",),
        inputs={
            "series": "The sound or other evenly sampled series to check.",
        },
        outputs={
            "clipping": _spans("Runs where the signal is held at its extreme (clipping)."),
            "gaps": _spans("Runs of exact zeros (dropouts)."),
            "flatline": _spans("Runs of one repeated non-zero value."),
            "discontinuities": _spans("Sudden steps between two samples."),
            "measures": Output(
                measures="Per window, the measures named in `measures`: by default out-of-range and at-range shares; "
                "on request SNRs (frame, spectral-gating and peak), mains hum, clipped share, silence shares and "
                "lead and tail, headroom, RMS, variance, dynamic range, mean absolute, mean absolute deviation, "
                "crest factor, skew, kurtosis, entropy, interquartile range, zero-crossing rate, modulation depth, "
                "and `channel_correlation`, one column per window rather than per channel.",
                units="dB, bit, a unitless number, or the channel's own unit (squared for variance), per column.",
                resolution="One row per window.",
            ),
        },
        use="Screening recordings for technical faults before analysis, and reporting data quality.",
        limits=(
            "It reports where and how much; deciding what to exclude is yours.",
            "`snr_db` takes the quietest tenth of its frames as noise, so it reads low without pauses. "
            "Silent frames are left out; `snr_frames_left_out` is their share.",
            "A measure undefined on a window, such as a crest factor of silence, reads NaN, not 0; "
            "`snr_db` and `line_noise_db` with nothing to measure read the floor.",
            "A constant window reads NaN for the spectral SNRs (every frame is silent), skew and kurtosis, "
            "0 for entropy and modulation depth, and the floor for `snr_db` and `line_noise_db`.",
            "The spectral SNRs leave silent frames out; `spectral_frames_left_out` is their share. A window of "
            "a few frames reads lower: steady noise about 1 dB lower over 0.3 seconds than over 10 seconds.",
            "Values are per channel. To give one number for a recording, take the smallest headroom and lead and "
            "tail, not their mean.",
            "The spectral SNRs and modulation depth hold the whole window in memory, about 3 GiB for an hour at "
            "16 kHz; `window_s` bounds it.",
            "Silence measures are refused off audio. "
            "`clipped_fraction` is audio only too, and `clipping` is absent, not empty, on other types.",
            "`line_noise_db` needs `line_hz`, and its band must lie below Nyquist.",
            "Variance, skew and kurtosis are population values.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.changes": About(
        questions=("preparing-recordings", "events-in-video"),
        inputs={
            "measures": "The rows to compare, in order of their starts, with the value columns to follow, in one unit.",
        },
        outputs={
            "changes": Output(
                measures="Where a value column differs from the row before, labeled by the column, with the values "
                "`before` and `after`.",
                units=f"{_NS}; `before` and `after` in the column's unit.",
                resolution="From the start of the last row with the old value to the start of the first with the new "
                "one.",
            )
        },
        use="Finding when a measure changes, such as the layout of a recorded call from frame to frame.",
        limits=(
            "Rows must be in order of their starts, and the columns compared in one unit.",
            "One thing at a time: rows that start together with different values, such as those of several tiles or "
            "faces, are refused. Keep those of one with `signal.select_rows`.",
            "A missing reading is passed over.",
            "Any difference counts, so use it on flags and counts rather than on continuous measures.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.group_embeddings": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "embeddings": "The embeddings to group, all of one model: one per recording, or many rows from one "
            "recording.",
        },
        outputs={
            "groups": Output(
                measures="The group of each embedding, such as one per person: `label` where it is clearly in one, "
                "else a `status` of `unsure` or `left_out` with its `reason`. `nearest` and `second_nearest` name the "
                "two closest groups and do not say that the embedding is in them.",
                units="`label` is P0, P1, ... in order of first appearance; `similarity`, `second_similarity` and "
                "those of `may_be_one` are mean cosine similarities, from -1 to 1. `lowest_similarity`, one per group, "
                "is the lowest cosine between two of its members.",
                resolution="One row per embedding. `source` is the place of its value in the list, from 0, and `row` "
                "its row in that value, always 0 for an `Embedding`; rows of `EmbeddingRows` that hold no embedding "
                "are not listed. In a pipeline that groups over records with one value each, `family.records[source]` "
                "is the recording: the records are in the order of their ids sorted as text, `visit10` before "
                "`visit2`. With several embeddings per recording as single values, `source` counts them recording by "
                "recording, in the order of the clips. `print(results.lineage('groups', 'f1'))` lists where each value "
                "of group `f1` came from. `absent_source` has the place, counted alike, of each value that was "
                "absent, such as that of a recording without what is asked for, and `absent_cause` why. A recording "
                "whose turns are absent has one place; one with an empty list of turns has none.",
            )
        },
        use="Finding which embeddings are like each other, such as those of one person, and which are in no "
        "group clearly. The number of groups is the one at your `band`, not the number of people: two people are "
        "normally in one group, without a warning, when the mean similarity between their recordings is above "
        "its second number, and more recordings of them do not change that. So listen to a few turns of each "
        "group, enroll the people you know (`audio.speaker_enrollment`) and compare with them, and try a higher "
        "second number, which leaves more embeddings out.",
        limits=(
            "Set `band`, two similarities, for your model; no model has a packaged value yet. "
            "`sl.evaluation.choose_band` suggests one from people you know, at least three with two recordings each. "
            "It names the two people who are most alike and the similarity at which they are joined. People more alike "
            "than these two may be merged. Include relatives if you study families: with only strangers known, people "
            "of a family were merged in 26.7 % of the runs of a simulation, no better than with a fixed band of 0.4 "
            "to 0.6.",
            "With relatives known they were merged in 2.1 % of the runs, when the new people were about as alike as "
            "the known ones. More alike people are merged far more often. In a small check with known people 0.7 "
            "alike and three in ten turns very noisy, new people were merged in 1 of 116 sets when they were 0.7 "
            "alike too, in 50 when 0.8 and in 115 when 0.9. Alike is before the noise here: the similarities measured "
            "between their recordings were 0.46, 0.53 and 0.60.",
            "One person had two groups in 9.8 % of the runs: look at `may_be_one`. `choose_band` gives no band in "
            "about a third of the cases where one could work, and then says who overlaps and what to do. It names "
            "recordings to listen to, for a wrong name, noise or a second voice. A run counts as merged when "
            "more than 2 % of the turns are in another person's group. All of this is on made-up vectors, not on real "
            "voices or faces.",
            "To choose by hand, group the known people with several second numbers. Take a `band` at which no two of "
            "them share a label, and of several such bands the one that leaves the fewest of them without a label. Do "
            "not take it from the similarities of all pairs: many pairs of unlike people hide the few that are alike. "
            "Either way, check the groups on recordings that you kept back.",
            "A `band` that is too low merges people into one group. One that is too high splits a person or leaves "
            "many embeddings out as `small-group`, which does not mean that the recordings are bad.",
            "A value is for one model. Centered embeddings and those of another model need their own.",
            "Faces that are small, cut by the edge, turned or blurred can end in another person's group. Leave out the "
            "small and the cut ones first, by the `face_height_read` and the box that `video.face_embeddings` gives, "
            "as its example does.",
            "The grouping was tested on made-up vectors only, never on real voices or faces, of adults or of children.",
            "People who look or sound alike, such as parents, children and siblings, can end in one group, and no line "
            "says so. A `lowest_similarity` under the first number of `band` says that two members are unlike. That "
            "there is none does not mean one person: on made-up vectors, with a band around the threshold, it missed "
            "the one mixed group.",
            "On made-up vectors, two people were in one group at a band of 0.4 to 0.6 when the mean similarity "
            "between their recordings was 0.64, against 0.80 between those of one person, with 6, 20 or 50 turns "
            "alike. At 0.4 to 0.7 they were not. Where three in ten turns were noisy, the mean was 0.54, and they "
            "were normally in one group all the same. A person with 6 of 185 turns whose recordings were 0.48 like "
            "another's was `left_out`, not merged; with 20 turns they had a group.",
            "`may_be_one` lists the closest pairs of groups. Listen to or look at both; do not merge automatically.",
            "A child's voice and face change. One child can become two groups, or join a sibling; this was not tested. "
            "Group recordings of about one age, and check by hand.",
            "Small groups are often short or noisy samples, but also people who appear briefly. `min_group_fraction` "
            "leaves them out; with 0, each counts as a group.",
            "`label` is empty for the rows that are `unsure` or `left_out`, and `sizes` does not count them.",
            "One embedding of a recording with several speakers is a mixture of them. Cut the recording into turns "
            "first, as the second example does.",
            "Labels are local to one list: P0 of one family, or of one call, is not P0 of another. A pipeline that "
            "gathers turns without `over` groups within each recording.",
            "In a pipeline, a recording that fails blocks the group it is in. `results.failures` names it: take it out "
            "of the dataset and run again.",
            "If the turns or the embedding of one recording could not be made at that time, its whole group is absent "
            "with that cause. Run again.",
            "Embeddings that can identify a person are identifying data, and the groups link the recordings of one "
            "person. Labels beside file names show who was where.",
        ),
        backends={"numpy": "The only backend: plain clustering, no model."},
        example=CODE_EXAMPLES["signal.group_embeddings"],
    ),
    "signal.reduce": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "embeddings": "The embeddings to reduce together, all of one model: one per recording, or many rows from "
            "one recording. Give one group at a time: the components are of the group given, and vectors reduced "
            "apart are not comparable.",
        },
        outputs={
            "reduced": Output(
                measures="Each embedding in fewer dimensions, by principal components, in the order given: "
                "`source` is the place of its value in the list, from 0, and `row` its row in that value, always 0 "
                "for an `Embedding`. `explained_variance_ratio` holds, one per component, the share of the variance "
                "of all dimensions of the vectors that were reduced that the component explains. `space` names the "
                "fit, from the input space and the digest of the fit.",
                units="`vectors` are unitless scores along the components; "
                "`explained_variance_ratio` is a share from 0 to 1.",
                resolution="One row for each row of each value that was present, in order. A row without an "
                "embedding stays as a NaN row, with its cause in `missing`; an absent value is named in "
                "`absent_source` with its `absent_cause`.",
            )
        },
        use="Seeing the structure of many embeddings at a glance, or putting them in fewer dimensions for a plot.",
        limits=(
            "The vectors are centred on their mean: PCA is about the variance around it.",
            "`scale` is off, so a dimension with a larger spread takes more of the result; set it to scale each "
            "dimension to equal variance first.",
            "The sign of each component is fixed so its first largest loading is positive, so the same input gives "
            "the same result on every computer.",
            "When two components explain the same share, any turn of those two axes fits equally well, so their "
            "individual scores can differ between runs or computers, though the shares and the space they span do not.",
            "`n_components` is at most the number of directions the centred vectors vary in, up to float32 rounding: "
            "no more than one less than the number of vectors, or than the number of dimensions. More is refused, "
            "with the number that is possible.",
            "A row without an embedding stays in place as a NaN row and does not take part in the fit. An empty "
            "list, or present values with no row that has a vector, is refused. With every value absent, the "
            "result is an absence.",
            "A dimension that is constant up to rounding holds no variance, so it adds no direction. With `scale` "
            "it is refused, because it has no spread to scale. Vectors that are all the same have no variance to "
            "explain and are refused.",
            "Vectors of different models or of different lengths are refused: all of one space and one size.",
            "The fit cannot be applied to new vectors: reduce everything you compare in one call. Vectors from "
            "another fit have another `space`.",
            "Reduced vectors can still identify a person: treat them as embeddings, which are identifying data.",
            "Only PCA is here. t-SNE and UMAP are not here.",
        ),
        backends={"numpy": "The only backend: principal components in numpy, no model."},
        example=CODE_EXAMPLES["signal.reduce"],
    ),
    "signal.summarize": About(
        questions=("preparing-recordings", "how-the-voice-sounds"),
        inputs={
            "measures": "The rows to summarize, with their value columns.",
        },
        outputs={
            "summary": Output(
                measures="Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all "
                "rows, per label, such as per speaker, or per value of a column, such as per person's track.",
                units="The measure's own unit; a `count` asked for is unitless.",
                resolution="One row per group.",
            ),
            "counts": Output(
                measures="How many readings of each measure were measured.",
                units="`count`.",
                resolution="One row per group, the same rows as `summary`.",
            ),
        },
        use="One number per recording or per speaker from frame-by-frame measures.",
        limits=(
            "Missing readings are left out. `counts` says how many were measured; with 0, a statistic is NaN.",
            "With `over_column`, the rows without a value there are a group of their own, the last, labeled `missing`. "
            "It is not one person: leave it out with `signal.select_rows` on that column.",
            "It does not know what the rows are of. Boxes, places, and gaze of several tiles of a video call are of "
            'several cameras, and a mean over them says nothing: use `over="label"`, one row per tile.',
        ),
        backends=_NO_MODEL,
    ),
    "signal.synchronize": About(
        questions=("preparing-recordings", "events-in-video"),
        inputs={
            "reference": "The series whose clock the other is put on, one channel.",
            "other": "The series of the other device, of the same events: one channel, at the same rate.",
        },
        outputs={
            "timemap": Output(
                measures="The offset and drift between two recordings of the same event, with its uncertainty.",
                units="`offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.",
                resolution="One map per pair of recordings; `uncertainty_ns` is never below one sample of the "
                "reference.",
            )
        },
        use="Aligning a camera's audio with a separate microphone or sensor.",
        limits=("Signals that repeat themselves cannot be aligned unambiguously; both series need one channel.",),
        backends=_NO_MODEL,
    ),
    "signal.synchrony": About(
        questions=("how-the-voice-sounds", "emotion-and-affect"),
        inputs={
            "first": "A one-channel measured track, such as a level or a movement, on the clock the other is on.",
            "second": "The other one-channel measured track, at the same rate and on the same clock.",
        },
        outputs={
            "synchrony": Output(
                measures="The Pearson correlation of `first` with `second` at each lag, over the whole series or in "
                "windows, with the mean `|r|` of circular shifts of `second` and the share of them that reach `|r|`. A "
                "positive lag means `second` leads `first`: a pattern appearing 3 samples earlier in `second` peaks "
                "at lag +3.",
                units="`s` for `lag_s`, `1` for the rest: `lag_samples`, `r`, `surrogate_abs_r`, `surrogate_p`, "
                "`surrogates`, `pairs`, and `seed`.",
                resolution="One row per window and per lag from `-max_lag_s` to `max_lag_s`.",
            )
        },
        use="How far two speakers' level or movement move together, and by how much one leads the other: "
        "read `r` by `lag_s`, against `surrogate_abs_r` and `surrogate_p`, which is not corrected for picking the "
        "best lag.",
        limits=(
            "It measures numbers only: no age, language or speaker model, and it runs on the host CPU.",
            "`surrogate_p` is of one lag: the largest `r` of many lags or windows is often under 0.05 by chance.",
            "A lag with fewer than 3 pairs or a constant stretch has no value: `r` is NaN, never 0.",
            "Drift is not handled: two series that both rise have a high `r` and a low `surrogate_p` with no link. "
            "Remove slow changes first with `signal.filter` (`detrend` or `highpass`).",
            "A series with gaps, such as a pitch where unvoiced, is refused: handle the gaps first.",
            "`n` samples have at most `n - 1` shifts, so `surrogate_p` is never under `1/n`; `surrogates` is the "
            "number used.",
            "Different rates or clocks are refused; `signal.resample` brings rates together.",
            "A pattern that repeats itself peaks at every repeat of its period.",
            "The baseline shifts `second` in a circle, joining its end to its start.",
            "Time grows with the length times the number of shifts: give a level or a movement, not sound at its rate.",
            "With `window_s`, a last stretch shorter than a window is left out.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.synchrony"],
    ),
    "signal.impute": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The evenly sampled series that has gaps.",
            "gaps": "Where its samples are missing.",
        },
        outputs={
            "imputed": _series("The series with short gaps filled."),
            "filled": _spans("The gaps that were filled."),
        },
        use="Filling short dropouts in sensor data before filtering or windowing.",
        limits=("Only gaps up to `max_gap_s` are filled; longer ones stay missing.",),
        backends=_NO_MODEL,
    ),
    "signal.regularize": About(
        questions=("preparing-recordings",),
        inputs={
            "recording": "The recording with one group of unevenly timed samples.",
        },
        outputs={
            "regular": _series("An irregularly timed recording interpolated onto a regular grid."),
            "gaps": _spans("Stretches with no samples, where the grid carries no information."),
            "timemap": Output(
                measures="How the new grid's timeline maps to the original.",
                units="`offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.",
                resolution="One map for the recording.",
            ),
        },
        use="Making phone or wearable sensor logs usable by the other `signal` tasks.",
        limits=(
            "Interpolation across a gap carries no information; read `gaps`.",
            "With `group`, interpolation stays inside a run of one value of that channel; grid points between runs "
            "take the earlier run's edge value and are in `gaps`, whatever their length.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.detect_peaks": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The series to search, one channel of the type that the `profile` is for, such as ECG.",
        },
        outputs={
            "peaks": Output(
                measures="The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.",
                units="The series' units.",
                resolution="Sample-exact times.",
            ),
            "prominences": Output(
                measures="How far each peak stands out from its surroundings.",
                units="The series' units.",
                resolution="As the peaks.",
            ),
        },
        use="Heart rate from ECG, step counts from accelerometry.",
        limits=(
            "`prominence` has no default, as it is in the series' units and depends on the sensor and the person. It "
            "is measured after the band-pass, so it can differ from the height you see in the recording.",
            "The other values come from the profile: conventions for ECG and for walking, not fitted to recordings. "
            "Each is a param, so a child or a runner can have another `max_rate_hz`.",
        ),
        backends=_NO_MODEL,
        example=CODE_EXAMPLES["signal.detect_peaks"],
    ),
    "signal.mask_by_label": About(
        questions=("preparing-recordings",),
        inputs={
            "series": "The series to divide, one channel.",
            "spans": "Who or what is heard when: spans with a label, such as the speaker turns of `audio.diarize`.",
        },
        outputs={
            "masked": Output(
                measures="One channel per label: the signal inside that label's spans, silence outside.",
                units="The input's units.",
                resolution="The input's sampling rate and length.",
            )
        },
        use="Giving each speaker of a diarization a channel of their own, for example for `audio.turn_taking`.",
        limits=(
            "A mask separates no sources: where labels overlap, each of their channels holds the mixed signal.",
            "The whole signal is held in memory, once for each channel, so memory grows with its length.",
        ),
        backends={"numpy": "The only backend: gains with a raised-cosine ramp, no model."},
    ),
    "signal.event_rhythm": About(
        questions=("preparing-recordings",),
        inputs={
            "spans": "The events as spans, such as coughs or syllables: the start of each is an event time.",
        },
        outputs={
            "intervals": Output(
                measures="The interval between the starts of two events in time order.",
                units=f"{_NS}; `interval_s` in `s` and `near_median` as 1 or 0.",
                resolution="One row per interval.",
            ),
            "summary": Output(
                measures="How many events, their rate per minute, and the median, IQR and near-median share of the "
                "intervals between their starts.",
                units="`count`, `rate_per_min` in `1/min`, times in `s` and a share.",
                resolution="One row.",
            ),
        },
        use="How often events occur and how steady their spacing is, such as coughs, syllables or breaths.",
        limits=(
            "The rate is over `observed_s`, the length of the stretch looked at; without it the rate is missing, "
            "never over the time between the first and the last event.",
            "With fewer than two events there is no interval: the median, IQR and near-median share are missing, "
            "not 0.",
            "`tolerance_s` has no default; state how far from the median counts as near.",
        ),
        backends=_NO_MODEL,
    ),
}
"""What each `signal.*` task gives you, by task name."""
