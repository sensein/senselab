# How a sung or held note goes: `signal.track_movement`

Point 2 of [#1123](https://github.com/sensein/senselab/issues/1123): the part of 1.x `triage/voice_phonation.py` that
measures. 1.x does it in one step, together with rules on the task that was asked for. 2.x has a chain of tools, of
which one is new.

| 1.x | 2.x |
| --- | --- |
| level of 80 to 4000 Hz in 40 ms frames | `signal.filter`, `signal.envelope` |
| holds: 10 dB over the quietest 100 ms; a fall under 0.25 s is no break | `signal.activity` |
| extent: holds at most 2 s apart, and the breaks between them | `signal.spans`: `merge_gaps`, then `subtract` |
| pitch, from Praat, with octave jumps repaired | `audio.voice_features` (FCPE); jumps show as `largest_step` |
| glide: rise and fall over the extent, in semitones, without steps over 9 | `signal.track_movement` |
| spread of the pitch in windows of 0.5 s | `signal.track_movement` over spans of 0.5 s: `lowest` and `highest` |

How far a hold reaches comes from the level, so a rough, breathy, or creaky voice is part of it with or without a pitch.

## Choices

- **Rise is from a value to a later one.** The highest less the lowest value does not tell a rise from a fall, and a fall
  followed by a rise has both.
- **A movement across a gap counts.** A glide goes on while the voice breaks off, and the pitch after the break says how
  far it got. `measured` says how much of the span had no reading. A caller who wants each stretch alone gives the
  stretches as spans.
- **`readings` is an output of its own.** Its share and its count have the unit `1`, and a tool that reads the columns of
  `movement` would take them for values of the track.
- **No limit is on by default.** `smooth_s` and `max_step` depend on the track. 1.x uses a median of 5 frames of 10 ms
  and a step of 9 semitones, which is under an octave and over what a voice moves in 10 ms.
- **The levels in the example are those of 1.x**: 10 dB, 0.25 s, 2 s, and 80 to 4000 Hz. 1.x states that the 0.25 s is
  not fitted between 0.15 and 0.4 s. They are arguments of the tools, not defaults.

- **Movements add up across a step that `max_step` leaves out**, as in 1.x. A pitch that sinks from 220 to 147 Hz five
  times, with a jump back up each time, has a fall of 34.9 semitones, while it spans 7. A step across a gap is left out
  too when it is over the limit: 110, 115, gap, 215, 220 Hz rise by 1.2 semitones with `max_step=9`, and by 12 without.

## Compared with 1.x

1.x is `measure_phonation` of branch `alpha` with the profile `adult_clinical_speech`, without the enhanced and residual
signals and without words. 2.x is the example of the page, with `max_step=9`. The made signals are 16 kHz, have 1 s of
noise at -60 dBFS on both sides, and are ten harmonics that fall as 1/k. The recording is
[Female-vibrato-1.wav](https://commons.wikimedia.org/wiki/File:Female-vibrato-1.wav) (CC0, SHA-256 `b023f009...`), mixed
to one channel at 16 kHz. Times are in seconds; rise and fall are in semitones.

| Signal | Holds, 1.x | Holds, 2.x | Rise and fall, 1.x | Rise and fall, 2.x | Voiced, 1.x | `measured`, 2.x |
| --- | --- | --- | --- | --- | --- | --- |
| steady, 150 Hz, 1 to 4 | 1.00-4.01 | 0.98-4.02 | 0.01, 0.02 | 0.03, 0.10 | 1.00 | 1.00 |
| break of 0.5 s, 2.5 to 3 | 1.00-2.51, 3.00-4.51 | 0.98-2.52, 2.98-4.52 | 0.01, 0.01 | 0.03, 0.03 | 1.00 | 0.99, 0.99 |
| break of 0.15 s | 1.00-4.16 | 0.98-4.17 | 0.02, 0.01 | 0.05, 0.05 | 1.00 | 0.95 |
| glide, 110 to 220 Hz | 1.00-4.01 | 0.98-4.02 | 11.83, 0.00 | 11.84, 0.00 | 1.00 | 0.99 |
| vibrato, 220 Hz, 1 semitone each way, 5.5 Hz | 0.99-4.01 | 0.98-4.02 | 1.84, 1.85 | 1.93, 1.93 | 0.99 | 0.99 |
| creak, 40 uneven pulses a second | 0.99-4.01 | 0.98-4.01 | 5.68, 5.68 | none | 0.92 | 0.00 |
| noise only | none | none | none | none | 0.00 | none |
| sung note with vibrato, 9.5 s | 0.40-9.48 | 0.39-9.49 | 1.59, 8.35 | 2.14, 8.34 | 0.92 | 0.94 |

- Creak: 1.x takes the 600 Hz resonance of the pulses for the pitch and reads a movement from it. 2.x has no pitch there,
  so the movement is NaN and `measured` is 0. The hold is the same in both.
- Sung note: the rise is 1.59 semitones in 1.x and 2.14 in 2.x, as the pitch trackers differ. FCPE keeps the quiet tail
  of the note, which Praat drops. The last 0.2 semitones of it are doubtful.
- An RMS window makes a break shorter by about its own length: with 0.1 s the break of 0.5 s reads 0.41 s, and with the
  0.04 s of the example it reads 0.47 s.
- A note that fills the recording is its own quietest moment, so no hold is found. That is so in 1.x too.
- One recording and seven made signals show that the two agree. They do not say how well either finds the holds of
  patients.

## Left to a pipeline

These are decisions of 1.x on a task that was asked for: the direction a glide should have, the 6 semitones it must
cover, the mismatch and review flags, and the words that turn a hold into speech. The breath before the note, the hum
guard, and the end of a note at a microphone shutoff have no counterpart in the chain yet.
