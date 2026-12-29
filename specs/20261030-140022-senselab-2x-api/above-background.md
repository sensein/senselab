# How far a sound stands out: `signal.above_background`

Two points of [#1123](https://github.com/sensein/senselab/issues/1123): the height of an event over the background
around it (1.x `triage/task_events.py`, `local_snr_db`) and short knocks and clicks (1.x `triage/background_model.py`,
`impulses_of`). Both need a level less its own running background. That tool was missing; the rest is a chain of tools
that exist, shown in the example of the page.

## Choices

- **The background is a percentile in a window around each sample.** 1.x takes one for each event, from 2 s before it
  to 2 s after it. A track serves events, knocks, and any other tool that reads a track.
- **`within` says where the background is read.** 1.x leaves every event out of it. Without that, a tone of 0.8 s in
  every second reads 5 to 7 dB above the background in place of 33 dB, with the 20th percentile over 4 s. Every input
  of a tool has to be given, so it is the spans to read and not the spans to leave out: `signal.windows` gives the
  whole recording, and `signal.spans` takes the events out of it.
- **No lower limit.** 1.x never takes a background below the floor of the recording. In a stretch much quieter than
  the rest the heights are larger here when that floor is higher.
- **Digital silence is no background.** A sample at the lowest level has no level. It stays there, which
  `signal.activity`, `signal.summarize`, and `signal.track_movement` take for no level. A series holds no NaN and no
  infinite value, so there is no other missing value.
- **A window without a background** takes a value on the straight line between the nearest ones. A channel with a
  level but no background at all is refused.
- **A window longer than twice the track is read as twice the track**, which holds all of it around every sample. The
  step would else grow with the window until one point stood for the whole track.
- **Uneven steps.** The window is read at 200 points or fewer. With even steps a level that swings 100 times a second,
  as that of a 50 Hz hum, was 17 dB off, as each step met the same point of the swing. One point is read at a place in
  each step that follows the golden ratio, which has no period.

## The grid against every sample

Root mean square of the difference in dB, and the value that 1 % of the samples exceed. Speech is 30 s of [Apollo 8
liftoff](https://commons.wikimedia.org/wiki/File:Apollo_8_liftoff.ogg) with five made knocks; knocking is [Knocking on
wood or door](https://commons.wikimedia.org/wiki/File:Knocking_on_wood_or_door.ogg). Both are in the public domain.

| Level | Sound | Window, percentile | 50 points | 100 | 200 | 400 |
| --- | --- | --- | --- | --- | --- | --- |
| 40 ms | speech | 4 s, 20 | 0.45, 1.78 | 0.36, 1.75 | 0.16, 0.53 | 0.08, 0.30 |
| 40 ms | speech | 4 s, 50 | 0.59, 2.00 | 0.42, 2.59 | 0.22, 0.75 | 0.12, 0.33 |
| 40 ms | knocking | 4 s, 20 | 0.36, 0.83 | 0.18, 0.37 | 0.12, 0.30 | 0.09, 0.33 |
| 40 ms | knocking | 4 s, 50 | 2.75, 5.73 | 1.72, 5.68 | 0.58, 2.24 | 0.42, 1.87 |
| 2 ms | speech | 0.5 s, 50 | 0.57, 1.66 | 0.34, 0.97 | 0.26, 0.80 | 0.13, 0.40 |
| 2 ms | knocking | 0.5 s, 50 | 0.69, 2.42 | 0.39, 1.29 | 0.28, 0.96 | 0.14, 0.56 |

Where the background itself jumps, the percentile changes by tens of dB within a few samples, and the grid can be off
by as much for a moment: 5 dB at the start of a noise 20 dB louder, and 20 dB at the start of a dense row of knocks.

## The settings of the example

- **4 s and the 20th percentile between the sounds** are those of 1.x (2 s on each side), which it fitted on its own
  recordings. They are arguments, not defaults. The sounds are found first with the median, as the median follows a
  step in the noise at once, while the 20th percentile follows it 1.2 s later and the louder noise reads as a sound
  until then.
- **15 dB, and 0.03 s between two knocks** are those of 1.x, which says they are not fitted. The end at 6 dB lies
  between the 15 dB and the noise of the level, a few dB in windows of 2 ms.
- **2 ms** is that of 1.x: shorter than a knock, and longer than a period above 1000 Hz. The high-pass at 1000 Hz
  stands for the pre-emphasis of 1.x.
- **0.5 s with a limit of 0.1 s.** The start of a dense row of pulses reads as a sound of about a quarter of the
  window: 42, 126, and 258 ms for windows of 0.2, 0.5, and 1 s. The limit has to be under that, and over the length of
  a knock. Nine knocks on wood last 48 to 164 ms in a window of 0.5 s, and eight of them less than 0.1 s. With 0.2 s,
  as in 1.x, no limit does both: 0.03 s leaves out the starts and all nine knocks, and 0.06 s keeps both.

- **0.01 s of rise.** `signal.activity` gives the time from the start of a span to within 1 dB of its highest value as
  `rise_s`, and `signal.select_rows` keeps the spans up to the limit. The table says why it is not the 5 ms of 1.x. The
  knocks on wood take 1.1 to 15.6 ms, and the made ones 1.2 to 2.5 ms. No limit parts the wood from the conversation:
  8 ms keeps 6 and 7 of them, 9 ms 7 and 8, 12 ms 7 and 11, and 16 ms 9 and 17.

| Sound | Found without a limit | Up to 5 ms | Up to 10 ms |
| --- | --- | --- | --- |
| twelve made knocks | 12 | 12 | 12 |
| conversation, 21 s, without a knock | 27 | 5 | 9 |
| knocking on wood, 6 s | 9 | 3 | 7 |
| Apollo 8 liftoff, 132 s | 295 | 243 | 257 |

## Compared with 1.x

1.x is branch `alpha` with the profile `adult_clinical_speech`, without the residual signal. The made signals are 16
kHz: tones of 300 Hz with six overtones, in noise at -60 dBFS. Events are given to both. Heights are in dB.

| Events | 1.x | 2.x, background between the events | 2.x, over the whole recording |
| --- | --- | --- | --- |
| three of 0.5 s, 6 s apart | 33.3 each | 33.4 each | 33.4 each |
| the same tone, noise 20 dB louder from 10 s | 33.3, 33.3, 13.8, 13.9 | 33.4, 33.4, 13.7, 13.8 | 33.4, 33.4, 13.7, 13.7 |
| 0.8 s in every second, twelve times | 33.2 to 33.3 | 33.2 to 33.5 | 5.4 to 7.4 for eight of them |
| one of 8 s | 33.3 | 33.5 | 33.3 |
| in a stretch 26 dB quieter | 33.5, 59.2 | 33.4, 59.4 | 33.4, 59.4 |

Knocks: made ones are a decay of 30 ms at 1500 Hz. The number found, and how many of them are true.

| Sound | True | 1.x | 2.x |
| --- | --- | --- | --- |
| three in quiet | 3 | 3 | 3 |
| one in quiet, one in a tone | 2 | 2 | 2 |
| a row of pulses, 83 a second | 0 | 0 | 0 |
| one in quiet, one in noise 26 dB louder | 2 | 0 | 2 |
| five in 30 s of radio speech | 5 | 5, 4 true | 8, 5 true |
| conversation, 21 s, without a knock | 0 | 4 | 9 |
| knocking on wood, 6 s | not labeled | 11 | 7 |
| Apollo 8 liftoff, 132 s, as it is | not labeled | 21 | 257 |

- In speech and in the noise of a launch most of what 2.x finds is no knock. 1.x measures the rise from 3 dB above the
  background, in at most 5 ms, and finds less there. It also misses true knocks in noise.
- On wood, both find the same five knocks and a click at 4.08 s. 1.x has two more within 20 ms of the start and at
  2.26 s, and misses the knock at 4.64 s. 2.x leaves out the one at 0.76 s, as it reads over 0.1 s long, and those at
  2.46 and 4.43 s, as they rise in over 0.01 s.
- No recording has labels, so this says where the two agree and not how well either finds the knocks of a room.

## Time and memory

An hour at 16 kHz takes 7.7 s of processor time with a window of 0.5 s, and 1.5 s with 4 s. The peak is 1.0 GB over
the 230 MB of the track.

## Left to a pipeline

The limits of 1.x for a clear (16 dB), a faint (10 dB), and an absent event, and the frames of knocks that it leaves
out of an event and of the background.
