# Brouhaha frame times

`audio.scene_quality/brouhaha` labels frame `k` with the step-wide cell centred on the middle of the frame's
receptive field, `k * 270 + 495.5` samples at 16 kHz, clamped to the audio.

## Basis

- The model reports `receptive_field` with start 0, step 270 and duration 991 samples, and its output `sliding_window`
  is start 0, duration 991, step 270. pyannote's frame `k` is the segment `[start + k * step, + duration)`; its middle
  is `k * 270 + 495.5`.
- The SincNet front end has no padding, so frame `k`'s convolutional features read `[k * 270, k * 270 + 991)`.
- 1.x labelled row `k` `[k * 270, (k + 1) * 270)`, 495.5 samples (31 ms) before the frame's middle.

## Measurement (CPU, pinned checkpoint, two clips)

ORCD job 33788383, run from `2bf3441e8`, summary lines `A vad: frames=149 ... centroid[-1500,2500]=620`, `A snr: ... =504`, `A c50: ... =504` and `B vad/snr/c50: ... direction-averaged median 1836/325/234 ... n=24`. The clips are `src/tests/data_for_testing/had_that_curiosity.wav` (3.4 s) and `src/tests/data_for_testing/english_conversation_higgs_audio_v2.wav`, each resampled to 16 kHz mono.

Offsets are in samples from `k * 270`; 495.5 is a frame centred on its receptive field, 0 is a frame at its start.

| Probe | vad | snr | c50 |
| --- | --- | --- | --- |
| A. Centroid of the mean `\|d output_k / d input\|` profile over 149 frames | 620 | 504 | 504 |
| B. Segment middle minus the response's centre of mass, speech and its time reversal on a noise floor, n = 24 | 1836 | 325 | 234 |

Probe A agrees with the library's convention for all three outputs. Probe B does not agree across outputs: the
bidirectional LSTM smears the vad response (1836) and the snr and c50 responses sit below 495.5. B is not used for the
ruling.

## Effect

Rows are no longer start-aligned, so they no longer tile the audio: the first starts at 360.5 samples. Rows near the
end clamp to the audio's end and may have zero width. Times shift by 495.5 - 135 = 360.5 samples (22.5 ms) later than
the 1.x labels. The backend version is 2.

The GPU batch-evidence row for this backend was recorded with the start-aligned labels and is refreshed at the exit run.
