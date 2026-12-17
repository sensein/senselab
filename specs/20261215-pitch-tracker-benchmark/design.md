# Pitch-tracker benchmark: design

Code: `benchmarks/pitch_trackers/`. Purpose: choose the default f0 method of senselab 2.x `audio.voice_features`
by frame-level accuracy against laryngograph-derived reference pitch, not by parity with 1.x.

## Why

1.x narrows Praat's range from a wide pass (percentile rule). It halves or unvoices real brief excursions outside the
narrowed range (`.superpowers/sdd/phase-4/briefs/pitch-check-1x.md` §4). The 2.x widening to the wide pass's extremes
(`m = 1.2`) admits the wide pass's octave errors: on 60 LibriSpeech utterances `std_f0` moved by +7.8% at the median
and 101% at p90 (`task-13-review.md`, fix round 4, P4-1). Neither has been measured against a reference.

## Data

| corpus | speakers | reference | source |
|---|---|---|---|
| PTDB-TUG | 10 F, 10 M, 236 sentences each | RAPT on the high-passed laryngograph, 32 ms window, 10 ms hop (report §6) | SPSC TU Graz, `SPEECH_DATA_ZIPPED.zip` (md5 and sha1 published beside it) |
| Keele | 5 F, 5 M, one passage each | laryngograph autocorrelation, 25.6 ms window, 10 ms hop; negative values (corrupt or no speech) excluded | Zenodo record 3920591, `KEELE.zip` (md5 in the record) |

Both are read from their archives (inode caps on scratch). The original Keele mirror
(lost-contact.mit.edu, KTH) did not answer on 2026-12-15 from either a laptop or ORCD.

## Frame times

- Reference frame i sits at `i * 10 ms + offset`. The offset is measured per corpus: Praat autocorrelation on the
  laryngograph channel (1 ms step), shift in [-30, +30] ms minimising the median absolute cents against the reference.
- Each tracker reports its library's own frame times. `bench.py selfcheck` measures each tracker's lag on a
  synthetic 100-400-100 Hz glide; the results file reports it. Local smoke (macOS, 2026-12-15): Praat ac, pYIN,
  SwiftF0 and FCPE 0 to 1 ms; torchcrepe 2 to 3 ms; Praat cc 8 ms. Praat cc is therefore not used on the
  laryngograph.
- FCPE's frame k is labelled `k * hop` (the tracker's `arange * hop`). The mel window of that frame is centred 5 ms
  later (an impulse at 0.505 s peaks in frame 50's mel), which the Task 13b review took for a 5 ms early label. It is
  not: on glides of 300 Hz per second (100-400, 400-100 and 200-500 Hz) FCPE's f0 at frame k matches the glide at
  `k * hop` (mean absolute error 0.3 to 0.5 Hz) and not at `k * hop` plus or minus 5 ms (1.0 to 2.0 Hz), the model's
  output being aligned to `k * hop`, as the self-check lag of 0 to 1 ms above says. The reference offset is fitted
  from Praat autocorrelation, never from FCPE, so a 5 ms error would not have been absorbed; there is none, and the
  FCPE scores are not affected.
- Tracks are resampled to the reference times: voicing and confidence from the nearest frame, f0 interpolated in log
  frequency between two voiced neighbours.

## Methods

All trackers read 16 kHz mono (soxr VHQ), the rate `audio.voice_features` runs Praat at.

| run | rule |
|---|---|
| praat_1x | wide ac pass 50-600 Hz at 5 ms, then ac over the 1.x narrowed range (alpha c4bb902b `extract_pitch_values`, `extract_pitch_descriptors`) |
| praat_wide | ac 50-600 Hz |
| praat_default | ac 75-600 Hz (Praat's standard floor) |
| praat_minmax_m1.2 | 2.x `derive_range` (praat backend 2): the 1.x range widened to wide-pass min / 1.2 and max * 1.2 |
| praat_p1p99_m1.2 | the same with the wide pass's 1st and 99th percentiles |
| praat_wide_ojc0.7, _ojc1.0 | ac 50-600 Hz, octave-jump cost 0.7, 1.0 (default 0.35) |
| praat_cc_wide | cc 50-600 Hz |
| pyin | librosa, 50-600 Hz, 10 ms hop, frame 1024 (two periods of 50 Hz) |
| crepe_full, crepe_tiny | torchcrepe, 50-600 Hz, viterbi, periodicity median over 3 frames, threshold 0.21 |
| penn | FCNF0++ checkpoint, 50-600 Hz, viterbi, `center="zero"`, periodicity threshold 0.065 |
| swiftf0 | ONNX, 50-600 Hz, confidence threshold 0.5 (CPU only: the package hardwires the CPU provider) |
| fcpe | torchfcpe bundled model, `local_argmax`, threshold 0.006; its 50-600 Hz is not applied (post-processing only upstream) |

Voicing thresholds are each package's documented default. For trackers with a confidence the results also give the
voicing error at the best of a fixed threshold sweep (an oracle, labelled as such). pYIN's own decision is an HMM, so
its swept thresholds on `voiced_prob` are a different rule.

torch is 2.11.0, not senselab's 2.15.0: penn's dependency `torbi` ships compiled kernels up to torch 2.11.
torchaudio is pinned to 2.11.0, its pair: torchaudio 2.11.1 (released with torch 2.15.0, declaring only `torch>=2.11`)
failed to load against torch 2.11.0 on ORCD (`libtorchaudio.so: undefined symbol:
torch_exception_get_what_without_backtrace`, campaign 25b48606); `tests/lock_test.py` holds the pair.
torbi 1.3.3 and later ship Linux wheels only for manylinux_2_34; ORCD nodes run Rocky 8 (glibc 2.28), so the first
env job failed to resolve (`uv pip sync`, job 33200642). On ORCD every Python step therefore runs in
`python:3.13-slim-bookworm` (glibc 2.36), pinned by digest, under apptainer (`--nv` for the GPU tier).

## Metrics

Per run, corpus and sex (F, M, all); each is a ratio of counts summed over recordings:

- GPE: frames voiced in both with |f0/ref - 1| > 20%, over frames voiced in both.
- FPE: mean |cents| over the non-gross frames voiced in both.
- VDE = false voiced + false unvoiced, over all scored frames; both parts also reported.
- Octave: f0/ref within 10% of 2 or of 0.5, over frames voiced in both.
- Excursions: reference stretches voiced throughout that move by more than 40% within 150 ms; GPE and false
  unvoiced on those frames.
- Cost: tracking seconds per audio second (model build and a 1 s warm-up excluded; CUDA synchronised), build time,
  peak RSS of the process and peak CUDA allocation. Each (tracker, device, corpus) is its own process. torchcrepe
  and penn run 64 frames per forward pass on CPU and 512 on CUDA: crepe full held about 35 MB of RSS per batched
  frame on CPU (17.7 GB at 512, 2.8 GB at 64; macOS, 8 s of noise) and ran no faster with larger batches.

Intervals: 95% percentile bootstrap over speakers (2000 replicates), resampled within sex. Keele has 5 speakers per
sex, so its intervals are wide.

CPU timing of the neural trackers uses the first 5 PTDB recordings per speaker (100) and all of Keele; their CPU
accuracy rows cover that subset only.

## Child speech

No public child-speech corpus with laryngograph or EGG reference pitch was found (2026-12-15). Nearest: the
Saarbrücken Voice Database (CC-BY-4.0, raw EGG, sustained vowels and one sentence, mostly adult; no reference f0
track), the LDC Child Subglottal Resonances Database (LDC2022S02; ages about 7-17, subglottal accelerometer, not EGG;
LDC licence) and Bridge2AI-Voice pediatric (derived features only, credentialed access).

## FCPE studies (owner decision 2026-12-16: FCPE for pitch, Praat for the rest)

Code: `fcpe_study.py`, on full-corpus FCPE runs on CPU (`TIER=fcpe-study`).

- FCPE's confidence is the peak of its latent; a frame is voiced where it exceeds the threshold (upstream masks at
  `<=`). The threshold minimising VDE on PTDB-TUG is chosen from `fcpe_study.thresholds` and scored, with the default
  0.006, on Keele (held out) and PTDB-TUG, with the speaker bootstrap above.
- Praat range: (i) 1.x narrowing of a wide ac pass; (ii) [p1 / m, p99 * m] of FCPE's voiced f0 at the chosen
  threshold, clipped to 50-600 Hz, for m in {1.0, 1.1, 1.2}; a recording with no voiced FCPE frame falls back to (i).
  m is chosen by minimum Praat GPE on PTDB-TUG. For each range: Praat ac f0 (5 ms) against the laryngograph, and 1.x
  local jitter, local shimmer (`To PointProcess (periodic, cc)`) and mean HNR (`To Harmonicity (cc)`). The change
  from (i) to (ii) is reported as median and p90 relative change and the count of recordings above 10%; HNR also
  in absolute dB, since relative change of a dB value near 0 is unbounded.
