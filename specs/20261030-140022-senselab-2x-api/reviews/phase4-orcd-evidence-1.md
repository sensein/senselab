# Phase 4 ORCD evidence 1: Tasks 14, 16 and 17

Campaign `4b5-owed-25cb8f90`, product `25cb8f90f570f4fb2254e6e983921bc28d6bc727`, 1.x reference alpha
`c4bb902b71725dd758dfad92b9f6fc182c71fef6`.

| Job | Step, tier | Result |
|---|---|---|
| 33188284 | ssl, H100 | 113 tests: 105 passed, 8 skipped |
| 33188285 | classify, H100 | 182 tests: 171 passed, 11 skipped |
| 33188286 | classify, CPU | 177 tests: 166 passed, 11 skipped |
| 33188287 | enhance, H100 | 219 tests: 209 passed, 8 skipped, 2 failed (`test_brouhaha_frames_parity[cpu]` and `[cuda]`) |

## Recorded batch invariance

The step jobs write a pass or fail per `test_batch_invariant` case and no binding. The bindings in the packaged
catalogue's `batch_invariance` were derived from the product at the campaign SHA: backend version, catalogue model
revision, `backend_params_digest` of the backend's default params and, for a host backend, `uv.lock`'s `file@1`
digest. An isolated backend's lock digest was read from the campaign's env record and equals the digest of its
`data/env_locks/` file. `device` is the device the backend ran on: `yamnet` declares only `cpu`, so its run on the H100
node is recorded as `cpu`.

| Backend | Job | Case |
|---|---|---|
| `audio.embeddings/transformers` (wav2vec2) | 33188284 | passed |
| `audio.classify/transformers` (AST) | 33188285 | passed |
| `yamnet` | 33188285 | passed |
| `sepformer` | 33188287 | passed |
| `brouhaha` | 33188287 | passed |

The `labels.membership/numpy` case also passed in 33188285; it is not recorded here.

A change to a backend's version, model, params, lock or the senselab `uv.lock` leaves its record unmatched, and the
backend is unbatched until a new run is recorded.

## Brouhaha 1.x harness failure

The token reached the 1.x parent: it fetched the gated files. 1.x stages the model with `revision=<commit>`, which
writes `snapshots/<commit>/` and no `refs/`, then runs its worker offline with `Model.from_pretrained(<id>)`, which
reads `refs/main`. The campaign's `hf/hub/models--pyannote--brouhaha` held the snapshot and no `refs/` directory, so
the worker found nothing in the cache. The 2.x side loads by the commit and was not affected. The golden script now
stages the pinned commit and writes `refs/main` before the 1.x call (`pin_main_ref`), and `step-enhance.sh` exits 2
when `HF_TOKEN` is unset.
