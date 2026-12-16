# Phase 4 ORCD evidence 1: Tasks 14, 16 and 17

Campaign `4b5-owed-25cb8f90`, product `25cb8f90f570f4fb2254e6e983921bc28d6bc727`, 1.x reference alpha
`c4bb902b71725dd758dfad92b9f6fc182c71fef6`.

Each row is `<sha> <job id> <summary>`.

| Sha | Job | Summary |
|---|---|---|
| `25cb8f90f` | 33188284 | ssl, H100: 113 tests, 105 passed, 8 skipped |
| `25cb8f90f` | 33188285 | classify, H100: 182 tests, 171 passed, 11 skipped |
| `25cb8f90f` | 33188286 | classify, CPU: 177 tests, 166 passed, 11 skipped |
| `25cb8f90f` | 33188287 | enhance, H100: 219 tests, 209 passed, 8 skipped, 2 failed: both `test_brouhaha_frames_parity` cases, the 1.x worker found no model (the harness fault below) |
| `61118781e` | 33193897 | enhance, H100: same two failures; the `refs/main` pin alone was not enough |
| `fab16fc0a` | 33195708 | enhance, H100: 219 tests, 1 failed. `[cpu]` passes. `[cuda]` differs by up to 4.5e-4 against rtol 1e-6, but its 1.x reference had run on cpu (bitwise equal to the cpu golden), so the figure is 2.x cuda against cpu |
| `4a07d99e3` | 33199761 | enhance, H100, 1.x reference checked to run on the device it records: 219 tests, 8 skipped, none failed (verdict pass), `HF_TOKEN` read from the token file. The 1.x worker saw cuda for `cuda` and not for `cpu` (`worker_cuda` true and false), so `[cuda]` is 1.x cuda against 2.x cuda within the run-config threshold |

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

Job 33188287: 1.x returned no Brouhaha frames in both parity cases. The token reached the 1.x parent, which fetched the
gated files into the campaign's hub cache. The 1.x worker runs offline in its own venv (pyannote 3,
`huggingface_hub` 0.23) and calls `Model.from_pretrained(<id>)`. That call reads the cache directory `PYANNOTE_CACHE`
(default under the home directory, where nothing was staged) and loads the ref `main`; 1.x stages by commit, which
writes `snapshots/<commit>/` and no `refs/`. The 2.x side loads by commit from the hub cache and was not affected.

A first fix at `61118781e` pinned `refs/main` only; job 33193897 failed the same two cases with the same message, and
the hub cache then held `refs/main`. What remained was the cache directory: `~/.cache/torch/pyannote`, which
`PYANNOTE_CACHE` defaults to, did not exist. `offline_load_of` in
`benchmarks/golden_1x.py` writes `refs/main` and sets `PYANNOTE_CACHE` to the hub cache; the golden stages the pinned
commit and calls it before the 1.x call. `step-enhance.sh` exits 2 when `HF_TOKEN` is unset.

## The 1.x cuda reference

In 33195708 the 1.x parent's picker saw no CUDA and built only the cpu brouhaha venv; its worker falls back to cpu
without saying so, and `scene-cuda.json` was bitwise equal to `scene-cpu.json`. The golden now forces the torch index
for the device (the newest index its torch pin has wheels for, for cuda), probes the venv's `torch.cuda.is_available()`,
refuses a mismatch (`require_worker_device`) and records `worker_cuda`; the parity case asserts the record.
