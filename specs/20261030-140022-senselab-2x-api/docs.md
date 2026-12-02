# Documentation and example data (P-41)

The docs are senselab's public explanation and the running view of 2.x implementation work.
Every PR gets a preview.

## Audiences and structure

The docs follow the Diátaxis split (tutorials, how-to guides, explanation, reference), entered from
three audience paths that share the same pages:

| Audience | Starts from | Needs |
|---|---|---|
| **Scientists** | a research question (`use-cases.md` §1) | which pipeline answers it, what each measure means, quality control, provenance and reproducibility, how to cite |
| **Clinicians** | a measure or a finding | what it captures and what it misses, quality and limitations, listening and visual examples, license and privacy constraints. Results come first; code comes second |
| **Engineers** | an API or an extension point | reference generated from declarations, adding a task, backend, dataset adapter or substrate, execution on a laptop and on Slurm, contributing (`engineering.md`) |

- **Reference** is generated from the task, backend and profile declarations (design §4.10):
  schemas, default models, stacks, license records. It cannot drift
  from code.
- **Tutorials and how-tos** are the use-case pipelines (`testing.md` §4) rendered as pages. They
  are tested by construction.
- **Explanation** pages come from the specs: concepts, identity and reuse policy, the flywheel
  roadmap. Rationale stays in `specs/` (P-21) and is linked.
- **Prose standard:** P-31, reviewed in CI by the prose model.

## Rich examples on public data

- Each example is a senselab pipeline run on a **public dataset subset**. It shows outputs
  (tables, plots, and audio or video snippets where the license allows) with a provenance link.
  Examples are executed, never hand-written.
- Datasets are drawn from the verified open sets in `benchmarks.md`. Candidates:
  - LibriSpeech, AMI, CREMA-D, PVQD and COUGHVID for speech and voice;
  - PTB-XL and MIT-BIH for ECG;
  - Sleep-EDFx and Capture-24 for sleep and actigraphy;
  - GazeBase for eye tracking.

  Each dataset's terms apply. For example, Capture-24 forbids re-identification, and some sets
  allow publishing aggregate results only. The license policy (P-23) is checked when the docs are
  built.
- **Where examples run:**
  - CPU examples run on small subsets during every docs build.
  - GPU examples run on ORCD on a schedule (`testing.md` cadence). Their outputs are published as
    versioned artifacts with provenance, which the docs reference. They are never committed.

## Showing implementation progress

- **Every PR gets a preview.** A 2.x PR's preview is at `sensein.group/senselab/2x/pr-<N>/`, from
  `2x-docs-preview.yaml`, kept separate from the 1.x previews. 2.x extends it from the pdoc API
  reference to the full site.
- **A generated "2.x status" page** shows:
  - each task's state, read from the registry: declared, implemented, ported, or benchmarked;
  - phase exits met;
  - the consolidation inventory (P-37);
  - the migration ledger marks (P-39);
  - open review-register items.
- **Each page carries a status badge**: available in 2.x, 1.x only, or planned.

## Data policy: toy fixtures versus pulled data

**In the repository**
- **Toy fixtures only.** They are for logic and contract tests.
- **Prefer generators over files.** Synthetic tones, noise, chirps, simulated ECG and
  accelerometry are generated in code, so they take zero bytes and the tests can be parametrised.
- **Committed files** are tiny, public-domain or CC0 clips, each with a license record.
- **Budget (design call):** at most 256 KB per file and 2 MB in total, checked in CI.
- **Moves out of the repo:** today's 16 MB `data_for_testing/`, notably the 10.7 MB mp4 and the
  1 MB WAVs, moves to pulled data. Its fixtures are replaced by generators where possible.

**Pulled at build or test time, never committed**
- **Data manifests:** versioned YAML files (`name`, `version`, source URL and mirrors, `sha256`
  per file, license record, terms, subset spec). They live beside their consumers (`docs/`,
  `benchmarks/`, use-case tests).
- **One fetch implementation** serves docs, benchmarks and use-case tests (P-37):
  `senselab data fetch <manifest>`.
  - It downloads into a content-addressed cache outside the repo and verifies every hash.
  - It refuses a mismatch and accepts a mirror only on a matching hash.
  - A cache hit trusts a blob without reading it only if it is a regular file whose recorded stamp
    (size, inode) still matches; any other blob is re-hashed. A full re-hash is opt-in (`--verify`), so a
    cached fetch of a large dataset does not re-read it. Only `--verify` catches a same-size rewrite in place
    (R-321).
  - Manifest paths compare by Unicode canonical caseless match, so two paths a case-insensitive
    filesystem may store as one file are refused.
  - A dataset adapter (P-11) reads the result.
- **Identity:** a pulled file's identity is its content hash, so results computed on it key
  correctly (ADR-002). CI caches by manifest hash.
- **Failure:** an unavailable source fails the build with the manifest entry and the fix. The
  build never silently substitutes other data.

## Phasing

- **Phase 1:**
  - the data manifest and fetch;
  - the fixture budget check;
  - the generators that replace the committed fixtures.
- **Phase 2:** reference generated from declarations; the status page and badges in the PR
  preview; the benchmark harness and its smoke suite, the first consumer of the fetch (H-R49,
  [`decisions-2026-11-01.md`](decisions-2026-11-01.md)).
- **Phase 3 onwards:** each use-case pipeline ported in a phase lands with its docs page and a
  public-data example in the same phase.
- **Phase 5:** the 1.x notebooks are retired once their pages exist.

## Amendment log

- 2026-10-31: cached fetches trust a blob by its recorded stamp; manifest paths compare caseless
  (R-77).
- 2026-11-01: the benchmark harness and smoke suite move to Phase 2 (H-R49, owner decisions of
  2026-11-01); the 2.x preview path is `2x/pr-<N>/`.
- 2026-11-22: the size-mode stamp is size and inode only; mtime and ctime are not compared, because NFS
  serves cached attributes after close (R-321, owner ruling).
- 2026-12-02: senselab-core ships pydra (Apache-2.0) vendored as `senselab_core.vendor.pydra`, its `LICENSE` in the
  wheel and sdist (`license-files`). A user's own pydra is untouched; it shares the `PYDRA_*` variables, pydra's user
  cache directory, providers registered under `pydra.providers` and pydra's logger names (Task 4d-1b).
