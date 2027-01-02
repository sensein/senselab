# ADR-006: Formats, versioning and evolution

**Status:** accepted 2026-10-30; amended 2026-10-31, 2026-11-01.

## Context
Architect review §5 (R-42) found:
- three serialisers in use;
- no canonical serialisation;
- no format version on plans, profiles, provenance or fitted artifacts;
- "a new schema directory per bump" as the only evolution path, which means a full corpus
  recompute.

## Decision
- **Canonical serialisation,** used wherever bytes are hashed:
  - JSON: RFC 8785 (JCS);
  - arrays: little-endian `.npy` version 1.0, C order;
  - tables: Parquet with a fixed writer configuration;
  - text: UTF-8 NFC.

  Output identity (ADR-002) is the hash of this form.
- **Every artifact carries `format: <name>@<major>.<minor>`.** That covers results, logical plans,
  placements, profiles, provenance records, fitted artifacts, store indexes and graph documents.
  - A minor change is additive. A reader given a record of the same major and a later minor ignores the fields it
    does not know at every nesting level and logs the newer minor once. `kernel.formats.reading` is the one place
    that decides it: it scopes the validation, and every `Frozen` under it drops undeclared fields. Under the
    reader's own or an earlier minor an unknown field is corruption (T-FMT).
    - A `Formatted` decides from its own tag; a bare `Frozen` inherits the scope. A parent's minor cannot add fields
      to a nested tagged record without bumping that record's tag.
    - A value read under a later minor carries what the read cost (`Frozen.read_under()`: the tag and the dropped
      `<Type>.<field>` keys). Every later check reads that: a store member whose identity is a digest over its
      fields (context, key) is typed skew (`StoreFormatUnknown`), an evidence record is listed unverified, and a
      `regime`/`oom` payload is typed under the tag its file declared.
    - Writing is strict for the tag. A writer never emits a value whose `format` is not the tag it writes, and a value
      that lost fields is never rewritten: `require_writable` raises `FieldsOfLaterMinor` naming the newer minor
      (`write_row`, `add_evidence`).
  - A major change requires a migration.
- **Readers** support the current and the previous major version.
- **Migrations are declared tasks** (`migrate:<name>@<from>→<to>`). They are run lazily on read, or
  in bulk as a pipeline, and recorded in provenance.
- **A schema bump no longer implies a wipe.** The store keeps entries whose format is readable. A
  wipe is reserved for an identity change (ADR-002), which creates a new key space.

## Consequences
- 2.x releases can evolve result models without recomputing corpora.
- Every reader needs a migration test from the previous major version.

## Alternatives rejected
- **Wiping on every bump** (1.x `CACHE_SCHEMA_VERSION`). Acceptable for a cache, not for results
  and fitted artifacts that people rely on.

## Amendment 2026-10-31: canonical values and digests (made 2026-10-30 and 2026-10-31)

Adds to the Decision's canonical serialisation; the text rule it first carried is replaced by the
2026-11-01 amendment. Resolves R-105 and R-106 ([`review-register.md`](../review-register.md)); the
findings are in [`reviews/phase1-reattack/canon.md`](../reviews/phase1-reattack/canon.md).

- **The canonical encoders accept an exact-type whitelist.** JSON scalars are exactly `None`, `bool`,
  `int`, `float` and `str`, or a numpy scalar of dtype kind `b i u f U`. Containers are exactly `list`,
  `tuple` and `dict` with `str` keys. Arrays are `numpy.ndarray` of kind `b i u f U`. Everything else
  raises: subclasses, `Enum` members, datetimes, complex, masked arrays. Durable identities never name a
  Python class.
- **One walk, one bound.** Every canonical encoder walks containers through one shared guard: a depth limit
  of 64 containers, a memo for shared containers, and a work budget of 64 Mi characters of JCS text, four
  times the wire's 16 MiB line, so any value a worker can return encodes. A shared DAG (`x = [x, x]` 63
  times) was expanded as a tree (XC-5); under the bound it is refused in about 0.2 s.
  *Amendment 2026-11-10 (R-113).* The bound holds on the read side by a pre-parse scan of the bytes
  (`require_json_depth`: brackets outside strings, 64 containers, root at depth 1) in `jcs_loads`, the wire
  reader and the label-map, measures and provenance readers, not by a parser's recursion limit, which is
  interpreter-dependent (CPython 3.14). Same error classes as before; no format or wire version changes.
- **`jcs_loads` accepts only what `jcs_dumps` writes** (`jcs_dumps(jcs_loads(b)) == b`): a repeated key,
  `NaN`, an overflowing number or any non-canonical spelling is refused (XC-6).
- **A kernel value's canonical form (`value@2`)** is `{"type": <name>, "fields": <fields>}`, each field as
  the value holds it. Every family outside JSON (array, set, path, type, held value, out-of-range integer,
  non-finite float) gets its own one-key token, and a held key starting with `$` gains one more `$`, so no
  two families share an encoding (XC-2: `value@1` compared an array equal to its hash).
- **Canonical equivalences.** This is the one list. Values that differ in Python but are one value here
  share every digest:
  - numbers: `1`, `1.0`, numpy `1`, and `-0.0`, `0.0`, `0` compare by value; arrays write `-0.0` as `0.0`;
  - NaN: every NaN is one value, written as the positive quiet NaN with no payload. `inf - inf` gives
    different sign bits on arm64 and x86 (XC-4), so without this one computation could hash two ways;
  - bools: every nonzero byte of a bool array is `True`, written as 1;
  - text: equal after the canonical text form (2026-11-01 amendment); two keys of one object with one form
    are refused, not merged;
  - containers: a list and a tuple; a set and a frozenset; two set elements with one JCS form are one
    element (XC-7); in `value@2`, any mapping and a `dict` with the same items;
  - paths: one `as_posix()` text;
  - arrays: equal in dtype, shape and canonical values whatever their byte order and layout; a 0-d array
    is never equal to a one-element array;
  - bytes: `bytes` and `bytearray` of the same content.

  The worker wire is transport, not identity: it keeps every value's bits. The result store is identity:
  it writes canonical forms, so a cached output reads back canonical where a fresh one keeps what the
  backend returned.
- **Every digest names a registered tag and states what it hashes; no other digest function exists.**
  There are three, typed by source:
  - `identity_digest(tag, value)` = `sha256(tag || 0x00 || JCS(value))`. No tag is a prefix of another. A
    new kind of identity registers a new tag; changing what an identity covers bumps its tag's major.
  - `file_digest(tag, path)` = the plain sha256 of a file on disk.
  - `npy_digest(tag, array)` = the plain sha256 of the array's canonical `.npy` bytes.

  A file or npy digest's tag is checked, not hashed, so its value equals the published sha256 of the
  content. Hashing serialised data is not reachable through the public API. The import-linter contract
  `digests-are-tagged` forbids hash modules everywhere except the digest module, and `raw-digest-owners`
  names the few owners allowed to hash bytes already in memory.

  **Registered identity tags:** `logical-key@7`, `output@3`, `context@5`, `content-root@2`, `audio@4`, `audio-file@1`,
  `weights@3`, `value@2`, `provenance-id@4`, `data-manifest@3`, `worker-runtime@1`, `fake-output@1`,
  `contract-probe@1`, `prov-activity@1`, `prov-node@1`, `wheel-set@1`, `env-lock@1`, `env-overlay@1`, `launch-env@1`, `vllm-config@1`, `source@1`. **Registered blob tags:** `file@1`, `npy@1`. **Data formats** (a
  `format:` line in a packaged YAML file or in a store entry): `equivalence@2.0`, `equivalence-evidence@1.0`, `retry-policy@1.0`, `catalogue@1.0`, `spdx-licenses@1.0`, and
  `execution-context@2.0` in a store entry's `context.json`; `env-record@1.0`, an env root's `<name>[-<tag>].json`; `senselab-vocab@1.1`, a vocabulary document's
  `owl:versionInfo` (ADR-010).
- **The store is `store@4` and an entry's `result.json` is `result@2.0`,** which adds the fingerprint of the
  context it was written in (R-101, ADR-003). A `result@1.0` entry cannot show which context it belongs to,
  so none is read: `store@4` is a new key space.

## Amendment 2026-11-01: canonical text, readers within 2.x, release versions

Owner decisions D-3, D-4 and D-5 ([`decisions-2026-11-01.md`](../decisions-2026-11-01.md)), and rulings
H-R2, H-R43, H-R47, H-R48 and H-R50 ([`rulings.md`](../rulings.md)).

- **Canonical text: NFC, except text with code points unassigned in Unicode 13.0** (D-3, ruling H-R34).
  Replaces "text: UTF-8 NFC" in the Decision.
  - Text whose code points are all assigned in Unicode 13.0 is put in NFC. Text holding any other code
    point is kept exactly as given and never normalised. It is never refused; only a lone surrogate, which
    is not Unicode, raises.
  - **Why: portability.** NFC is computed from the interpreter's Unicode database, which differs between
    supported Pythons (3.10 has 13.0, 3.12 has 15.0). Unicode's stability policy fixes the NFC of strings
    whose code points are assigned in a given version, but a code point assigned later can change NFC as a
    combining mark: `"a\U0001E08F̣"` normalises one way on 3.10 and another on 3.12 (XC-1, reproduced).
    Plain NFC would give one value different digests on different supported interpreters.
  - **Cost:** two post-13.0 strings equal under a later NFC have two digests. Each digest is the same on
    every interpreter.
  - The allowed code points are a checked-in table generated from Unicode 13.0.0. CI checks that 3.10, 3.12
    and 3.14 normalise every code point in it identically.
  - **Superseded:** H-R33, which refused such text, and the triage premise first given for keeping it (emoji
    in LLM reviews). The reason is portability.
- **Readers support the previous major within 2.x** (H-R50). A 1.x format is not a previous major of a
  2.x one: 2.x reads no 1.x artifact (P-14). Before the first 2.x release a major bump starts a new key
  space and carries no migration (H-R2); the Decision's previous-major readers and migration tests apply
  from the first 2.x release.
- **2.x shares no mutable state with 1.x** (H-R50). Run manifests live under `$SENSELAB_CACHE/2x/`, and
  the result store and data cache hold 2.x formats only, so one cache root can serve both lines.
- **Release versions and tags** (D-5, H-R43). A version is PEP 440 canonical (`X.Y.Z`, `X.Y.ZaN`,
  `X.Y.ZbN`, `X.Y.ZrcN`). A tag is that string or the repository's spelling `X.Y.Z-(alpha|beta|rc).N`, and
  `Version(tag)` must equal the built version exactly. Epoch, local, post and dev segments and a `v` prefix
  are refused. The three distributions pin each other exactly. Until the first 2.x release the release
  gate checks only this grammar, the exact sibling pins, and that each distribution builds and installs
  from `dist/` (design §5).
- **Provenance format: superseded by [ADR-010](ADR-010-w3c-prov.md)** (D-4), implemented in Phase 2. Until
  then:
  - a provenance file is `provenance@2.0`, whose first line is its format record; a record's id is
    `identity_digest("provenance-id@4", ...)` over its content, and `run_id` is required;
  - the reader reads exactly what the writer writes (H-R47): a file without the `provenance@2.0` record is
    refused as a 1.x store, and there is no converter;
  - the entity vocabulary is generic, `artifact` alone (H-R48); a use case adds its types when it ports;
  - the value token families that came from 1.x provenance (`$path`, `$enum`, `$dec`, `$bytes`, `$set`)
    are removed when ADR-010 is implemented.

## Amendment 2026-11-01: retired formats are refused; the 1.x value tokens are removed

Ruling P2-44 ([`plans/phase-2.md`](../plans/phase-2.md)) and ADR-010 as amended; implemented in Phase 2 Task 3c.

- **Before the first 2.x release a major bump has no previous-major reader** (H-R2, P2-44). This replaces
  "Readers support the current and the previous major version" and "Every reader needs a migration test from
  the previous major version" until the first 2.x release. A file of a retired format is refused with a typed
  error that names the format and the migration statement. No reader, converter or alias is written for it
  (P-14). From the first 2.x release the Decision's previous-major readers and migration tests apply.
- **`provenance@3.0`** is the format of a provenance document (ADR-010). It is the document's top-level
  `format`, beside `@context` and `@graph`. The published context maps `format` to null, so a JSON-LD
  processor ignores it. `provenance@2.0`, its JSONL reader and `provenance-id@4` are retired. A file in a
  run's `prov/` that declares any other format is refused with `ProvenanceFormatRefused`.
- **`value@2` has no set, enum, path, bytes or `Decimal` family.**
  - In the `value@2` bullet, "(array, set, path, type, held value, out-of-range integer, non-finite float)"
    becomes "(array, type, held value, out-of-range integer, non-finite float)".
  - *Canonical equivalences* loses three entries: "a set and a frozenset; two set elements with one JCS form
    are one element", "paths: one `as_posix()` text" and "bytes: `bytes` and `bytearray` of the same content".
  - The tag stays `value@2`: every value the encoder still accepts encodes byte-identically (checked on 30
    representative values). Three in-memory digests do change: `BackendSpec` and a `RegularGroup` with a
    `source` (posix text, sorted tuple), and the equivalence digest. None is persisted; each feeds only equality,
    hashing or the in-memory verified key.
- **`FrozenMapping` is the one frozen mapping type.** Removing `FrozenDict` leaves a built `Frozen` value's
  `__dict__` a plain dict: a direct `__dict__` write is not refused, though attribute writes, private-state writes
  and `__setstate__` are. Such a write does not change equality, hash or `canonical_digest`.
  - A value of these families is refused (`NoCanonicalForm`). A kernel value holds a path as its posix text
    (`RegularGroup.source`) and a set as a sorted tuple (`BackendSpec.output_affecting`).
  - The tag stays `value@2`. The encoding of every value the encoder still accepts is unchanged; the change
    is a refusal. The two kernel fields whose type changed enter no persisted address: a recording's identity
    stands a source group as its content root, not its path.

## Amendment 2026-11-03: index-free tolerance paths; observations name their flatten

Phase 2 Task 22f.

- **`tolerance@2.0`.** A tolerance profile's field `path` is index-free: every `[n]` of a flattened output path is
  `[*]` (`runtime.tolerance.index_free`). A field's spreads pool every index of its path, and a comparison judges
  each flattened path by the field of its index-free form, so an output with more turns or segments than any
  calibration item is covered. A path with no field is a disagreement. A `tolerance@1.0` profile (indexed paths, or
  a whole label array as one path) is refused with `ToleranceProfileRetired`, naming the regeneration.
- **`tolerance-observations@2.0`** carries `flatten`, the version of the leaf flattening that wrote it
  (`flatten@2`: numbers, None and numeric arrays as float lists with None where a value is absent, NaN read as
  None; a non-numeric array element by element; anything else as its JSON). `generate` refuses an observation file
  of another format or flatten, naming the file; nothing is upgraded. `tolerance-observations@1.0` files, written
  by `flatten@1` (a non-numeric array as its truncated repr at one path), are all re-measured.

## Amendment log

- 2026-10-30: canonical encoders take an exact-type whitelist; tagged digests; `value@1`.
- 2026-10-31: `value@2` per-family tokens; canonical `.npy` values; one walk and bound (R-105; H9d).
- 2026-10-31: tags bumped for canonical `.npy` and raw post-13.0 text: `output@3`, `audio@3`, `value@2`,
  `logical-key@3`, `context@3`, `weights@3`, `provenance-id@3`, `data-manifest@3` (H-R35; H9d).
- 2026-10-31: canonical text refuses post-13.0 code points (H-R33), then keeps them raw (H-R34).
  Restated 2026-11-01 (D-3).
- 2026-10-31: three typed digest functions; `worker-runtime@1`, `fake-output@1`, `contract-probe@1`
  registered (R-106, H-R36; H9e).
- 2026-10-31: `provenance@2.0` and `provenance-id@4` (R-104; H9c).
- 2026-10-31: `store@4`, `result@2.0` with the context fingerprint (R-101; H9b).
- 2026-11-01: provenance reader reads only `provenance@2.0`; generic vocabulary (H-R47, H-R48).
- 2026-11-01: readers within 2.x; 2.x namespace under the cache root (H-R50).
- 2026-11-09: `scale-result@3.0` replaces `@2.0` (records the derived `probe_items`; `Estimate.warmup_unsettled`); `scale-suite@2.0` replaces `@1` (drops `calibration.probe_items`); `scale-suite@1` is retired (T20R-10d).
- 2026-11-09: `execution-profile@4.0` replaces `@3.0` (drops `calibration.probe_items` and `calibration.resolve_s`, both now derived); `execution-profile@3` is retired, refused with `ProfileFormatRetired` naming both keys. Migration: drop `calibration.probe_items` and `calibration.resolve_s`, set `format: execution-profile@4.0` (T20R-10d).
- 2026-11-01: canonical text restated with its portability reason (D-3); version and tag grammar (D-5);
  provenance sections superseded by ADR-010 (D-4).
- 2026-11-01: `logical-key@3` → `@4`: a `url` or `local` model is keyed by its weights' digest, not its path or
  URL (F1, A I-1). `@4` → `@5`: the model's source leaves the key and is recorded in the execution context
  (F3, H-R56). Both bumped rather than folded, so no earlier key addresses an entry.
- 2026-11-01: `execution-context@1.0` → `@2.0`: `model_source` is recorded and not fingerprinted (F3, H-R56).
- 2026-11-01: new data formats `equivalence@1` (`runtime/data/equivalence.yaml`) and `retry-policy@1.0`
  (`runtime/data/retry_policy.yaml`), each entry carrying its derivation (F1, F4).
- 2026-11-01: new data formats `catalogue@1.0` (`senselab/data/catalogue.yaml`, written `catalogue@1` in the plan; the tag
  pattern needs a minor) and `spdx-licenses@1.0` (`runtime/data/spdx_licenses.yaml`, one derivation per group) (Task 7).
- 2026-11-01: identity tags `prov-activity@1` (an activity's compact PROV-O node without `@id`) and `prov-node@1` (an
  agent's or environment's), and the data format `senselab-vocab@1.0` (`runtime/data/prov/senselab.jsonld`), for
  ADR-010 (Phase 2 Task 3a; rulings P2-5, P2-6, P2-7).
- 2026-11-01: retired formats refused before the first 2.x release (P2-44); data format `provenance@3.0`;
  `provenance@2.0` and `provenance-id@4` retired; `value@2` loses the set, enum, path, bytes and `Decimal`
  families (Phase 2 Task 3c).

## Amendment 2026-11-01: the label map's format

- 2026-11-01: new data format `labels@1.0`, the run's private label map `<run>/private/labels@1.json`
  (ADR-007 amendment, Phase 2 Task 4); a reader reads any minor of `labels@1`.

## Amendment 2026-11-01: backend params in the logical key

- 2026-11-01: `logical-key@5` → `@6`: the key gains `backend_params` (ADR-002 amendment, Phase 2 Task 5b).
- 2026-11-07: `logical-key@6` → `@7`: the key gains `service`, a server backend's attestation (I-8; Phase 3 Task 17).
  New data format `service-entry@1.0`, a service's registry entry `{identity, endpoint}` (ADR-003).

## Amendment 2026-11-01: env builds

- 2026-11-01: identity tag `wheel-set@1`, the sorted `[name, version]` pairs of an env's `*.dist-info` names
  (`EnvHandle.wheel_set`, the context's `wheel_set`); replaces 1.x `venv_environment`'s untagged
  `dependencies_digest` (H-R20). Data format `env-record@1.0`: the current build of one env under its root,
  `{directory, lock_sha, torch_index, python_version, wheel_set}`, replaced by rename under the env's lease
  (Phase 2 Task 9a1).
- 2026-11-01: identity tag `env-lock@1`, the digest of everything a lock is compiled from: the backend's requirement
  specs, the base requirements, the quarantine constraints, the pinned `exclude_newer`, the Python version, the CUDA
  ceiling and the excluded distributions. It replaces the untagged `requirements_sha256`; the 1.x format has no
  reader, and locks are recompiled. A lock's header is `# senselab env lock: <name>`, `# identity-digest: <tag> <64 hex>`,
  `# python:`, `# torch:`, `# torch-index:`, `# exclude-newer:`, `# uv:`, then an optional `# exclude:` and any `# note:`
  lines. Data format `env-lock-inputs@1.0`: `data/env_locks/inputs.yaml`, each value with its derivation.
- 2026-11-01: identity tag `vllm-config@1`, the ordered `vllm serve` arguments of a server's settings (each
  `--flag=value` or switch); the server's attestation carries it as `config_digest`, with the reported engine version
  and the model identity, and the execution context records all three in `driver` (I-8). It replaces 1.x
  `engine_identity` (Phase 2 Task 9b).
- 2026-11-01: identity tag `source@1`, the digest of a declaration's normalised source (docstrings and the `version`
  argument left out) and of its worker module's, taken by `scripts/check_source_digests.py`. Data format
  `source-digests@1`: `data/source_digests.yaml`, written at a release, mapping `task:<name>` and
  `backend:<task>/<name>` to `version` and `digest`; before the first release the baseline is the tree at the
  merge-base with `2.x` (P2-54, Phase 2 Task 19).
- 2026-11-02: identity tag `env-overlay@1`, the digest of an env's overlay: the worker runtime identity and each
  worker module's `[dotted name, file@1 digest]`, sorted. A built env is named by it beside its lock and torch index,
  so an env is never changed once published; another overlay is another build (R-179, Phase 2 Task 34).
- 2026-11-02: identity tag `launch-env@1`, the digest of how a worker or server process is started: its ambient
  variables of a recorded family with its declared variables, sorted `[name, value]` pairs. The context records it as
  `driver.launch_env`. Data format `launch-environment@1.0`: `data/launch_environment.yaml`, the families of ambient
  variables a launched process inherits (linker, TLS, proxy, Hugging Face, GPU, threads, locale, process; GPU and
  threads recorded) and the `never` family (`PYTHON*`, `VIRTUAL_ENV`, `CONDA_*`), each with its derivation. A server's
  attestation adds the observed `served_model` and names its observed entries in `driver.observed` (R-178, Phase 2
  Task 34).

## Amendment 2026-11-01: kernel types of the Phase 2 tasks and their wire forms

- 2026-11-01: data formats `text@1.0` (`PlainText`: canonical text and its content identity, `content:` +
  `value@2` over type token `text`), `transcript@1.0` (a tree of nodes `{text, span?, confidence?, children}`, every
  span integer ns on one clock), `text-spans@1.0` (columnar code-point spans `[start, end)` over a text's content
  identity and length, with label and optional score), `trials@1.0` (row-paired embedding matrices `first`, `second`
  in one `space`, with a bool `same` column) and `metric@1.0` (`{name, value, unit, items}`, `items >= 1`). Task
  ports may also name the ADR-005 protocols `RegularSeries` (implemented by `RegularGroup`, `Audio`) and `Text`
  (implemented by `PlainText`) (Phase 2 Task 11a).
- 2026-11-01: **wire forms.** Every kernel value a port may carry has a wire form: its `model_dump()` with `format`
  set to its tag, arrays sent as worker-wire array references. A `Formatted` type's tag is its format; the signal
  types register `recording@1.0`, `audio@1.0` and `regular-group@1.0` (`kernel.wire.WIRE_FORMATS`). A file-backed
  regular group travels as its samples decoded on the host together with the file's source stamp, so no path
  reaches a worker and the decoder recorded in the context is the one that produced them. A regular group may hold
  samples with the stamp of the file they were decoded from (their shape must match the stamp's channels and
  frames); it is then identified as the file is, by the stamp's content root. A wire form is read by the registered
  type of its tag's name and major version, keeping its `identity` and `anchor` (the host is trusted), so a
  file-backed recording reads back with the file's identity, anchor and samples; only the path is gone. `run_call` sends isolated workers wire forms and host workers the values
  themselves. Outputs are symmetric: an output on a port declared as a kernel type is stored as its wire form (a
  host backend's kernel value is converted) and returned to the caller, fresh or from the store, as the declared
  type read by `from_wire_form`; an output whose tag reads as another type is refused (`OutputTypeMismatch`) before
  it is stored. A `str` passed for a `Text` port is held as `PlainText` (Phase 2 Task 11a).
- 2026-11-01: a source stamp carries `chunk_size` and `chunks`, the per-chunk digests its `content` root is taken
  over (ADR-005 amendment); the signal wire formats become `recording@2.0`, `audio@2.0` and `regular-group@2.0`; an
  `@1` form is refused with `WireFormatRetired`, naming its format and the migration statement (P2-44) (Phase 2 Task
  11b).
- 2026-11-02: `equivalence@1` → `equivalence@2.0` (`runtime/data/equivalence.yaml`, classes of numerics classes per
  backend; `@1` refused with `EquivalenceFormatRetired`); new data format `equivalence-evidence@1.0`, one verify
  comparison per file under a result store's `equivalence-evidence@1/`, named by its canonical digest;
  `senselab-vocab@1.0` → `@1.1`, adding `senselab:verifyFraction`, `senselab:verifySampling` and
  `senselab:verifies` (Phase 2 Task 21).
- 2026-11-03: `tolerance@1.0` → `tolerance@2.0` (index-free field paths); `tolerance-observations@1.0` → `@2.0`
  carrying `flatten@2`; stale observations refused by name (Phase 2 Task 22f).

## Amendment 2026-11-02: exit adversarial findings, group A (Phase 2 Task 34a)

- `audio@3` → `audio@4`: a held audio's identity covers its channels (`ChannelInfo` of each channel) beside its
  samples and rate, so two audios differing only in channel names or units no longer share an identity (R-181). A
  stamped audio's identity stays its file's content root (ADR-005 amendment 2026-11-01).
- `recording@2.0`, `audio@2.0` and `regular-group@2.0` → `@2.1`: a regular group gains `decoded`, the `npy@1` digest
  of the samples a reader decoded from its stamped file. Held samples carry a file's stamp only as
  `RegularGroup.decoded_from` builds them, and must still have that digest; any other held group with a stamp is
  refused, so a transform that copies a decoded group with new samples cannot keep the file's identity (R-171). The
  change is additive: an `@2.0` form reads as before, except a held group with a stamp and no `decoded`, which only the
  host's wire wrote and which is now refused. `decoded` stays out of a recording's identity.
- **One format gate** (R-172): `kernel.formats.check(written, found, retired)` returns `accepted` (the written
  name and major, any minor), `retired` (a `<name>@<major>` in the reader's retired set), `unknown` (any other tag,
  such as a later major) or `malformed` (not a tag). The store, the wire and the label map read through it. In the
  result store only `malformed` is corruption: a retired member raises `StoreFormatRetired`, naming the migration
  statement, and an `unknown` one, or a later minor of `execution-context@2` with fields this version does not know
  (the fingerprint covers every field, so they cannot be ignored; the same holds for a nested value that enters the
  key digest or the fingerprint, found by `formats.validated`), raises `StoreFormatUnknown`; `get` skips the
  latter, and neither is quarantined. `result@1` and `execution-context@1` are the retired store formats. Provenance
  is not yet on the gate (R-190, Task 34b's file).
- `tolerance@2.0` → `@2.1`: a profile's derivation states its `coverage` (R-186). A field's tolerance, the largest
  spread over n calibration items, is a distribution-free one-sided upper tolerance bound covering a fraction
  `attained = (1 - confidence)^(1/n)` of items with probability `confidence`; the profile records the packaged
  `target` and `confidence` and `required_items = ceil(ln(1 - confidence) / ln(target))`, and validation refuses a
  stated coverage its item count does not give. New data format `tolerance-coverage@1.0`
  (`runtime/data/tolerance_coverage.yaml`: target 0.95, confidence 0.95, so 59 items), each value with its derivation.
  An `@2.0` profile reads as before, with no stated coverage. The 12-item `speech_to_text/transformers` and
  `diarize/pyannote` profiles state 0.779 when regenerated; reaching the target is a re-measurement.
- 2026-11-02: `equivalence@2.0` → `@3.0` (members are a numerics class and an env lock; `@2.0` refused);
  `equivalence-evidence@1.0` → `@2.0` (each side's env lock), under `equivalence-evidence@2/`;
  `execution-context@2.0` → `@3.0` (`env_license`); `store@4` → `store@5`; `senselab-vocab@1.1` → `@1.2`
  (`senselab:envLock`, `senselab:license`, `senselab:storedAgent`); `execution-context@2` joins the retired store
  formats (P2-92, P2-93; Phase 2 Task 34d).
- 2026-11-02: new data formats `comparison@1.0` (`runtime/data/comparison.yaml`, how each kernel type's fields
  compare) and `run-config@1.0` (`runtime/data/run_config.yaml`, the named comparison thresholds, each with its
  derivation); `equivalence-evidence@2.0` → `@3.0` (`thresholds`, a digest, replaces `tolerance`), under
  `equivalence-evidence@3/`; `parity-reference@2.0` → `@3.0` (each 1.x projection carries its kernel value's
  `format` leaf); new `parity-comparison@1.0` (`parity_reference.py compare --config`: one parity decision, its
per-item differences and the digest of the thresholds it was made under); `senselab-vocab@1.2` → `@1.3`
(`senselab:verifyThresholds`). Retired with nothing to read them:
  `tolerance@2` (and `@1`), `tolerance-observations@2` (and `@1`) and `tolerance-coverage@1` (P2-95; Phase 2 Task
  34e).

## Amendment 2026-11-02: the data formats list (P2-95; Phase 2 Task 34e)

Restates the **Data formats** list of the 2026-10-31 amendment, which this supersedes: `equivalence@3.0`,
`equivalence-evidence@3.0`, `retry-policy@1.0`, `catalogue@1.0`, `spdx-licenses@1.0`, `comparison@1.0`,
`run-config@1.0`, and `execution-context@4.2` (was `@4.1`, #758; `@4.0`, #868; `@3.0`, `@3.1` by Task 20R-S1; Task 20R-S2) in a store entry's `context.json`; `env-record@1.0`, an env root's
`<name>[-<tag>].json`; `senselab-vocab@1.3`, a vocabulary document's `owl:versionInfo` (ADR-010). The tolerance
profile formats (`tolerance@`, `tolerance-observations@`, `tolerance-coverage@`) are retired and not listed.

## Amendment 2026-11-03: core carry-overs (Phase 3 Task 2)

- `recording@2.1`, `audio@2.1` and `regular-group@2.1` → `@3.0`: a source stamp's `channels` is the channel layout
  (each `ChannelInfo`) the stamp was taken under, not a count; non-additive, so a major. `@2` is retired.
- New identity tag `audio-file@1`: a file-backed audio's identity is `"content:" + identity_digest("audio-file@1",
  {content: <root>, channels: <layout>})` (R-201). Every file-backed audio therefore takes a new identity, and so a
  new clock id and new cache keys, not only a relabelled one. A `Recording` of one stamped group no longer takes the
  file's content root: it takes the groups digest (`value_digest(IDENTITY_TYPE, {"groups": ...})`).
- Supersedes the 2026-11-02 amendment's "a stamped audio's identity stays its file's content root", and the 2026-10-31
  line that a held group with the file's stamp "is identified as the file is, by the stamp's content root": it is
  identified by `audio-file@1` over that root and the layout.
- `labels@1.0` → `labels@2.0`: the run's private label map is canonical JSON (JCS), read strictly. `labels@1` is
  retired and refused as such.
- `comparison@1.0` keys `recording@2`, `audio@2` and `regular-group@2` become `@3`.

## Amendment 2026-11-03: benchmark carry-overs (Phase 3 Task 3)

- `metric@1.0` → `metric@2.0`: `Metric` adds `numerator` and `denominator` (finite floats, the denominator not
  negative, both set or both absent; a zero denominator has a zero numerator) beside `value`; non-additive for a reader
  that aggregates, so a major (P3-10). `metric@1` is retired: `from_wire_form` refuses it with `WireFormatRetired`.
  `comparison@1.0` keys `metric@1` becomes `metric@2`. `Metric` also carries an optional `empty_value`, the metric's
  declared value for nothing to
  score, allowed only with the ratio parts. `span_f1` of two empty span sets is `(0, 0)` with value and `empty_value`
  1.0, so it adds nothing to a pooled ratio.
- `benchmark-result@1.0` → `benchmark-result@2.0`: a row carries `numerator` and `denominator`. A split's aggregate is
  the sum of its rows' numerators over the sum of their denominators; when that denominator is 0 the aggregate is
  absent (None) unless the metric
  declares an `empty_value` (P3-55). A split whose
  rows carry no ratio parts (EER, a pooled metric, `resample_error`) aggregates as the `items`-weighted mean of its
  values; a split mixing the two is refused with `MixedRatios`. `benchmark-result@1` is retired and refused with
  `BenchmarkResultRetired`.
- Data formats list (2026-11-02 amendment): adds `metric@2.0`, a kernel value's wire form, and `benchmark-result@2.0`,
  a benchmark run's `result.json`.

## Amendment 2026-11-03: transcript extent (Phase 3 Task 4a)

- `transcript@1.0` → `transcript@2.0`: `Transcript` adds `extent`, a `Span` (R-188, P3-56). A transcript with a timed
  span declares it, and every span lies inside it on its clock. Non-additive for a reader that checks spans, so a major.
  `transcript@1` is retired and refused with `WireFormatRetired`. `comparison@1.0` keys `transcript@1` becomes
  `transcript@2`, adding `extent` (optional), `extent.start_ns` and `extent.end_ns` (close, `time_ns`) and
  `extent.clock_id` (exact).
- Data formats list (2026-11-02 amendment): `transcript@1.0` is replaced by `transcript@2.0`.

## Amendment 2026-11-04: the graph document (Phase 3 Task 5)

- Data format `graph@1.0`, the graph document of ADR-001 (task nodes; `plain`, `map` and `gather` edges; no route,
  loop or nested nodes until a format bump), published as `runtime/data/graph@1.0.schema.json` (JSON Schema 2020-12,
  regenerated by `scripts/generate_graph_schema.py` and drift-checked). A reader reads any minor of `graph@1`; later
  minors may add fields at any level (the published schema refuses no unknown property), and a document without `format` is read as `graph@1.0`. `Node` and `Edge` are
  closed under their own minor.
- Identity tag `graph@1`: the digest of a graph's canonical JSON without `format` (nodes sorted by id, edges by source,
  target and kind). A graph of a later minor has no digest under a `graph@1.0` reader (rulings P3-12, P3-13, P3-50).

## Amendment 2026-11-04: the input manifest (Phase 3 Task 6)

- Data format `input-manifest@1.0`: `{format, rows: [{id, entities: {name: value}, inputs: {port: "content:<64hex>" |
  "output:<64hex>"}}]}`, rows sorted by id, ids unique. A document, not a port value.
- Identity tag `input-manifest@1`: `identity_digest("input-manifest@1", {"rows": rows})`, from content stamps (chunked
  file content roots) and value digests, never from paths or sidecars, so moving the root leaves the digest unchanged.
  Ids are root-relative POSIX paths in NFC. A reader of `input-manifest@1` ignores fields added in a later minor, and a
  manifest of a later minor has no digest under a 1.0 reader (rulings P3-14, P3-15, P3-16).

## Amendment 2026-11-04: the logical plan (Phase 3 Task 7)

- Data format `logical-plan@1.0`: `{format, graph: graph@1.0, models: {node: ResolvedModel | null},
  profile_slices: {node: {slice: "profile:<64hex>"}}, manifest_digest: <64hex>, bind: {input: record input},
  reuse: "exact" | "equivalent" | "tolerant"}`; `models` and `profile_slices` name exactly the graph's nodes. A
  document, not a port value. No hardware, env, device, batch, partition, backend or profile digest (ADR-004).
- Identity tag `logical-plan@1`: `identity_digest("logical-plan@1", fields)` over every field but `format`; it is the
  run id (ruling P3-17). The graph enters as the `graph@1` digest of its nodes without `model`, with params completed
  by their defaults; each model enters as its key identity (hub id and commit, or the weights digest; no reference
  text, source path or license). A plan (or graph) of a later minor has no hash under a 1.0 reader.
- Identity tag `profile-slice@1`: a declared profile slice's identity is `"profile:" + identity_digest("profile-slice@1",
  <slice value>)`. A task declares slices as `run.<path>` (run config settings) or `dataset.<path>` (dataset profile);
  only declared slices are read (I-1).

## Amendment 2026-11-05: placement, profiles, catalogue, resource tables (Phase 3 Task 8)

- **`placement@1.0`** (new). A plan's placement document: `profile_digest` (the canonical digest of the execution
  profile placed under); `nodes: {node id -> NodePlacement{backend, backend_version, backend_params, stack, env (host
  | <kind>:<name>), device, batch_size, resource_class, partition, env_root, why}}`; `env_builds` (the `<kind>:<name>`
  envs not yet built); `licenses: {node id -> LicenseSet{records: {subject -> License | null}}}`, the node's own env and
  model licenses unioned with every upstream node's; and `cost: Cost{wall_s, gpu_hours, download_bytes, unmeasured}`.
  A figure is null when a node or model it needs has no resource table, and is never estimated. Placement never enters
  an identity: `build_key` reads none of `device`, `env_root`, `why`, `resource_class`, `batch_size` or `partition`,
  and the plan hash is the `logical-plan@1.0` hash. No identity tag. `port_value: false`.
- **`execution-profile@2.0`** (major; `execution-profile@1` retired, refused with `ProfileFormatRetired`). Adds, each
  with a derivation in `config-derivations.md`: `resource_classes: {name -> ResourceClass{device, gpu_type, cpus,
  mem_bytes, time_s, partition, gres, max_workers, memory_cap_bytes}}`, where a name is `cpu`, `mps`, `gpu`,
  `gpu:<type>` or `svc:<id>`, optionally `:<variant>`, and must match the class's device and GPU type;
  `substrate{kind: local | slurm, qos_cpu_cap, exclude_nodes}`; `pool{quantum_items, quantum_s, poll_s,
  lease_renew_fraction, segment_items}`; `faults{content_attempts, infrastructure_replacements,
  resource_replacements}`; `timeouts{load_s, request_s}` (null for no bound, passed to the worker client); and
  `services{idle_exit_s}`. All the 1.0 keys are kept. Migration: rewrite the file as 2.0. Migrating one is not reading
  it.
- **`catalogue@2.0`** (major; `catalogue@1` retired, refused with `CatalogueFormatRetired`). An entry is `{id, revision,
  tasks, backends, stacks, license, default_for}`, and the inline `resources` field is dropped. Measured resources are
  `resource-table@1.0` files joined to entries by `(id, revision)`. A catalogue file holds no tables. Migration: drop
  each entry's `resources`.
- **`resource-table@1.0`** (new). A generated file `data/resources/<task>/<backend>.yaml`, never hand-edited:
  `{task, backend, rows: [{id, revision, download_bytes, classes: {resource class -> {load_s, peak_memory_bytes,
  s_per_input_s}}, measured: {sha (40-hex), jobs}}]}`. `id` and `revision` are both null for a backend without a model.
  A row's model must be pinned by a catalogue entry serving that task and backend. A table's path must match its task
  and backend. `port_value: false`.
- **`senselab-vocab@1.4`** (minor, additive). Adds `senselab:unlicensedReuse` (domain `senselab:Reuse`, range
  `xsd:boolean`): the stored result served records no env license, and the run's license policy allowed it.
- **`context@4`** (identity tag; replaces `context@3`). The context fingerprint adds whether an env license is
  recorded, so a recompute after a refused unlicensed hit gets its own slot. Logical keys and the plan hash are
  unchanged; every stored entry is recomputed once.
- Execution profiles carry no derivation prose: the loader neither requires nor reads `derivations`, an override
  carrying one is refused (`UnknownProfileKey`), and each key's derivation is in `config-derivations.md`, with a
  one-line `#` comment per key in the YAML. `plan(hardware=...)` places under a given hardware probe and never enters
  the plan hash. A license union that cannot be formed raises `LicenseConflict`, naming the node.

## Amendment 2026-11-05: plan fragments (Phase 3 Task 9)

- **`plan-fragment@1.0`** (new). Jobs of one node of one admitted plan: `{format, plan_hash: <64hex>, node: NodeId,
  admission: <executor's admission id>, jobs: [JobRef{plan_hash, node, element: [int >= 0]}], inputs: [{port:
  "content:<64hex>" | "output:<64hex>"}] (one per job, in the order of jobs), upstream: {"output:<64hex>":
  UpstreamRef{key_digest, outputs: <the stored entry's output identity>, port}} (exactly the output identities the
  jobs read, alone or gathered, each equal to its ref's port identity), gathered: {"gather:<64hex>":
  ["output:<64hex>", ...]} (each gather input the jobs read, with its element port identities in element order),
  placement: NodePlacement (`placement@1.0`'s node record),
  attempt: int >= 1}`. Every job names the fragment's plan hash and node, once. Identities only, never values or
  pickled objects. Not an identity: no identity tag; the plan hash is unchanged. `port_value: false`. Results come
  back as `ResultRef{job, key_digest, output_identity | failure: FaultRecord{fault, type, message, gap, charged}}`;
  `charged` is true only for a typed content fault that is not a gap. Results and failures are run-scoped and a
  failure is never stored (ruling P3-26).
- Identity tag `port-output@1` (new): an `output:` input identity names one output port of one upstream job,
  `"output:" + identity_digest("port-output@1", {"key": <upstream key digest>, "port": <port>})`. The upstream
  execution context never enters it.
- Identity tag `port-gather@1` (new): a gathered input's identity is `"gather:" + identity_digest("port-gather@1",
  [<element port-output identities, in element order>])`. A logical key's input is now `content:`, `output:` or
  `gather:` and 64 hex digits.

## Amendment 2026-11-09: `run-event@2.0` carries run-scoped placement (Phase 3 Task 20R-12)

- **`run-event@2.0`** replaces `run-event@1.0` outright (pre-release: H-R2; no dual reader, nothing in 2.x is released).
  `node` is `NodeId | null`: required for every job kind, null for the run-scoped kind `placement`. A `placement`
  event carries `placement: PlacementRecord` (`resource_class`, `request: ClassNeeds | null`, `answer`, `hook:
  {path, version, importable} | null`, `verdict: no-hook | accepted | refused | failed`, `note`, `used`
  (partition, time_s, max_workers, the layer of each, exclude), `exclude`) and no node, job, key, fault, failure or
  output. `status_from` ignores it. `placement-event@1.0` is not a format.

## Amendment 2026-11-04: run events (Phase 3 Task 10)

- **`run-event@1.0`** (new). One state change of one job, a line of `<run>/events/<writer uuid>.jsonl` (a writer appends
  to its own file only): `{format, kind: queued | claimed | started | finished | failed | yielded | cache_hit | verify |
  blocked | cancelled, node: NodeId, key: <64hex> | null, job: JobRef | null, attempt: <attempt id>, ordinal: int >= 1,
  writer: <writer uuid>, seq: int >= 0, placement_digest: <64hex> | null, fault: "content" | "resource" |
  "infrastructure" | null, failure: FaultRecord | null, reuse: "exact" | "equivalent" | "tolerant" | null, env: <string>
  | null, output: "output:<64hex>" | null, t_ns: int >= 0}`.
  - `attempt` is the id of the run or resume that wrote the event (never the fragment submission count); `ordinal` is
    that attempt's place among the run's attempts, taken when it is claimed (`attempts/<n>` created exclusively);
    `writer` names the file the event is in; `seq` is the event's position in that file, from 0.
  - A `failed` event carries its `failure`, and `fault` is that record's class; no other kind carries either.
    `reuse` is held as the policy's value string and only a `cache_hit` carries it. `job`, when present, names `node`.
  - A job's state machine is queued, then claimed, started, then one terminal kind: `finished`, `cache_hit`, `failed`,
    `blocked` (a descendant of a failed element) or `cancelled` (not released after a cancel). `yielded` returns a job
    to queued; `verify` changes no state. A job's state is that of its latest attempt (highest `ordinal`): the terminal
    event with precedence `finished` = `cache_hit` > `failed` > `blocked` > `cancelled` (ties: greater `writer`, then
    greater `seq`), so a result is never hidden by another writer's not-run event; else that attempt's last other event
    in the time merge. `seq` is compared within one writer only, and no clock order decides a terminal state. A run is
    done when every job it queued has a terminal event; it is cancelled when any job is cancelled. Cancelled and blocked
    jobs are not faults.
  - Not an identity: no identity tag; the plan hash is unchanged. `port_value: false`.
- A run directory is `$SENSELAB_CACHE/2x/runs/<plan hash>/`: `plan.json`, `inputs.json` (what each record's inputs are
  read from: a path, a JSON value, or `{"memory": <input identity>}` for an object given in the planning process, which
  only that process can run; the rest are re-bound and identity-checked on every run, before anything is written),
  `manifest.json` (plan hash and result store; no status), `placements/<attempt>.json`, `attempts/<n>` (the attempt id
  claimed `n`-th), `events/`, `dead/`, `prov/`, `queues/`, `epoch/`. The provenance `run_id` is the plan hash; each
  `run()` or `resume` has a fresh attempt id (the one `SENSELAB_RUN_ID` or Slurm pins, with `-<n>` for a second attempt
  in one process, else a uuid4), which names its placement file; placement files are never replaced (ruling P3-17).
  While an attempt runs, `revision.attempt_id()` (read by equivalence evidence and the revision manifest) is that
  attempt's id; outside a run it is the process's.
- `ResultRef` gains `served: "exact" | "equivalent" | "tolerant" | null`: the reuse policy under which a stored
  result gave it; the runner logs it as `cache_hit`.

## Amendment 2026-11-07: config files hold values (Phase 3 Task ENF)

Each data file below drops its inline `derivation`/`derivations` keys, which move to a `##` section of
`config-derivations.md` keyed by the file's path (P-17); the major version moves because the shape changes:
`store-policy@2.0`, `launch-environment@2.0` and `fixture-budget@2.0` and `size-budget@2.0` (a key maps to its value),
`run-config@2.0` (a threshold is exactly `rtol` and `atol`; a user's run config may not carry a derivation either),
`env-lock-inputs@2.0` (`quarantine` and `base_requirements` are lists), `license-policy@2.0` (a set is its `ids`),
`default-python@2.0` (`default` alone), and `equivalence@4.0` (a class is exactly its `members`; `@3.0` is retired
and refused, and `scripts/regenerate_equivalence.py` prints each class's derivation for the spec). No identity tag
changes: none of these values entered a digest with its derivation. `signal/data/resample.yaml` carries no format tag
and loses its `derivations` block. `spdx-licenses@1.0` still holds one derivation per group; its groups are unnamed,
so moving them needs a format change, left open.

## Amendment 2026-11-07: recorded lengths in results (Phase 3 Task 18)

- **`plan-fragment@2.0`** replaces `@1.0` outright. `UpstreamRef` gains `length_ns: int >= 0 | null`, the span in ns
  of the port's value when it is a recording. Results come back as `ResultRef{..., lengths_ns: {port: int >= 0}}`, the
  span of each recording output, taken when the result is given. A job's batch formation is measured from these, so
  keying reads no stored value. Queue items are named under identity tag `plan-fragment@2`, which replaces
  `plan-fragment@1`. Logical keys and the plan hash are unchanged.

## Amendment 2026-11-07: sizing from measures (Phase 3 Task 20)

- **`execution-profile@3.0`** (major; `execution-profile@2` retired, refused with `ProfileFormatRetired`). A resource
  class has no `batch_size`: a placement's batch is sized (`size`) from the resource tables, 1 while unmeasured.
  Adds `sizing{load_share, memory_headroom, target_wall_s, calibration_items, calibration_workers, device_query_s}`; `pool.quantum_items` and
  `pool.quantum_s` are ceilings of the sized quantum. Migration: drop each class's `batch_size`, add `sizing` from the
  packaged profile of the same name, and set `format: execution-profile@3.0`.
- **`resource-table@1.0`** (amended in place: no table had been generated). A row is `{id, revision, download_bytes,
  classes: {resource class -> {load_s, claim_s, resident_bytes, peak_memory_bytes, device_resident_bytes,
  device_peak_bytes, s_per_input_s, input_s_per_item, batched: {batch_size, s_per_input_s} | null, measured: {sha, run,
  jobs}}}}` (`batched` added by Phase 3 Task 20e: the seconds per input second of items sent in the largest batch
  measured, so sizing keeps a batch only where it is not slower per item): each class carries its own
  derivation, and writing one class replaces that class alone. `download_bytes` is null when unmeasured; the host
  pair is null where no resident figure could be read (no cgroup v2), the device pair off a device or unread; `input_s_per_item` is null for items without a recording, `s_per_input_s` being then per
  item; `sha` is null for a calibration round, whose `run` names the senselab-core version and the run, and `jobs`
  holds at least one id. Packaged tables are generated by `scripts/generate_resources.py`; a calibration round writes
  under `<cache>/2x/resources/<senselab-core version>+<12 hex of identity_digest("core-runtime@1", the package's *.py files)>/`, read before the packaged tables and never by other code.
- **`scale-result@1.0`** (replaced by `@2.0`, Task 20R-8, below), **`scale-suite@1.0`**, **`scale-budgets@1.0`** (new; benchmarks, not port values): the ladder's
  per-point result, its suite file and its budgets file (`benchmarks/scale/`).
- `core-runtime@1` (new identity tag, Phase 3 Task 20h): `identity_digest("core-runtime@1", [[relpath, file_digest("file@1", path)], ...])` over senselab-core's `*.py` files, sorted by POSIX relative path; it names the calibration-row directory, never a key.

## Amendment 2026-11-08: automatic bind (Phase 3 Task 21b)

- `logical-plan@1.0` `bind` is the resolved mapping: the given `bind` plus the one automatic entry a single
  record-bound input named for no record input takes when every record has one input of one name that no other
  input reads (design.md, Binding). A port bound by name adds no entry, so plans that bound by name keep their hash.

## Amendment 2026-11-08: calibration formats (Phase 3 Task 20R)

- New formats, registered in `kernel/formats.py`: `placement-request@1.0` (what a run needs, handed to a site's
  placement hook), `placement-answer@1.0` (the hook's answer), `measures@1` (the layout tag of a measures root),
  `measure-unit@1.0` (identity tag `measure-unit@1`), `measure-observations@1.0`, `measure-drift@1.0`,
  `measure-supersede@1.0`, `measure-regime@1.0`, `measure-oom@1.0` and `resource-table@2.0` (rows are measure units
  with their estimates). Each reader accepts later minors of its major. `resource-table@1.0` is retired by Task 20R-8.
- **`run-config@2.1`** (additive minor of `run-config@2.0`): the file may carry a `calibration` section, of which a run
  sets `trust` (`group` or `own`) and nothing else; one reader, `RunConfigFile.load`, validates both as one `Formatted` value from which `RunConfig` is built. A tag of another name or major is refused, naming it. The packaged
  file carries no `calibration` section.

## Amendment 2026-11-08: one member format pair per store directory (Phase 3 Task 20R-3)

- A `STORE_DIR` major holds exactly one `(result, execution-context)` member format pair; a major bump of either
  member bumps `STORE_DIR`. `store@5` holds `result@2` with `execution-context@3`. A contract test in `store_test.py`
  pins `(STORE_DIR, result major, context major)` as one unit.
- A store read judges an entry's format by its `context.json`: a retired context is refused (`StoreFormatRetired`);
  a retired `result.json` beside a current `context.json` is a pair no writer produced, so it is corruption
  (UX-38): the entry is set aside and recomputed, and `admits` agrees after one read. Supersedes, for the result
  member, the 2026-11-01 amendment's "a retired format is refused".
- A plan's reuse count is the admitted count; result integrity is decided at read, and the run's report states the
  difference.

## Amendment 2026-11-08: `execution-context@3.1` holds a host token (Phase 3 Task 20R-S1)

- `host` stays a required, never-fingerprinted field of `execution-context@3`, and is written as `host_token()`
  instead of the host name. A shared store's `context.json` named the host that computed an entry, so a group member
  learned which hosts other members ran on (UX-57, UX-28). Nothing reads `host`; the field is removed at the next
  context major.
- The tag becomes 3.1, additive: a 3.0 reader requires and accepts exactly the same fields, so it reads a 3.1 entry
  and quarantines nothing (UX-10). A 3.1 reader reads a 3.0 member whose `host` is a name, as written, and never
  rewrites it. Addresses are unchanged, so `STORE_DIR` stays `store@5` with `result@2` and `execution-context@3`.
- A record written where another user can read it (result store, measures roots, run directory, service and server
  state, benchmark results) holds no host name, account name or home path. Where it needs host identity it holds
  `host_token()` when the reader needs liveness or ownership, and the `HardwareClass` when the reader needs cost or
  compatibility. `scripts/check_host_identity.py` refuses the calls that read a name outside its allowlist.
- Every substrate's state root sits under `<run>/private/` (mode 0700, owned by the writer; one check,
  `storage.private_dir`), beside `labels@1.json`: `manifest.json` (the store path), `inputs.json` (source paths),
  `placements/<attempt>.json`, `pydra/` (the runner's job and error pickles), `slurm/` (worker logs) and a run's own
  `profile-<digest prefix>.json`. The readable part of a run holds digests, labels and profile keys only. Opening
  another account's run raises `RunPrivate`, which names `Run(run_dir, store=...)`.
- **`placement@2.0`** replaces `@1.0` outright and **`plan-fragment@3.0`** replaces `@2.0` outright: `NodePlacement`
  drops `env_root`, which held the profile's expanded env root (under `~` on both packaged profiles) and reached every
  queue item. A worker derives the root from its own profile and the node's `env`. Queue items are named under
  identity tag `plan-fragment@3`, which replaces `plan-fragment@2`. Logical keys and the plan hash are unchanged.
- `local-weights-state@1` (new identity tag): `identity_digest("local-weights-state@1", [realpath, [[file realpath,
  size, str(mtime_ns)], ...]])` names the file under `<cache root>/local-identities/` that keeps a local model's
  weights identity, so an unchanged checkpoint is hashed once. It is never a key.
- A stored fault message renders paths, account names and this host's name or first label to labels (`<path>`,
  `<account>`, `<host>`), names matched as whole tokens; the operator's text goes to the log. A local model is served and attested under its content identity (`--served-model-name`), never its
  path, so the same weights at two paths are one context.

## Amendment 2026-11-08: the worker ready mark is a versioned record (Phase 3 Task 20R-7a)

Design: [`calibration-probe.md`](../calibration-probe.md) §3.2, §8.

- A pool worker's ready mark, `<run>/workers/<worker id>`, carries `format: worker-ready@1.0`, registered in
  `kernel/formats.py`. It holds `host` (`host_token()`), `pid`, `started`, and per queue its `HardwareClass` (or
  null) and, per env of the queue's backends, that env's `MeasureUnit` env fields (`env_lock`, `wheel_set`, `driver`
  with `torch_build` only, `platform`, `numerics`, `threads`), produced by the filter `MeasureEnv.from_fields`
  applies, or an `unbuilt` cause code. It carries no server attestation field; the coordinator completes a server
  unit from `service_of`.
- The mark it replaces carried no tag. Before the first 2.x release there is no previous-major reader: a file
  without the tag, or of another major, is no readable mark, and its reader logs the tag it found once. A later minor
  is additive and readers ignore its unknown fields.
- The mark sits in the run's readable part, so it holds no account or host name, uid, path, URL or free text.

## Amendment 2026-11-08: records carry the torch build, never the index URL (Phase 3 Task 20R-S2)

- `execution-context@3.x` -> `@4.0`: `driver` holds `torch_build` (`cu128`, `cu126`, `cpu`, `rocm...`, `xpu`, else
  `other`) in place of `torch_index`, the PyTorch wheel index URL. `STORE_DIR` `store@5` -> `store@6` (one member pair
  per `STORE_DIR` major: `result@2`, `execution-context@4`). Nothing was released for 2.x, so there is no reader of
  `store@5`, no migration and no dual read: its entries are not read.
- `context@4` -> `context@5` (identity tag): the fingerprint covers the build, so two mirrors of one build are one
  context. Logical keys and the plan hash are unchanged.
- The torch build is `torch_build(index_url)`, the one derivation. `TorchIndex.tag` is that build for a probed and for a
  profile index alike. `env-record@1.0` stores the index URL without its userinfo (read only for equality; the
  credentialed URL lives in the process environment), and `CudaCompatibilityError` names the build and the URL
  without userinfo, since a worker logs it into scheduler output (UX-57).

## Amendment 2026-11-09: `run-event@2.1` and `measure-oom@1.1` (Phase 3 Task 20R-7b)

- **`run-event@2.1`** (additive minor): `PlacementRecord` gains `closing: ClassActuals | null` (`wall_s`, `gpu_hours`,
  `device_peak_bytes`, each null where unmeasured). The epoch's end appends a class's `placement` event again with
  `closing` set (`calibration-probe.md` §10.3). Both bumps below are additive minors: a reader reads its major, so
  `@2.0` and `@1.0` documents still read.
- **`measure-oom@1.1`** (additive minor): `OomRecord` gains `worker: str | null`, the `worker_id()` of the item's
  worker.
- **`measure-observations@1.1`** (additive minor): `Observation` gains `fault: content | resource | infrastructure |
  null`, the class of the exception a `failed` or `bisected` request raised on the host, else the one class every job
  of a `failed` request failed with (`calibration-probe.md` §7.4). `measure-drift@1.0` and `measure-supersede@1.0` payloads are defined (`calibration-probe.md` §7.3); no
  earlier writer wrote either.

## Amendment 2026-11-09: resource tables and plan cost (Phase 3 Task 20R-8)

- **`resource-table@1.0` is deleted** (no reader, no packaged row). `resource-table@2.0` is the only table: rows are
  measure units with their estimates and derivation (commit, scheduler jobs, probe ids), read on exact unit identity.
  The catalogue no longer joins tables; `catalogue@2.0`'s file is unchanged.
- **`placement@3.0`** replaces `@2.0` outright: `PlanPlacement` drops `cost`, whose figures came from the `@1.0` rows;
  a plan's wall time, GPU hours and memory are each node's `Sizing`. A run's `placements/<attempt>.json` written at
  `@2.0` is not read.
- **`scale-result@2.0`** replaces `@1.0` outright: per measures-root unit the unit, probe observations and `Estimate`;
  per-item seconds from production request walls. `scale-suite@1.1` adds the optional `calibration` and
  `point_wall_s` keys to `@1.0`; the ladder reads any `@1.x`. A run directory's `placement@2.x` is refused by name
  (`PlacementFormatRetired`, `RETIRED_PLACEMENT_FORMATS`) rather than as an unreadable record.

## Amendment 2026-11-09: `resource-table@2.0` is retired (Phase 3 Task 20R-10b)

- **`resource-table@2.0` is deleted** with `PackagedTable`, `Packaged.measures` and `runtime/resources.py`: senselab ships
  no measured rows (owner ruling; `calibration-probe.md` §3.7). No table format remains; measures are `measures@1` roots
  read on a unit's whole identity. `kernel/formats.py` drops `RESOURCE_TABLE_FORMAT`. `EstimateSource` drops its
  `commit` field, which only a packaged row set; an estimate's source is its probe ids and observation count.

## Amendment 2026-11-10: `run-event@2.2` and a fault record's `load` (Phase 3 Task 24-3)

- **`run-event@2.2`** (additive minor): a `failed` event gains `replaced: bool` (default false), true where the job was
  queued again on a larger resource class, so its fault is not counted against the environment; and the `failure`
  record gains `load: bool` (default false), true for a fault stated while a worker started, loaded or reloaded its
  model (`execution.md` §3.4: a load is not an item). A reader of `@2.1` drops both fields; `@2.1` and `@2.0`
  documents still read.
- **`load` is serialised only when true.** The same fault record also sits in the queue outcome records and in
  `dead/<key>.json`, which carry no format tag and are read strictly, so a record that is no load's is written as it
  was before the field.
- 2026-11-11 (Phase 3 Task 24-6): `execution-profile@5.0` replaces `@4.0` (the profile gains required keys: `lease.{missed_beats,
  wait_s,poll_s,remove_attempts,record_attempts,dir_mode}`, `pool.{idle_polls,cancel_check_s,event_poll_s}`,
  `substrate.stop_grace_s`, `supervisor.{reap_poll_s,exit_bound_s}`, `timeouts.fetch_s` and the `store`, `vllm` and
  `worker` sections); `execution-profile@4` is retired, refused with `ProfileFormatRetired` naming both tags and the
  keys to add. `run-lease@2` replaces `@1` (`lease.json` carries those `lease` keys); `run-lease@1` is refused with
  `RunLeaseUnreadable` naming both. `server-settings@2.0` replaces `@1.0` (drops `startup_timeout_s`, now
  `vllm.startup_s`); `server-settings@1.0` is refused naming both. No reader of an old tag.

## Amendment 2026-11-12: `measure-unfit@1.0` (Phase 3 Task 24-7)

- **`measure-unfit@1.0`** (new record kind below a measure unit, `unfit/<record id>.json`): `{resource: device | host,
  grant_bytes, source, overlay, worker}`, a load of the unit that ran out of memory in a grant of `grant_bytes`, under
  the code `source` and `overlay` name (`calibration-probe.md` §7.5). Registered in `kernel/formats.py` and in the record kinds `put_record`
  writes and `MeasureRoots.unfit_records` reads; its reader accepts later minors of its major. No existing record
  changes, so `measure-oom@1.1`, `measure-regime@1.0`, `measure-drift@1.0` and `measure-supersede@1.0` are unchanged;
  no profile key is added, so `execution-profile@5.0` is unchanged. `source` uses the registered identity tag
  `core-runtime@1`, the digest of the package's `*.py` files the retired resource-table directory was named by; `overlay` is the existing `env-overlay@1` digest. No tag is added.
- 2026-11-21 (route-B S1b fix round 1): `execution-profile@6.0` replaces `@5.0`. It drops
  `substrate.{start_backoff_first_s,start_backoff_max_s,stop_grace_s}` and `pool.{first_poll_s,presence_refresh_s,
  segment_items}`, which only senselab's deleted pool read; `@5` is retired and refused naming the dropped keys.
- 2026-11-21 (route-B S1b fix round 4): `execution-profile@6.1` replaces `@6.0`. It adds the required key
  `pool.no_progress_s`, the bound past which a run whose pool jobs give no outcome fails with `NoProgress`
  (config-derivations.md, `pool`). A `@6.0` file is still accepted by the format check and fails validation naming the
  missing key.
- 2026-11-22 (route-B S1c fix round 1): `execution-profile@6.2` replaces `@6.1`. It adds the required keys
  `pool.start_deadline_s` and `pool.start_deadline_failures`, pydra's start deadline (config-derivations.md, `pool`). A
  `@6.1` file is still accepted by the format check and fails validation naming the missing keys. The profile's
  identity digest (`ExecutionProfile.identity_digest`) is the `value@2` digest of its dumped document with each
  expanded value in its written form (fix round 2: not validated again).
- 2026-12-02 (Task 4d-2): `identity-policy@2.0` replaces `@1.0`: it adds `environment`, backend name or `*` to
  `context` or `keyed`, default `{"*": "context"}`, which the policy's digest (`identity-policy@2`, was `@1`) covers.
  `identity-policies@2.0` replaces `@1.0`: a policy's body may hold `environment`. The run config's `identity` section
  adds `environment`. `@1.0` documents are refused as unknown formats.
- 2026-12-02 (Task 4d-1b): `vendored-source@1.0`, the `SOURCE.json` of a vendored copy: `format`, `repository`,
  `commit` (40 hex), `branch` (an `integration/senselab-r*` branch holding the commit), `upstream_tree` (git's tree id of
  `pydra/` at the commit), `vendored_tree` (the tree id of the rewritten copy, without `SOURCE.json` and `LICENSE`),
  `rewrite` (sha256 of `scripts/pydra_rewrite.py`), `license_blob` (git's blob id of `LICENSE`), `version`,
  `version_tag` (the upstream tag the version counts from, an ancestor of the commit), `dependencies` and
  `requires_python` (pydra's, at the commit). Written only by `scripts/vendor_pydra.py`.

## Amendment 2026-12-03: `senselab-identity@6` (Phase 4 Task 4d-1c)

pydra r7 records an unkeyed provider in the clear (`task.provided` is `{"worker": ""}`, not a `py@1` digest), which
moves every node record and checksum. The store identity is `senselab-identity@6`; a results root of `@5` is refused
with `StoreIdentityMismatch`. The golden records are regenerated: only `task.provided` and the checksums changed.

## Amendment 2026-12-02: `senselab-identity@5` and the registered digests (Phase 4 Task 4d-2)

- **Store identity `senselab-identity@5`.** An entry's key is its compiled node job's pydra record, plus `absent`, its
  absence triples in pydra's form, when it has any; `check_key` accepts `record_checksum(record)` plus pydra's absence
  suffix of those triples. A results root of any other identity, `senselab-identity@4` included, is refused with
  `StoreIdentityMismatch` naming both and the fix (a new results root); entries are recomputed once.
- **Digest tags**, registered in `IDENTITY_TAGS` and with pydra (`register_digest(..., versioned=False)`):
  `senselab_content@1` (a value read by content: `InputRef`, `PortRef`, `ElementRef`, a kernel value; its identity
  alone when exact, its identity and hasher digest when quantised), `senselab_call@1` (`CallIdentity`),
  `senselab_scope@1` (`GraphScope`), `senselab_worker@1` (a `WorkerSpec`'s backend, version and model) and
  `senselab_env@1` (`EnvLock`, the lock sha itself).
- **Retired:** `logical-key@8` (no logical key exists), `identity-policy@1` (now `@2`), the PROV attribute
  `senselab:logicalKey` (now `senselab:checksum`, ADR-010), and every `register_serializer` registration of senselab
  types.
- **Golden records.** `packages/senselab-core/tests/data/golden_records.json` holds the whole record and checksum of
  five fixture jobs (a graph input, a keyed environment, an off-grid quantised port, a records row, a records row on a
  branch path). A change to any of them is a change of identity.
- `ResultRef.key_digest`, `UpstreamRef.key_digest`, `ElementRef.key_digest` and `Event.key` hold a job's checksum,
  `<kind>-<64 hex>` with its absence suffix if any.

### Fix round 2026-12-02 (Task 4d-2)

- **Format majors.** `run-event@3.0` replaces `@2` (an event's `key` is a checksum); `plan-fragment@6.0` replaces `@5`
  (its references hold checksums); `senselab-vocab@2.0` replaces `@1` (`senselab:logicalKey` removed;
  `senselab:checksum`, `senselab:call` and `senselab:inputs` added). Each retired major is refused typed:
  `FormatRetired` for a run event or plan fragment, `VocabularyError` for a vocabulary.
- **The pydra-owned parts of a record.** Besides the five senselab tags, a node's record holds `scheme`
  (`pydra-identity@2`), `kind`, `walk` (`code_hash` is always `user`; the package overrides are empty), `task.code`
  (`code@1` of the node function's dotted path and declared version), `task.refs` and `task.values` (empty),
  `task.provided` (the provided-field marker in the clear, `{"worker": ""}`), `outputs` (`type@1` of the output class)
  and, for the records node, `json@1` of its row. A change to any of them is a change of identity.
- **The node functions are identity.** `senselab_core.runtime.execution.nodes.run_node` and `.record_row`, with
  `NODE_VERSION`, are part of every checksum: moving or renaming either rekeys every entry.
- **Retired with the result store:** `runtime/store.ResultStore`, its `store@6/` layout, `result@2.0` and its
  `equivalence-evidence@4/` directory. The portable store's sidecar holds the evidence.
- **Golden records** pin, besides the five fixtures, a gather of two references, an element, an exact port, a call with
  a model, a host-provided node (equal to its worker-provided twin), an absence-suffixed key and checksum, and the
  digests of a fixed `CallIdentity`, an exact and a quantised content value and a `GraphScope`.

## Amendment 2026-12-03: senselab's lease directory form is retired (Phase 4 Task 4d-11)

- A lease's directory is pydra's (`<lockfile>/<token>/holder.json`, ADR-003 amendment of this date).
- `execution-profile@7.x` `lease` keys map one-to-one to `LeaseSettings` (`config-derivations.md`): `stale_after_s` →
  `stale_after`, `renew_fraction`, `attribute_delay_s` → the floor of `attribute_delay`, `missed_beats`, `wait_s` →
  `timeout`, `poll_s` → `poll_min`. `dir_mode` is the lease's `mode` and `record_attempts` a caller's retake count.
  `lease.remove_attempts` is removed; a profile that sets it is refused (`UnknownProfileKey`).

## Amendment 2026-12-03: references name their entry (Phase 4 Task 4d-6)

- `EntryAddress{checksum, fingerprint}` is pydra's address of a stored entry: the job's checksum and its context's
  `context@5` fingerprint. It is a document type only; nothing keys on it.
- `plan-fragment@7.0` replaces `@6.0`: an `UpstreamRef` names `entry` in place of `key_digest`. `@6` is refused with
  `FormatRetired`.
- `run-event@4.0` replaces `@3.0`: a `finished` or `cache_hit` event names `entry`, the entry of its result, whose
  checksum is the event's `key`; no other event names one. `@3` is refused with `FormatRetired`. A run's `Output` and
  a call's `Result` carry the entry.
- `ResultRef` gains `entry`, set exactly when it names an output identity, its checksum the result's `key_digest`;
  `PortRef` names `entry` in place of `key_digest`. A `PortRef`'s registered digest is its content alone, so no
  checksum changes.
- The store is unchanged: its identity stays `senselab-identity@6`.

## Amendment 2026-12-09: absence compiled onto pydra (Phase 4 Task 6a)

- `run-event@7.0` replaces `@6.0`: kind `absent` is a job pydra completed absent (a propagated or gated `Absent`, or
  a node absent at plan time) and never sent. It carries `absent`, the kernel `Absent`, and no key or entry; no other
  kind carries one. Status counts it `done`. `@6` is refused with `FormatRetired`.
- Store identity `senselab-identity@7`: an entry's recorded `senselab` section gains `absent_ports`, the `Absent` form
  of each output port whose whole value is one. The coordinator reads it into `ResultRef.absent` and gives pydra that
  port as a pydra `Absent`. Keys and checksums do not change; a results root of `@6` is refused with
  `StoreIdentityMismatch`.
- `ResultRef.absent` and `RunOutcome.absent` are document types only; nothing keys on them.

## Amendment 2026-12-09: an accepted Absent is read as its value (Phase 4 Task 6b)

- `plan-fragment@10.0` replaces `@9.0`. A job reads each upstream value through either an `UpstreamRef` or an
  `AbsentRead`.
  - An `AbsentRead` holds the accepted kernel `Absent` and its content identity under the identity policy.
  - When a job stored the `Absent`, the `AbsentRead` also holds that result's output identity (`outputs`).
  - The worker reads no entry for it, and nothing is looked up by `Absent.source`.
  - `@9` is refused with `FormatRetired`.
- Keys, checksums, events and the store identity are unchanged.

## Amendment 2026-12-11: how a loop ended is recorded (Phase 4 Task 6c)

- `run-event@8.0` replaces `@7.0`: kind `loop` records how one element of a loop node ended. It names the loop's
  node and element (`job`) and carries `loop`, a `LoopEnd` of `rounds` and `stopped` (pydra's `until`, `max-rounds`,
  `cycle`, `absent` or `error`); no other kind carries one. It is no job's state, so status does not count it. A new
  kind is a major: a `@7` reader would quarantine the line it cannot read, as `absent` made `@7.0` a major. `@7` is
  refused with `FormatRetired`.
- `senselab-vocab@2.1` (minor, additive): `senselab:LoopEnd`, `senselab:element`, `senselab:rounds`,
  `senselab:stopped` (ADR-010 amendment of this date).
- `Output.loops` gives each loop's `LoopEnd` for the record. Keys and checksums do not change.

## Amendment 2026-12-11: relative buckets without a logarithm (Phase 4 Task 4b-3)

- A `Grid` bucket above its seam is read from the float's `frexp` exponent and mantissa: each binary octave is cut
  into `N` equal parts, `N` the least power of two with `1 / N <= r`. Every step is exact, so every host gives one
  index; the bucket is no wider than `r * |x|`.
- On a grid with no `relative`, a value above `step / RELATIVE_FLOOR`, where no bucket is within `atol`, is hashed
  exact (`{"exact": value}` in the canonical form) rather than bucketed.
- `close` digests change; `bytes` digests and every exact key do not. Stored port identities carry no form version,
  so the store identity is `senselab-identity@8`; a results root of `@7` is refused with `StoreIdentityMismatch`.

## Amendment 2026-12-26: the pool's first poll and poll cost (#844)

- `execution-profile@9.0` replaces `@8.0`: it adds the required keys `pool.first_poll_s` and `pool.poll_cost_factor`,
  pydra's waits between polls after progress and in proportion to listing time (config-derivations.md, `pool`).
  `first_poll_s` may not exceed `poll_s`. `@8` is refused with `ProfileFormatRetired`, which gives the two keys with
  their packaged values and the `extends:` that supplies them.

## Amendment 2026-12-27: companion models in the records (#868)

- `execution-context@4.1`, `placement@4.1` and `plan-fragment@12.1` add `companions`, the models a backend loads by itself, by
  role. It is null when the document does not say, as in one written before, and empty when there were none.
- A model reference has a fourth source, `package:<name>==<version>/<path>#sha256=<64 hex>`, a file of an installed package.

## Amendment 2026-12-27: what a license policy accepts (#758)

- `execution-context@4.2` adds `accepted_licenses`: the models and tools that are refused by default and that the run's
  policy accepted, each with the entry of the policy that accepts it. It is null when the document does not say.
- `catalogue@2.4` adds an entry's `unclear`, why the terms of a model are unclear although its license is known.
- `catalogue@2.5` adds an entry's `unused`, patterns of the files of its revision that no backend reads.
- `run-licenses@1` may hold `accept`, written only when it is not empty, so older documents keep their digest.

## Amendment 2026-12-29: the processor of a result (#1111)

- `execution-context@4.3` adds `cpu`, the `vendor` and `model` of the processor of the computer that ran the job, on the
  GPU too, since steps there also compute on the CPU. Each is `unknown` when the host does not tell it; an ARM core
  without a name is given by its part number. It is null when the document does not say. It is not fingerprinted and in no
  key: a result of another processor is reused.

## Amendment 2026-12-27: the JSON form of a value keeps each array's number type (#978)

- `kernel.wire.json_form` writes a value, its wire form or a list of them as JSON: the wire form with each array as
  `{"dtype", "shape", "values"}`. `dtype` is numpy's notation, always little-endian (`<f4`); `values` is flat, in C
  order; NaN and the infinities, which JSON lacks, are the texts `NaN`, `Infinity` and `-Infinity`. It reads back as a
  value of the same content identity, so a stored result given to a run as a value or as JSON is one input.
- Every field that holds an array reads this form, checked: a value that is not of the dtype, does not fit it or does
  not fill the shape is refused. The JSON Schema of an array field admits it beside the nested list.
- A bare list is still read as numpy reads it (64-bit) and keyed as that value. senselab writes none.
- A signal's form is read by its tag at a port that names its type, which used to refuse the tag.
- A list broadcast into a pipeline as JSON is bound as its values when it holds an array in this form. Any other JSON
  list there keeps its key as one JSON value (#936), so a list of forms without arrays, such as transcripts, does not
  have the key of the values.
- Cost, measured on float32: 5.2 bytes of compact JSON per byte of the array, 6.7 in a run directory's indented
  `inputs` file; about 0.35 s to write and 0.3 s to read per million numbers. Above about a million numbers a signal or
  a video is better given as its file, and any other value by a pipeline that also holds the task that makes it.
- A form is refused when its shape is not a list of non-negative integers, when an integer is not exact in its float
  dtype, when a finite number is beyond the dtype's range, or when
  a text ends in a NUL, which numpy drops. A decimal fraction is read as the nearest number.
- No wire format or content digest changes, nor the key of a value, a path or a bare list. Two kinds of input get new
  keys: the evaluation scores of `Trials` whose arrays are not 64-bit, which the scorer gave as bare lists; and a JSON
  list given to a `list[json]` port that holds a mapping of exactly the keys `dtype`, `shape` and `values`, which is
  now bound as its values.

## Amendment 2026-12-27: the language of a transcript (#919)

- `transcript@3.1` adds `language`: an ISO 639 code of two or three lower-case letters, `und` for more than one language or
  one that could not be told. A three-letter code of a language that has a two-letter one is held as that (`eng` as `en`). It is the language the call gave or the model detected. A transcript without one is still
  written as `transcript@3.0`, without the field, so its identity and the keys that hold it do not change. Two
  transcripts that differ in `language` alone are two values.
- `run-event@11.2` adds `language` to the event of a result: which backend detected a language, or assumed English because
  none was given (`language_from`), the languages, and the
  greatest probability of each when the model gives it. The stored entry holds it too (`senselab:language`,
  `senselab-vocab@3.1`), so a result served from the store says it again. An entry stored before says nothing.
- An assumed language is never in the transcript: a later step would take it for one that was given or detected.
- 2026-12-28: `wheel-set@1` of a host env leaves out `senselab`, `senselab-core` and `senselab-worker`, whose version names
  a commit. Their code is keyed by the declared versions, as in an isolated env, whose wheel set never held them.

## Amendment 2026-12-29: a regular recording that is no sound (#1108)

- New wire format `regular-recording@1.0` for `RegularRecording`: one regular group on a clock, of any channel type
  and units. `signal.envelope` returns it. Its identity is that of a `Recording` of the same group.
- `Audio` holds only channels in units of full scale (`FS`). `audio@3.0` keeps its layout.

## Amendment 2026-12-29: the code of a fault (#911)

- `run-event@11.3` adds `raised` to the record of a failure: `error`, the class of the exception as
  `<distribution>/<module>.<class>`, and `at`, up to four places its traceback ends in as
  `<distribution>/<module>:<function>:<line>`, innermost first. Code of no installed distribution is `own`. A record without
  it is written as before.
- A worker's error object has the same as `raised`, and an older reader ignores it. The pool keeps only the text of a
  fault, so it passes through the pool as the last line of the message and is taken off again.

## Amendment 2026-12-29: the languages of a model (#876)

- `catalogue@2.6` adds an entry's `languages`, the ISO 639 codes its model card names. It is stated for a model that takes
  fewer languages than its backend, or whose backend does not list them. A call or a transcript in another language is
  refused, which names the model. The languages belong to the model and not to the tool, so a model that is not in the
  catalogue is never refused.
- `run-event@11.4` adds `not-stated` to `language_from`: the item was read by a model that is not in the catalogue. It holds
  the language of the item, `und` when nobody said. The runtime writes this note, and the one that a language was assumed,
  for the tasks with the param `language`. A worker's own note stays beside them: `language` is now a list of notes, and
  a line before `@11.4`, with one note or none, is read as such a list.
- A language is given as a code in either case, with or without a region, or by its English name, and held as its code
  (`language_code`), in params, transcripts, and the catalogue: no packaged model tells regions apart, so `en-US` and
  `en` are one key. `zh-yue` is Cantonese, `yue`. A model that does would need its own param. An unknown word is refused.

## Amendment 2026-12-29: the cache has a result store for each identity

- The default result store is `<cache root>/2x/results-<n>`, where `n` is the number of `senselab-identity@<n>`. It was
  `2x/results` for every identity, so each raise stopped all who had not chosen a store.
- While the folder of the current identity does not exist, a warning names the folders of others. Nothing deletes them.
- `resume` and the `run` command take up a run of an older default store in the current one; all its jobs are computed
  again. The results of such a run are read from the store it names, which is refused.
- A store the user names, with `sl.use(store=...)`, in a call, or of a session, is refused with `StoreIdentityMismatch`,
  as before. `SENSELAB_CACHE` names the cache root, in which senselab chooses the folder, so it is not such a case.
- The number makes no order: two versions on one machine each keep their folder, whichever is newer.

## Amendment 2026-12-29: results that another run may not give again (#871)

- `execution-context@4.4` adds `reproducibility`: what the backend declares of another run on the device and with the
  backend params of the call (`BackendSpec.varies`), else null, as in every older record. Null makes no promise. It is
  `may not be reproducible on GPU` where nobody measured it, and `not reproducible on GPU: runs were measured to differ`
  where runs differed. It is not fingerprinted and in no key: such a result is stored and reused like any other.
- Measured to differ: `video.describe_scene` with `transformers` on cuda and `deterministic: false`, 10 of 16 frames (#870).
  With its default none of the 16 did, so nothing is declared for it.
- Measured to be equal on cuda, and not declared: `text.pii_spans` with `transformers` and with `vllm` (jobs 27661205 and
  27661206), and `audio.speech_to_text` with `crisperwhisper` (27661305, 27661306, 27661308, and 27663217).
- Not settled, and declared as "may": `audio.speech_to_text` with `transformers`, whose words and times were equal, while a
  confidence moved by up to 0.0004 in repeats on a CPU and a GPU taken together (27661289 and 27661304); and
  `video.localize_events` with `vllm`, whose counts of matched events were equal in three runs, not its answers.
- Not measured, and declared as "may": `qwen-asr`, `canary-qwen`, `text.dialogue_acts` and `video.describe_scene` with
  `vllm`, `video.localize_events` with `glimmer`, and on mps `crisperwhisper` and `video.describe_scene`.

## Amendment 2026-12-29: stored sound has 24 bits below its peak (#1108)

- `audio@3.0` → `audio@5.0`: every `Audio` a job gives is rounded in `as_stored`, before its identity is taken, so the
  value the next step reads is the stored one. A value is `n * 2^(e - 23)`: `n` has 24 bits and `e` is the smallest
  exponent, from -126 to 128, that holds the sound. The layout does not change; the major does, so that results stored
  before are not served. `audio@4` is left out, as it names an identity scheme.
- The form of a source file or an array the user gives is not rounded. Its tag is the same.
- A sound on a clock of its own, a clip, is named by its rounded identity. Everything else the job gives on that
  clock, the ends of a `TimeMap` too, is moved to that name. A clock named by an input recording stays.
- `senselab-vocab@3.3` adds `senselab:rounding`: for each output port with sound, the exponents and the most a sample
  moved. The stored entry holds it under `rounding`; a reuse of the entry repeats it, and a lineage shows it.
- The tag is in the content identity of a sound, so `senselab-identity@9` → `@10`: the cache starts a new result
  store, and a store the user named before is refused.

## Amendment 2026-12-29: the samples of a stored sound are a FLAC file (#1108)

- In a store entry, the `data` array of an `Audio` is `flac-samples@1.0`:
  `{format, flac, exponent, frames}`. `flac` is `bytes`, a whole FLAC file of 24-bit numbers `n`, and a sample is
  `n * 2^(exponent - 23)`. The rate and the channels are beside it in the same group. The length is stated too, so a
  reader of a part needs no new form.
- pydra writes `bytes` as a checked member of the entry, `<sha256>.bin`. A file set was the plan before. It would need
  a file that outlives the call, and a second copy of it, and pydra hashes a file set whole before it is read as well.
- The output identity and all content identities are taken of the samples, before they become FLAC, because the bytes of
  a FLAC file depend on its library. `audio@5.0` keeps its layout everywhere but in an entry.
- An entry with an array is read as before. Sound FLAC cannot hold stays an array: more than 8 channels, a rate that is
  no whole number, or one no file can state.

## Amendment 2026-12-29: the tag of a job in the name of a document (#960)

- Identity tag `prov-job@1` (new): the first 32 hex digits of `identity_digest("prov-job@1", {"node", "element"})` start
  the name of a provenance document about one job (ADR-010).

## Amendment 2026-12-29: which stream of a container was read (#1051)

- `senselab-vocab@3.4` adds `senselab:decoded`: the index of the sound stream `multimodal.demux` read, whether the file
  has a moving picture too, and the decoder with its version. The stored entry holds it under `decoded`, and a lineage
  shows it. It is not keyed: the stream is chosen by the content of the file and the param `stream`.
- `sl.Dataset.files(where, demux=True)` runs `multimodal.demux` over the files with a sound suffix that soundfile does
  not open, before the dataset is returned. A record then names a stored output (`StoredInput`). The other way, a step
  in the graph that hands sound files on unchanged, was tried: the output of such a route cannot feed a whole pipeline,
  and a record with one of two inputs is refused at planning.
- The sound of a file with a sound suffix is taken also where the file has a picture: the user asked for it, and
  `other-kind` would leave it out without stopping the run.

## Amendment 2026-12-29: what was left out of a model's reply (#967)

- `run-event@11.5` adds `validation` to the event of a result: the counts above zero of its notes, without their spans,
  which stay in the stored entry (`senselab:validation`). An entry stored before has the counts, so a result served from it
  says them. An event written before has none: the run says them again once it is resumed.
- A task declares what each count says, as `reply_changes` or `other_counts`. Both are in no key, no plan hash, and no code
  digest. Of counts that are not declared only the number is shown, as a name may be text of a
  reply; they fail the contract harness alone.
- It is in the printed result and not in the log, as `reproducibility` is.

## Amendment 2026-12-29: a graph input read as a member of a list (#1141)

- `plan-fragment@12.2` adds a third kind of read, `GivenRead`, beside `UpstreamRef` and `AbsentRead`. It stands for a
  graph input that is one member of a list, and holds the input's identity and no value.
  - The value reaches the worker with the job's other graph inputs, in a file the read's identity names.
  - A graph input that an earlier run stored is an `UpstreamRef`, as for any other port.
- The port's identity is the gather identity of its members in order, as for a list of results. A given value and an
  equal computed one therefore give one key. No existing key changes.
- The entry's lineage names each such input by its identity at its `position` (`InputRead.position`).
- `graph@2.1` (ADR-001) replaces `@2.0` as the written format, and `graph@2.1.schema.json` the published schema.

## Amendment 2026-12-29: why a model is the default (#1284)

- `catalogue@2.7` adds an entry's `why_default`: for each task of `default_for` a sentence, `why`, and optionally
  `more_accurate`, a model that was measured to do better, with its numbers and their source. A contract test of the
  packaged catalogue fails for a default without one; a catalogue of a user may leave it out.
- `why` states the terms, the sign-up, and what the model runs on; where the default is an exception, it names a model
  without that obstacle, or says that there is none. The contract test holds it to the license records and backends.
  The exceptions themselves are read from those records when the text is made.
- The reasons are in no key and no plan hash. The catalogue is a source file of `audio.classify`, so its recorded digest
  moves.

## Amendment 2027-01-01: the short name of a model (#1286)

- `catalogue@2.8` adds an entry's `name` and `gives`. `name` is a Python name, unique among the models of a task: the
  generated API has it as a member of `sl.<tool>.models`, and the member is the text of the pinned reference. `gives`
  says in a few words what the model gives, for the table of a tool's models: one text, or one for each of its tasks.
- A name is a promise to code that uses it, so it stays when the revision moves. A model of another id is another entry
  with a name of its own. A contract test of the packaged catalogue holds the names, and fails for a model of a tool
  without one; a catalogue of a user may leave both out.
- The member is a plain string. A key, a plan hash, a run config, and a pipeline's setting see what they see for the
  same text written by hand. Names and texts are in none of them.

## Amendment 2027-01-02: what a model was trained on (#1371)

- **`catalogue@3.0`** (major; `catalogue@2` retired, refused with `CatalogueFormatRetired`). `unclear` is gone: the license
  of the weights alone decides whether a model is refused. `training_data` is new: `{known, datasets, restricted, note,
  source, verified}`. `known` is `open`, `restricted`, `partly`, or `unknown`; each of `restricted` is `{name, terms,
  link}`; `verified` is `{date, how: read}`, with no other way than reading. The words agree with the rest of the entry: one
  is `restricted` when it names a restricted data set, `unknown` when it names none, and `partly` with a note of what is
  missing. A contract test of the packaged catalogue fails for an entry without it; in a catalogue of a user it may be left
  out and counts as `unknown`.
- `execution-context@4.5` adds `model_terms`: for each model of the call, companions included, its license and what is known
  of its training data, in the words the lists and the pages use. It is not fingerprinted. A record written before has none.
- `senselab-tasks@3` (`tasks.json` of the docs site) has `training_data` of a model and of a companion in place of a model's
  `unclear`.
- Training data is in no key and no plan hash.
