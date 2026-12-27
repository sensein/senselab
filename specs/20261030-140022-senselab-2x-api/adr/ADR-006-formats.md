# ADR-006: Formats, versioning and evolution

**Status:** accepted 2026-10-30; amended 2026-10-31, 2026-11-01; last amended 2026-12-26.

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

  **Registered identity tags:** `logical-key@8` (retired: `logical-key@7`; `port-output@1`), `output@3`, `context@5`, `content-root@2`, `audio@4`, `audio-file@1`, `video-file@1`, `video-info@1`,
  `weights@3`, `value@2`, `provenance-id@4`, `data-manifest@3`, `worker-runtime@1`, `fake-output@1`,
  `contract-probe@1`, `prov-activity@1`, `prov-node@1`, `wheel-set@1`, `env-lock@1`, `env-overlay@1`, `launch-env@1`, `vllm-config@1`, `source@2` (retired: `source@1`). **Registered blob tags:** `file@1`, `npy@1`. **Data formats** (a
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
- 2026-12-26: tags and formats of recorded lineage and provenance reads; when a field belongs on a type;
  `logical-key@8` is retired (#850; designed, not built).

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

## Amendment 2026-12-17: `layer-embeddings@1.0`

- 2026-12-17: data format `layer-embeddings@1.0` (`LayerEmbeddings`: finite float `states` `(layers, frames, hidden)` in one `space`, strictly increasing `layers` (hidden-state indices, 0 the embedding layer's output), a span `[start_ns, end_ns)` per frame on `clock_id`, and the frame step `time_step_ns`). It is the output of `audio.embeddings` for any choice but the output layer mean-pooled, which stays `embedding@1.0`; a pooled stack is one frame spanning the item. Its comparison reads `states` under the `embedding` threshold, its spans within one frame, and everything else exact; `holds` is `states`; the `close` identity policy quantises it as `embedding@1` (Phase 4 Task 14b).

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
`run-config@1.0`, and `execution-context@4.0` (was `@3.0`, `@3.1` by Task 20R-S1; Task 20R-S2) in a store entry's `context.json`; `env-record@1.0`, an env root's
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
- A run directory is `<run root>/2x/runs/<plan hash>/`, the run root a caller-owned session's `run_root` (its root unless
  given), else `$SENSELAB_CACHE` (Task 4d-12): `plan.json`, `inputs.json` (what each record's inputs are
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

## Amendment 2026-12-01: one profile loader (Phase 4 Task 7)

- `execution-profile@7.0` replaces `@6.2`. A profile file may `extends:` a packaged profile (`name:version`) or a file,
  `substrate.exclude_nodes` lists add across layers (placement `exclude` adds in `site_placement`), and
  `resource_classes.<name>.workers_per_device` (at least 1, default 1) is read. `execution-profile@6` is retired,
  refused with `ProfileFormatRetired` naming the new keys and that a bare `$VAR` no longer expands. `env_roots` must be
  absolute after expansion, and a profile file that extends another states its own `name`. Packaged profiles are
  `profiles/<name>@<version>.yaml`.
- `run-config@2.2` (additive minor of `run-config@2.1`): the file may carry an `identity` section: `policy`, the name of
  the identity policy in force, and `policies`, the user's own, by name. The packaged file is `run/default@1.yaml` and
  sets `identity.policy: bytes`. A run config is read through `layers.load_profile`; `RunConfigFile.config_hash` is the
  digest of the validated config's values (`canonical_digest()`, computed, never stored), so configs that validate to
  the same values share it however written; `RunConfig.config_hash` reads it. `measures_roots` and `env_roots` must
  resolve to an absolute path through `resolve_root` (`~` expanded, and for measures a leading `${cache_root}` segment),
  the same value every consumer uses.

## Amendment 2026-11-28: typed absence (Phase 4 Task 2)

- `absent@1.0` is a kernel value's wire form: `cause_class` (`content` or `environment`), `cause` (non-empty, from the
  vocabulary below) and `source` (the producing node, provenance only). `source` is not part of the value's digest
  (`Frozen.digest_excluded`), is dropped from stored outputs so one absence from two nodes has one output identity, and
  is an `ignored` field of `comparison@1.0`, which gains that rule kind beside `exact`, `close` and `optional`. Its
  digest is `value@2` over the remaining fields; no new identity tag.
- `absent-causes@1.0` is the vocabulary file `runtime/data/absent_causes.yaml`: content causes `unfitted`, `not-routed`,
  `no-speech`, `out-of-protocol`; environment causes `awaiting-review`, `resource-unavailable`. The runtime checks a
  cause where an absence enters it (decoded outputs, pydra's `Absent`).
- `TaskSpec` gains `absent` (input port to `accept`, `drop` or `fill`; `propagate` is the default and is not listed),
  so every `TaskSpec` digest changes. No key or stored record reads a `TaskSpec` digest.
- An entry whose outputs hold an environment absence is never served: its recorded context notes the classes and the
  reuse hook answers `REPLACE`, so the job recomputes and commits over the entry.

## Amendment 2026-11-28: the graph document `graph@2.0` (Phase 4 Task 3)

This amendment replaces the 2026-11-04 amendment "the graph document".

- **Data format `graph@2.0`**, the graph document of ADR-001 as amended 2026-11-28: `{format, inputs, input_absent,
  nodes, edges, outputs}`.
  - A node's `kind` tells it apart, and an absent `kind` reads as `task`. The kinds and their fields:
    - `task`: `task`, `task_version`, `params`, `backend_params`, `model`;
    - `pipeline`: `graph`;
    - `route`: `cases`, at least one, in order, each `{id, when, graph}` with ids distinct and none `otherwise`; and
      `otherwise`;
    - `loop`: `body`, `until`, `carry` (at least one pair) and `max_rounds` (at least 1).
  - A root node may carry `over`, a dataset grouping key. A nested graph's nodes may not.
  - An edge's `kind` is `plain`, `map`, `gather` or `collect`. A `collect` edge, and only it, carries `position`,
    dense from 0 over the edges into one port. Only `collect` edges share a port.
  - `input_absent` gives a graph input `accept`, or `drop` for a list input.
  - A nested graph is the same document. Its `format` is not part of any identity.
  - Published as `runtime/data/graph@2.0.schema.json` (2020-12, regenerated and drift-checked).
- **Reading.** A reader reads any minor of `graph@2`, and a document without `format` is read as `graph@2.0`.
  - A later minor may add fields at any level; the reader ignores them.
  - A later minor may also add a node kind, an edge kind or a port type. A reader that meets a kind it does not know
    refuses the document with `UnknownGraphKind`, naming the document's format. This is not reported as corruption.
- **`graph@1` is retired.** `read_graph` refuses it with `GraphFormatRetired`, naming `graph@2.0`. Every `graph@1.0`
  field reads unchanged under `graph@2.0`. `graph@1.0.schema.json` is deleted.
- **Identity tag `graph@2`** replaces `graph@1`. It is the digest of the canonical JSON:
  - no `format` at any level;
  - no field at its declared default, at any level, except a node's `kind`;
  - nodes sorted by id at every level, edges by source, target, kind and position, and a route's cases in their order.

  A minor that adds a defaulted field therefore changes no digest. A field's declared default never changes within a
  major: changing a default is a major change. A graph holding a later minor at any level has no digest under a
  `graph@2.0` reader. `logical-plan@1` keeps its tag: the graph enters as its `graph@2` digest, so every plan hash
  changes with the tag.
- **`TaskSpec` gains `like`**: an output port mapped to the input port whose concrete type it takes. Every `TaskSpec`
  digest changes, but no key or stored record reads one. A task port may be `bool`.

## Amendment 2026-12-01: identity policies (Phase 4 Task 4b-1)

An identity policy is a name for a set of registered per-type hashers, and nothing more. Matching stays pydra's exact
checksum comparison over the digests the hashers give; a policy holds no comparison, no threshold, no candidate set
and no sketch. A result is served across policies only under an all-exact key (ADR-002 amendment 2026-12-01).

- **Data format `identity-policy@1.0`**: `{format, name, types}`; `types` maps a kernel type `<name>@<major>` to a
  hasher `{canonical, precision}`. `canonical` is `exact` (every leaf as it is) or `quantised` (a numeric leaf whose
  index-free path matches a key of `precision` becomes its bucket index under that key's grid `{step, relative}`). A
  `quantised` hasher has a non-empty `precision` and an `exact` one has none. A type without an entry is hashed exact.
  - A field path is dotted below the type's own `format` leaf, a list index written `[n]` and matched as `[*]`; `*`
    matches any characters. Where several `precision` patterns match, the one with the most literal characters wins,
    then the first in sorted order, so the order a policy lists them in carries no meaning.
- **The bucket rule.** A grid is a tolerance as a precision: `step` is `np.allclose`'s `atol`, `relative` its `rtol`.
  With `r = max(relative, 2**-40)`, `seam = step / r` and `S = floor(1 / r) + 1`, the bucket of a float `x` is
  `floor(x / step)` while `|x| <= seam` and `sign(x) * (S + floor(log(|x| * r / step) / log(1 + r)))` above.
  - `r` has the floor `2**-40` because a float64 logarithm cannot resolve a relative bucket narrower than that; it is
    also what keeps every index below `2**53` in magnitude, so no index overflows and each is exact in float64. A grid
    with `relative` 0 is therefore linear to `2**40` steps and relative above: past `2**40 * step` a bucket is wider
    than `step`, so a hit there can be farther apart than the tolerance. No full-scale signal reaches it.
  - `S` is the first index above the positive linear range, so on the positive side linear and logarithmic indices
    never meet. On the negative side the last linear bucket and the first logarithmic one share the index `-S` when
    `1 / r` is not a whole number; the merged bucket is narrower than `atol + rtol * |x|`, so it admits no hit the
    tolerance would refuse.
  - NaN is the bucket `-2**63`, `+inf` is `2**63 - 1` and `-inf` is `-2**63 + 1`, none of them an index. `-0.0` is
    `0.0`. `step` is at least the smallest normal float; a threshold with `atol` 0 is not a grid, and its field is kept
    exact.
  - An integer leaf, an int64 array or a Python or numpy integer alike (a `*_ns`), under a grid with `relative` 0 and a
    whole-number `step`, has the bucket `(x + step // 2) // step`, computed without overflow, so a bucket is centred
    on each multiple of `step` and an edge never sits on a frame multiple. Any other integer is bucketed as a float.
  - Elements are bucketed `2**16` at a time, so the temporaries do not grow with the array.
  - The canonical form holds bucket indices, not rounded floats, so outputs that differ by far less than the precision
    hash equal. Two values in one linear bucket differ by less than `step`, so a hit is never farther apart than the
    tolerance; two values within the tolerance that straddle an edge miss, which costs a recompute and nothing else.
- **What a type is not made of (P-14)** is declared by the type, `Frozen.identity_ignore`, and left out under every
  hasher of every policy, the exact fallback for a type a policy does not name included. A policy cannot omit or change
  it: a hasher has no field for it. `Recording` (and so audio) declares `identity` and `anchor.*`, `PlainText` declares
  `identity`; a lint requires every kernel type with an `identity` leaf to declare it, and an `anchor` if it has one.
  A recording's identity is its samples, not its place.
- **Content identity.** `input_identity(value, hasher)` (`kernel/content.py`; the hasher defaults to `EXACT`, so one
  exact rule remains) is `"content:" + value_digest("identity-form", {"hasher": <the hasher>, "form": <the canonical
  form>})`, the hasher in the digest so an exact and a quantised identity of one input differ. The form is the value's
  wire form without the type's `identity_ignore` and with bucketed leaves replaced; a kernel value held in a list or
  mapping is projected the same way, its paths relative to its own root. No new tag: `value@2`.
  - A text keeps its own identity under every hasher.
  - A file-backed value is a source, and its identity is its content digest under every hasher: a recording holding a
    stamped group has its own identity, a stamped regular group the digest of its fields with the file's content
    root. The path and the stamp's stat fields never enter it, so one file at two paths is one identity, and a source
    not decoded is identified without being read.
  - **Bind-time identities change once (no back-compat).** `bind_input` names an input by `input_identity`, so every
    input identity except a text's and a source's moves, from `canonical_digest`, `value_digest("json")` or `audio@4`
    to the `identity-form` digest (289 of 293 value-contract samples). A store written before this misses on those
    inputs and never hits wrongly, because the digests differ. The store and key tag bump happens in Task 4b-2, when
    keys start using the new identities.
- **Data format `identity-policies@1.0`**, `runtime/data/identity_policies.yaml`: `{format, policies}`, a policy's name
  to its types, each `{canonical}` with `canonical` `exact` (the default) or `quantised`. A `quantised` type takes its
  precision from that type's `close` fields in `comparison@1.0`, each field's run-config threshold read as `atol` to
  `step` and `rtol` to `relative`, so a policy states no tolerance the comparison does not. A `quantised` type with no
  `close` field, and a type that is not a kernel type, are refused. A policy is built when asked for, so one that
  cannot be built blocks no other.
- **Packaged policies**: `bytes` and `close`; their names are disjoint from `ReusePolicy`'s, and registering a name in
  use, or a different policy under a registered name, is refused. The default is `bytes`.
- **Policy slice.** `policy_slice(applied)` is `identity_digest("identity-slice@1", {type: hasher})` over the
  non-exact hashers of `applied`, a mapping from kernel type to the hasher actually applied (`effective_hasher`: `EXACT`
  for a source and a text, else the policy's). An exact hasher contributes nothing, so the slice is one constant
  whenever every hasher applied is exact, and it names no policy.
  - **A job's slice covers its inputs' effective hashers only.** A job whose inputs are all exact computes the same
    result under any policy, so a job reading sources has one key under every policy.
  - **Output port identities are taken under the reader's hashers.** A downstream job keys on identities its own run
    computed, or on identities recorded in the entry's `senselab` section by a run whose policy has the same `slice`
    (`policy_record`), which gives every value the same identity (ADR-002 amendment 2026-12-01).
  - **A job's slice is per input port.** `keys.identity_slice` digests, per upstream-fed port, the hasher digest of
    each value it read (`content_identity`'s `hasher`, a gather's in position order); a port whose values were all
    hashed exact adds nothing.
- **Identity tags** `identity-slice@1` (above) and `identity-policy@1` (`identity_digest` of a policy's `model_dump`,
  name included) are registered.

## Amendment 2026-12-01: content keys on every edge (Phase 4 Task 4b-2)

| Name | Kind | Change |
|---|---|---|
| `logical-key@8` | identity tag | New: the key gains `identity_slice` (`keys.identity_slice`). `logical-key@7` is retired. |
| `identity-slice@1` | identity tag | Unchanged tag; it now digests, per port, the hasher digests of the values read, and one value's applied hashers by type (`policy_slice`). |
| `port-output@1` | identity tag | Retired: an upstream input is keyed by its content identity (ADR-002 amendment 2026-12-01). |
| `plan-fragment@4.0` | data format | Replaces `@3.0` outright: `reads`, per job and port, the producers' `UpstreamRef`s `{key_digest, outputs, port, port_identity, port_hasher, length_ns}`, replaces `upstream` and `gathered`. |
| `senselab-identity@3` | store identity | Replaces `@2` outright; a store of any other identity is refused. An entry's `senselab` section holds `ports` (`{port: {identity, hasher}}`) and `identity_policy` (`{name, digest, slice}`). |

Stored port identities are read without a form version, so any change to the canonical form or to a packaged hasher's output bumps `senselab-identity`; `test_canonical_form_and_packaged_hashers_are_pinned` holds golden identities of a fixed value under each packaged policy.

## Amendment 2026-12-01: element splits and result scalars (Phase 4 Task 4c)

| Name | Kind | Change |
|---|---|---|
| `plan-fragment@5.0` | data format | Replaces `@4.0` outright: an `UpstreamRef` gains `item`, the index of the element read from a list port, whose identity and hasher digest its `port_identity` and `port_hasher` then are. Non-additive: a reader that ignores `item` would read the whole list. |
| `plan-fragment@5` | identity tag | Replaces `plan-fragment@4` in `DIGEST_TAGS`. |
| `senselab-identity@4` | store identity | Replaces `@3` outright. An entry's `senselab` section holds `ports`, `elements` (`{port: [{identity, hasher}, ...]}` per `list[T]` port), `scalars` (`{port: true, false or an absent@1.0 form}` per `bool` port), `elements_read` (`[[input port, ElementRef], ...]`) and `identity_policy`. |

`ResultRef` gains `element_identities`, `element_hashers` and `scalars` (a strict `bool` or an `Absent`); `ElementRef`
is new. Neither is a persisted format of its own: a `ResultRef` is a run's in-memory record and a compiled node's pydra
output.

## Amendment 2026-12-03: `execution-profile@8.0` (Phase 4 Task 4d-4)

- `execution-profile@8.0` replaces `@7.0` and drops `model_cache_budget_bytes`: host backends' state is budgeted by
  the pool worker's resident set, at the class's memory grant and the device memory its worker sees
  (`execution.md` amendment 2026-12-03). `execution-profile@7` is retired, refused with `ProfileFormatRetired` naming
  the dropped key and what budgets instead.
- Amended 2026-12-07 (Task 4d-4 fix round 1), within `@8.0` since no key changes: a class's `memory_cap_bytes` is also
  each pool worker's device grant (pydra `gpu_mem` = cap × `workers_per_device`), and a class of a non-local substrate
  must state `mem_bytes`; a pool over one that does not is refused with `ClassMemoryUnstated` naming the key.
  Amended 2026-12-08 (Task 4d-1g, pydra r13; ADR-009 r13 amendment): that refusal is gone, and `ClassMemoryUnstated`
  no longer exists. A Slurm class without `mem_bytes` reads its allocation's share at worker start; a worker whose
  allocation sets no memory exits there with pydra's `WrongHardware` (exit 4), claims nothing, and its class breaks
  after `start_failures` such starts.

## Amendment 2026-12-08: the entry of a compiled node (Phase 4 Task 4d-7)

- A node's entry holds its outputs as `port_<p>` (each port's stored form), `scalar_<p>` and `elements_<p>` (each
  element's `{identity, hasher}`); the `senselab` section of its context holds the output identity, `ports` (each
  port's `{identity, hasher}`), `lengths_ns` and `element_lengths_ns`, and no longer `scalars` or `elements`. The
  store identity stays `senselab-identity@6`; an entry of the old layout is not read by the new code (no back-compat).
- `ElementRef.entry` (an `EntryAddress`) replaces `key_digest`; its registered digest is unchanged, so no checksum
  moves. The `senselab:elementsRead` attribute and the section's `elements_read` list it so.
- `JobDoc` is retired: a pool job carries a `portable.JobCarry` in its unkeyed `carried` field, on the private-pickle
  payload path. `senselab-job@1` (a JSON job) is not introduced: see execution.md amendment 2026-12-08.

## Amendment 2026-12-08: `run-event@5.0` (Phase 4 Task 4d-9)

- A `blocked` or `cancelled` event carries `upstream`, the nodes whose failed or cancelled jobs it reads; no other kind
  does. `run-event@4` is retired (no back-compat): a run directory holding it is refused with the format named.

## Amendment 2026-12-08: the deleted queue's remnants (Phase 4 Task 4d-10)

- `plan-fragment@8.0` replaces `@7.0` outright: a fragment no longer names an `admission` or counts its `attempt`
  (nothing read either since the queue went). `plan-fragment@7` is retired and refused with the format named. A
  fragment is an in-memory document; no store or run directory holds one.
- The identity tag `plan-fragment@7` leaves `IDENTITY_TAGS` with no successor: no queue item is named by its fragment.
- `run-event@5` loses the kinds `claimed`, `yielded`, `verify` and `reclaimed` and the `lease` field (`LeaseBreak`),
  which no writer logs since the queue went; `RunStatus.reclaimed` goes with them. The major is unchanged: no
  `run-event@5` line was ever written with them. A job is `running` once its `started` events match its `queued`.
- The result-store entry (`store@6/`, `result@2` and `execution-context@4` members) has no reader or writer in 2.x:
  results are entries of pydra's `PortableStore` alone (Task 4d-7). An old `store@6/` tree can be deleted.
- An item failure crosses the pool as pydra's `Result.fault` or `PoolJobFailed.fault`, its type, message and gap the
  item's own; the `senselab-fault@1` message prefix is retired. A `policy` fault that is a gap is read back as an
  infrastructure gap (an input gap), any other `policy` fault as content.

## Amendment 2026-12-09: node paths (Phase 4 Task 5)

A node id in a plan's documents is a path (`NodePath`, `<pipeline>/<id>` for a pipeline's node). A reader of an
earlier major refuses a path, so each format takes a major bump (ruling of 2026-12-09), not the minor first written for
Task 5. The previous majors are retired and refused with the format named; no reader of them remains.

| Name | Kind | Change |
|---|---|---|
| `logical-plan@2.0` | data format | Replaces `@1.0`: `models` and `profile_slices` are keyed by the paths of the task nodes at every level. `logical-plan@1` is retired. The plan-hash tag `logical-plan@1` is unchanged. |
| `placement@4.0` | data format | Replaces `@3.0`: `nodes` and `licenses` are keyed by path. `placement@3` is retired; a run directory holding it is refused with `PlacementFormatRetired`. |
| `plan-fragment@9.0` | data format | Replaces `@8.0`: `node` and each job's `JobRef.node` are paths. `plan-fragment@8` is retired. |
| `run-event@6.0` | data format | Replaces `@5.0`: `node`, `job.node` and `upstream` are paths. `run-event@5` is retired. |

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

## Amendment 2026-12-11: times on a model grid carry their step (Phase 4 Task 4b-4)

| Name | Kind | Change |
|---|---|---|
| `transcript@3.0` | data format | Replaces `@2.0`: `Transcript` adds `time_step_ns`, a positive integer ns, required when a span is timed. Non-additive (a `@2` reader would ignore the step a frame tolerance reads), so a major. `transcript@2` is retired and refused with `WireFormatRetired`. |
| `intervals@2.0` | data format | Replaces `@1.0`: `Intervals` adds a required `time_step_ns`. `intervals@1` is retired. |
| `events@2.0` | data format | Replaces `@1.0`: `Events` adds a required `time_step_ns`. `events@1` is retired. |
| `comparison@1.0` | data format | Gains the rule kind `{close: frames, frames: <n>}`, as `ignored` was added (amendment 2026-11-28): within `n` steps of the value's own `time_step_ns`. Its keys become `transcript@3`, `intervals@2` and `events@2`, each with `time_step_ns: exact`; their span and turn columns compare under `frames: 1`. `extent.*` keeps `time_ns`. |
| `identity-policies@2.0` | data format | Unchanged format; its `close` keys become `transcript@3`, `intervals@2` and `events@2`. A `frames` rule is a `FrameGrid` precision, resolved per value to `Grid(step=n * time_step_ns, relative=0)`. |
| `senselab-identity@8` | store identity | Unchanged. The hasher of every type whose comparison did not change dumps as before (`test_canonical_form_and_packaged_hashers_are_pinned` holds), so no stored `close` identity moves. The changed types have new tags, and the `transformers`, `crisperwhisper` and `pyannote` backends version `2`, so their keys are new and no old entry is reached. |

A value written by hand states the resolution its times were written at (1 ns for times rounded from seconds);
migrating a stored value is recomputing it (`migration-ledger.md#retired-wire-formats`).

## Amendment 2026-12-12: frames are a run-config threshold; `close` is the default (Phase 4 Task 4b-4, review)

| Name | Kind | Change |
|---|---|---|
| `run-config@2.3` | data format | Additive minor of `@2.2`: `thresholds` may name a kernel type that has a frames rule, `<type>: {frames: n}`, `n >= 0`. Unnamed, the type takes `comparison.yaml`'s `frames`; the loader writes it in, so every loaded config states it and it is in `config_hash`. `0` is exact (P2-95). Another key under such a type, or `frames` under a named threshold, is refused with `UnknownThreshold`. `identity.policy` is `close` in the packaged config. |
| `parity-comparison@1.1` | data format | Additive minor: `frames`, the frames each kernel type with a frames rule was judged within, beside `thresholds`. |
| `comparison@1.0` | data format | Every frames rule of one type states one `frames`; a table whose rules of one type disagree is refused. |

Times on a model grid are at a resolution of `time_step_ns`, not necessarily multiples of it (crisperwhisper puts a short gap's edges at its midpoint). Under `close` a time moved by one frame is within tolerance for comparison but a miss for reuse, never a wrong hit (owner ruling 2026-12-11).

## Amendment 2026-12-13: dataset profiles (Phase 4 Task 8)

| Name | Kind | Change |
|---|---|---|
| `dataset-profile@1.0` | data format | New, amended in place before release (nothing was written): `{format, name, entities: {name: {source, level}}, sidecar: {field: key path}, views: {name: {suffix, kind, layout}}, fitted: {name: fitted}, artifacts: {name: {uri, sha256}}}`, a `fitted` value a finite number, null or a mapping of slice-part keys to the same, read by `load_dataset_profile` through `layers.load_profile("dataset", ...)`; unknown keys are refused. A `layout` is `{time_column, columns: {column: ChannelInfo}, rate, clock_id}` with a time column, a rate or both. A task's `dataset.<section>.<key>` slice names one of the five sections, and its path may hold `{param}` parts filled from the node's params at plan time; its `profile-slice@1` identity is taken at the resolved path. A fitted slice holding null at or under its resolved path enters as null, so its node is `Absent(content, unfitted)`. A `dataset.artifacts.<key>` slice names one whole artifact and enters as the artifact's `sha256` alone. `TaskProtocol`, the `protocol` view, `lexicons` and `cohort` land with their first reader in a later version (owner decision 33). |
| `senselab-vocab@2.2` | data format | Additive minor of `@2.1`: `senselab:IgnoredInputs` (a `prov:Activity` naming the plan it acknowledges) and `senselab:ignored` (`rdf:JSON`, the root-relative paths a dataset's source did not read, as a list per reason; Phase 4 Task 9). A `@2.1` reader ignores both. |

## Amendment 2026-12-13: the code-version record replaces the source-digest check

| Name | Kind | Change |
|---|---|---|
| `source@2` | identity tag | Replaces `source@1`: the digest of one module's source, parsed and unparsed with every bare string statement (docstrings, attribute docstrings) and each class decorator's `version` argument removed, then encoded ASCII with `backslashreplace`, so comments, formatting, docstrings and the interpreter's Unicode database do not move it. |
| `code-versions@1` | data format | New; replaces `source-digests@1`, which was never written. `packages/senselab/src/senselab/data/code_versions.json`: `{format, declarations: {<task> or <task>/<backend>: {version, sources: {dotted module: source@2 digest, <package>/<path>: file@1 digest}}}}`, sorted. Written only by `scripts/record_code_versions.py`; a lock-like record, not config, so it carries no derivation. Amended in place before release. |
| `TaskSpec.data_sources`, `BackendSpec.data_sources` | declaration field | The packaged files the implementation reads, as `/`-separated paths under the declaring module's top-level package. Not part of any key. |

**Rule.** A declaration's implementation is the module that declared it (recorded by the registry, `Registry.module`),
for a backend also its `worker` and `worker_sources` modules, closed transitively over their imports from the same
top-level package and from `senselab_core` and `senselab_worker` (the vendored pydra tree excluded; its own checks
pin it), plus the bytes of its `data_sources`. A `resources.files(...)` read in a module of the declaring package in
that closure must be one of the entry's `data_sources`, and its path must be built from string constants
(`UndeclaredData`). The set comes from the registry after `register`, never from paths. The contract test
`packages/senselab/tests/code_versions_record_test.py` (also a pre-commit hook) fails when a declaration has no entry,
an entry has no declaration, an implementation changed at the recorded version, a version is below the recorded one,
or a bump is not yet recorded. For a change at an unchanged version the author chooses: the output changed, so raise
the version and run `uv run python scripts/record_code_versions.py`; or it did not, so run it with
`--output-unchanged <name>`, or `--output-unchanged-from <module or data file>`, which re-records only the entries
that source alone moved. A new declaration needs `--new <name>`, and a missing record is refused, so no entry is
re-recorded without a name. The script records removed and bumped entries without a flag and refuses everything
else, writing nothing. The `pre-commit` CI job prints every entry re-recorded at an unchanged version against the base
branch's record (`--attested-against`), for the reviewer.

**Shared and kernel modules.** A change to a shared module fires every declaration whose closure holds it: a
`senselab_core/kernel/declare.py` edit fires all 32 entries today, `signal/tasks/series.py` 12. A refactor is cleared by
one `--output-unchanged-from <module>`, which still names what moved. Hashing only the defining and worker modules
missed exactly the class of change the check exists for: `signal.resample` changed output through module-level code
while its class bodies did not move (Task 11a review). The baseline is the committed record, not the merge-base with
`2.x`, so the CI job `source-digests` and `scripts/check_source_digests.py` are removed.

## Amendment 2026-12-14: intervals carry value columns (Phase 4 Task 11c)

| Name | Kind | Change |
|---|---|---|
| `intervals@3.0` | data format | Replaces `@2.0`: `Intervals` adds optional value columns, `values` (one row per span, one column per name; a NaN, held as the canonical quiet NaN, is a missing value, amended in place 2026-12-15) with `value_names` and `value_units`. Non-additive for a reader that drops them, so `intervals@2` is retired and refused on the wire. |
| `comparison@1.0` | data format | Unchanged format; `intervals@3` compares `values` under the `value` threshold and `value_names` and `value_units` exact. |
| `identity-policies@2.0` | data format | Unchanged format; its `close` key becomes `intervals@3`. |

## Amendment 2026-12-16: a segment a backend left unplaced is an event (Phase 4 Task 19)

- `run-event@9.0` replaces `@8.0`: kind `unplaced` records one segment of a job's item that its backend left without
  spans. It names the job (`job`, `key`) and carries `unplaced`, an `Unplaced` of `segment` (the index in the
  transcript), `backend`, `fault` (`content`, `resource` or `infrastructure`) and `message`; no other kind carries one.
  It follows the job's `finished` or `cache_hit`, is no job's state, and status does not count it. A new kind is a
  major: an `@8` reader would quarantine the line it cannot read. `@8` is refused with `FormatRetired`.
- `senselab-vocab@2.3` (minor, additive): `senselab:unplaced` (ADR-010 amendment of this date).
- A worker's item reports it as `notes`, a list of `Unplaced` records (`senselab_worker.notes.unplaced`), a sibling of
  `outputs` in its result (`{"outputs": {...}, "notes": [...]}`, on the wire a key of the result line next to
  `outputs`). A result with `error` carries none, and a result whose notes are no list of objects is refused. The
  worker protocol line gains an optional key that a reader ignoring unknown keys skips, so its format does not change.
  The host reads the notes out in `warm._settled`; a note that is no `Unplaced` fails its item with a content fault. A
  port name that starts with an underscore is reserved and refused when a task is declared (`TaskSpec`).
- The notes of a result are recorded with its entry (the `notes` of the recorded `senselab` section), so a result served
  from the store logs its events again. Keys, checksums and the store identity are unchanged.

## Amendment 2026-12-20: the video format and its tags (Phase 4 Task 29b)

- New wire format `video@1.0` (ADR-005 amendment of this date), read as `video@1`. Its comparison is exact on every field,
  and no identity policy lists it, so it is hashed by its own identity under all of them.
- New identity tags `video-file@1` (a video file's content root, which is a `Video`'s identity) and `video-info@1` (the
  digest of an empty description, which a container stamp's `header` holds: the host describes no stream).

## Amendment 2026-12-23: clock frames in fragments, events and entry records (ADR-002 amendment of this date)

- `plan-fragment@11.0`: an `UpstreamRef` carries `clocks` (`ValueClocks`: the clock ids the stored value carries and,
  for a recording or video, its identity and origin), `frame` (the value's live anchors, a `ClockFrame`) and `unbound`
  (the clocks the jobs that gave the value bind differently, served canonical). `plan-fragment@10` is retired.
- `run-event@11.0`: a `finished` or `cache_hit` event carries the `port_frames` and `element_frames` its result is
  served on and its `unbound_clocks`; no other event does. `run-event@9` and `@10` are retired.
- The recorded `senselab` section of an entry gains `port_clocks` (`{port: ValueClocks}`) and `element_clocks`
  (`{port: [ValueClocks, ...]}`); both are in `RECORDED_PORTS`, and an entry lacking either is replaced at its own
  address and run again. An origin is an offset within content in int64 ns. No frame and no absolute start is recorded
  in an entry, so no stored integer is a wall-clock time.
- `PortRef.clocks`, `ElementRef.clocks`, `UpstreamRef.frame` and `unbound`, `ResultRef.port_frames`, `element_frames`
  and `unbound_clocks` are outside every registered digest. A frame's `absolute_start_ns` is an int64 carried exactly by
  the fragment and event encodings (JSON integers, not the I-JSON canonical form), past 2^53.

## Amendment 2026-12-26: the kernel type `recognizer-agreement@1.0` (PR #822)

- ADR-006: the kernel type `recognizer-agreement@1.0`. It is the first type to nest other kernel values, so
  `compare_test.py` now looks up each field's rule in the value that holds it, as the runtime does.

## Amendment 2026-12-26: lineage and provenance reads (#850)

ADR-002 amendment of this date. **State: designed, not built,** except the correction at the end.

| Name | Kind | Change |
|---|---|---|
| `lineage@1` | identity tag | New: an entry's address and its `reads`. |
| `provenance-read@1` | identity tag | New: the answer to a port's declared provenance query. |
| `senselab-identity@9` | store identity | Replaces `@8` outright. An entry's `senselab` section gains `reads`, `lineage` and, for a declaring port, `provenance` (`{port: {query, answer}}`). `reads` replaces `elements_read` and `used`. |
| `plan-fragment@12.0` | data format | Replaces `@11.0`: an `UpstreamRef` carries its entry's `lineage` and, for a declaring port, the digest of its answer; an `AbsentRead` carries the entry, port, item and `lineage` of the job that stored it, or that its producer is not named. |
| `catalogue@2.3` | data format | Additive minor of `@2.2`: an entry may carry `precision`, recorded for its `(id, revision)` (#849). |
| `senselab-vocab@3.0` | data format | Replaces `@2.3`: a term is removed (ADR-010 amendment of this date). |

- `reads` and `lineage` join the sections an entry must hold to be served; one lacking either is run again at its own
  address.
- **When a field belongs on a type.** A kernel type carries a field only when its value cannot be interpreted without
  it, as `Embedding.space`. How a value was made is provenance, not a field: a field would make equal content from two
  producers unequal, could be written by hand, and would leave out params that change the output.
- **Correction: `logical-key@8` is retired.** The registered-tag list of the 2026-10-31 amendment still names it. A job's
  key is pydra's record of its compiled node, whose values digest under `senselab_call@1`, `senselab_content@1`,
  `senselab_scope@1`, `senselab_env@1` and `senselab_worker@1`. The registry is `IDENTITY_TAGS` and `BLOB_TAGS` in
  `senselab_worker.digest`; `DIGEST_TAGS` in earlier text means these.

## Amendment 2026-12-26: `fixture-budget@3.0` (#834)

`fixture-budget@3.0` replaces `@2.0`: `exempt_prefix` (one path prefix) becomes `exempt`, a list of paths. An entry that
ends in `/` is a folder, any other is that one file; an empty list or entry is refused. The generated code-version record
is exempt beside the env locks, since both grow with each backend and neither is a fixture.

## Amendment 2026-12-26: `embedding-groups@1.0`

**State: designed, not built.** The output of grouping embeddings of one space (`signal.group_embeddings`): one row per
embedding in input order, with a `status` (`grouped`, `unsure`, `left_out`), a `label` exactly when it is grouped, a
`reason` exactly when it is not, `similarity` and `second_similarity` (its mean cosine to the members of the two most
similar groups, itself left out), and `nearest` and `second_nearest`, the labels of those groups. Only `label` assigns.
For a grouped row the first pair is always its own group; an embedding alone in its group has no similarity to it, so
`similarity` and `nearest` are empty there and the second pair names the closest other group. An empty similarity is NaN,
as in the other kernel types. The task takes the two limits as one param, `band`, so neither can be given alone.
The value also holds `space`, `same_from`, `different_below` and `may_be_one` (`first`, `second`, `similarity`).

- `Intervals` does not fit: it needs a label on every row, so an unsure embedding would be counted as a person.
- The value holds the space and the bands it was made with, since a similarity cannot be read without them, and the pairs
  of groups that may be one. Counts are derived from the rows. It holds no vectors.
- Labels are local to the call (ADR-007, amendment of this date).

## Amendment 2026-12-26: one `env-record@1.0` per build (#981)

An env record is at `<root>/<name>[-<tag>]-<id>.json`, one for each build, beside the build's directory `<name>[-<tag>]-<id>`.
Before, `<name>[-<tag>].json` held the current build only, so two unlike hosts that shared a root replaced each other's.
The fields and the format tag are unchanged; records under the old name are not read, so each env is built once more.
This replaces the file name given in the amendment of 2026-11-01 and in the lists of stored formats.

- **Which build is used:** the newest record of the lock and torch index whose directory is there and, when the workers run on
  this host, whose interpreter runs. Only a missing, not executable or wrong-format interpreter, or one that ends with an
  error, counts as not running; no answer in time or a passing error means that it is not known, and the build is used.
- **On a cluster nothing is tried,** since the coordinator is not the node that runs the worker. Local and cluster runs need
  `env_roots` of their own until a node chooses for itself (#984).
- **Identity is unchanged:** the context holds the env's lock and wheel set, not the build, so stored results stay served.

## Amendment 2026-12-27: exact identity for values without a known scale (#916, #937)

Under `close`, embeddings, layer embeddings, trials, accelerometry, generic recordings, their regular groups and metrics
are now hashed exactly. The fixed steps suited one scale only, so clearly different embeddings, or recordings in tesla,
shared a key and could be served each other's result. `audio@3` keeps its step of 1e-6 of full scale. A near-equal value of
an exact type now misses the store, which costs a computation and never gives a wrong result.

`code-versions@3` replaces the earlier format: it names the sources that every declaration has once.

## Amendment 2026-12-27: `embedding-groups@1.0` as built (#972)

This replaces the state "designed, not built" of the amendment of 2026-12-26 and adds to it.

- **New fields:** `clustered`, how many embeddings were compared with one another (of more, a sample was, and the others
  joined the groups found in it); `lowest_similarity`, per group the lowest cosine between two of its members, NaN for a
  group of one; `may_be_one_count`, how many pairs of groups are at least `different_below` alike, of which `may_be_one`
  lists the closest `max_pairs` (default 100).
- **`band` must be given** while no space has a packaged value. The first packaged value makes it optional for every
  space, so one without a value is then refused only in the worker.
- **When a row is unsure:** because of a second group that has a label, or because it is nearer to a cluster that was left
  out than to its own group. Counting every cluster left out was tried first: a few noisy turns then made most rows
  unsure. The number of such clusters is reported and is not a sign of another person.
- **Cosines and the band are held to 9 decimals,** so that a value at the end of the band is not under it by rounding.
- **Two people are normally in one group, without a warning,** when the mean similarity between their recordings is above
  `same_from`, however many recordings there are. Noisy recordings lower that mean and do not prevent the merge. No rule
  that was compared avoids this. All of it was measured on made-up vectors; no real voice or face was.
- The type is hashed exactly under `close`: its values have no comparison threshold.

## Amendment 2026-12-27: `embedding-rows@1.0` and `embedding-groups@2.0` (#1006)

- **`embedding-rows@1.0`** (`EmbeddingRows`): many embeddings as one value. `vectors` has a row for each thing embedded,
  `space` names the model they came from, and `missing` holds a cause for each row without an embedding. Such a row
  keeps its place and is NaN throughout. There may be no rows.
- **`embedding-groups@2.0`** replaces 1.0 without a migration, since nothing with 1.0 was released: version 1 is
  refused. A task that groups embeddings takes `Embedding` and `EmbeddingRows` values in one list and says for each row
  which value it came from (`source`). A value that was absent as a whole is named by its place (`absent_source`) and
  its cause (`absent_cause`).
