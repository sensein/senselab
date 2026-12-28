# ADR-002: Identity v2. Exact keys over portable facts, a recorded context, and a reuse policy

**Status:** accepted, 2026-10-30; last amended 2026-12-26. Supersedes the key in design §4.8 as of commit `6c6e4dd5`.
Principle P-38.

## Context
- Architect review §2 (R-39): keys hashed upstream *keys*, so identical upstream output still
  invalidated downstream.
- §3 (R-40): env identity was the whole lock plus the platform, giving near-zero hits across hosts.
- §4 (R-41): the decoder, system libraries and driver stack change outputs but were not keyed.
- §8 (R-44): identity of long and large inputs.
- The owner: hashes judge exactness, not distance. Function and environment hashes differ between
  macOS and Linux (pydra #777 for function hashing, #776 for generic objects), and a user may accept
  outputs that are the same or close.

## Decision

**1. Logical key: exact, and portable across machines.**
```
{schema, task, task_version, backend, backend_version,
 model weight identity, params and backend params (RFC 8785 JCS canonical JSON),
 input identities, declared profile slices,
 batch formation and chunk grid, when the backend declares them output-affecting}
```
- **Input identity** is the hash of the raw content bytes for source data. For derived data it is
  the upstream **output** identity: the hash of the canonical serialised output (ADR-006). An
  upstream change that reproduces identical output therefore leaves downstream keys unchanged
  (early cutoff).
- **Cached outputs are clock-relative.** An input's identity is its content, not its `TimeAnchor`, so two
  recordings of one content on two clocks share a key; a stored output carrying a `clock_id` is re-bound to
  the consumer's anchor when it is served.
- **Long and large inputs** use chunked content identity: a hash list over fixed-size byte chunks.
  A time-range read is identified by the chunks it touches plus the range.
- **Identities are typed, not free strings.** The key refuses a ref, a path or bare hex where an
  identity belongs:
  - the model is a `ModelIdentity` (`id`, `identity`), built from a pinned
    `ResolvedModel` by `key_identity()`; an unpinned model raises `UnpinnedModel`. A hub model is its repo
    id plus the resolved 40-hex commit; a `url` or `local` model has `id` null and the digest of its weights
    (see the 2026-11-01 amendment);
  - an input is `content:<64 hex>` (source bytes) or `output:<64 hex>` (an upstream output
    identity);
  - a profile slice is `profile:<64 hex>`.
- **Params are canonical by declaration.** A task's params fields must have one canonical JSON
  form (JSON scalars, `Literal`s of them, `str`-valued enums, lists, tuples, `str`-keyed mappings,
  unions and nested params). The registry refuses `set`, `frozenset`, `Decimal`, `datetime`,
  `Path`, `bytes`, `Any` and `object`. A generated contract builds every declared backend's key
  under two `PYTHONHASHSEED` values and requires one digest.
- **The digest is taken at construction** (`identity_digest("logical-key@7", fields)`, ADR-006), so a
  key that validates can be digested.
- **A server backend's key holds its service's attestation** (`service`: engine version, served model, model
  identity, config digest), as design I-8 requires; `key_for` refuses a server backend's call without it and any
  other backend's call with it (ADR-003, amendment 2026-11-07).
- **Versions are declared, not hashed.** `task_version` and `backend_version` are bumped by
  developers. The committed record `data/code_versions.json` holds each declaration's version and the
  digest of its implementation (amendment 2026-12-13, ADR-006); a contract test fails when the
  implementation changed at the recorded version, and the author either bumps the version (the output
  changed) or re-records at the same version with `--output-unchanged` (a refactor).
- **What is never hashed:** function code, Python objects and environments.

**2. Execution context: recorded with every result, never part of the key.**
- the env lock sha, platform tag and installed wheel-set hash;
- the numerics class: device type, architecture, precision mode;
- decoder and resampler identity;
- driver stack (CUDA driver, cuDNN);
- host;
- the protocol identity (worker runtime and wire version);
- how the model's weights were reached (`model_source`: `hf`, `url` or `local`).

**3. Reuse policy,** in the run config, decides whether a stored result with key K and context C′
may serve a request in context C:

| Policy | A result from context C′ is reused when | Notes |
|---|---|---|
| `exact` | the context fingerprint of C′ equals that of C | reproduction runs |
| `equivalent` (default) | C′ and C are in a **measured equivalence class** for that backend (the tolerance profiles, P-17) | where no measurement exists, behaves as `exact` |
| `tolerant` | always | the user accepts any context; such results are labelled `tolerant` in provenance |

**4. Verify sampling (optional).**
- A fraction `k` of cross-context hits is recomputed in the current context and compared within
  the backend's tolerance.
- Agreements add evidence to the equivalence class. Disagreements split the class and are
  reported.
- Over time this turns "close enough" into measured equivalence.

**5. Invariants revised** (design §4.8):
- I-2 now separates the context from the protocol identity, and neither is in the key.
- I-4: the numerics class is context, governed by the reuse policy.
- I-5: a composite pipeline's identity is its logical-plan hash (ADR-004). Its outputs' keys follow
  rule 1, which means early cutoff.

## Consequences
- **Results move between laptop and cluster** under `equivalent` once the tolerance measurements
  exist, and under `tolerant` immediately.
- **Hits under each policy are a metric** (ADR-008), and verify sampling feeds the tolerance
  profiles.
- **Changing a decoder or driver no longer invalidates the cache.** Its effect is caught by
  equivalence measurement and verify sampling, not by key churn.
- **Declared versions put a duty on developers.** The code-version contract test enforces it.

## Alternatives rejected
- **Hashing function code.** It is not portable across platforms, and it misses called functions
  (pydra #777).
- **Environment identity in the key** (R-40): it gives almost no reuse and still cannot measure
  distance.
- **Input-addressed composite keys:** they defeat early cutoff (R-39).

## Amendment 2026-11-01: portable model identity, reuse default, equivalence as data

Rulings H-R56 and H-R57 ([`rulings.md`](../rulings.md)); tags in ADR-006.

- **A model's logical key is the content digest of its weights, or the hub repo plus the resolved commit.**
  `ModelIdentity` is `{id, identity}`. For a hub model `id` is the repo id and `identity` is the 40-hex
  commit. For a `url` or `local` model `id` is null and `identity` is the 64-hex digest of the weights
  (`file@1` for one file, `weights@3` for a directory), whichever way they were reached.
- **The source is context, not key (H-R56).** Whether the weights came from the hub, a URL or a local path is
  recorded in `ExecutionContext.model_source` and is not in the context fingerprint. The same weights reached
  by `local:` and by `url:...#sha256=` give one key. Nothing sets `model_source` yet: Phase 3 executors set
  it where they build the context.
- **`equivalent` is applied when no policy is given.** `ResultStore.get(key, context, policy=DEFAULT_REUSE_POLICY)`
  uses `equivalent`; the kernel's `acceptable()` still takes the policy as a required argument.
- **Equivalence classes are data.** They are read from `runtime/data/equivalence.yaml` (format `equivalence@1`)
  by the runtime, not declared in code. Each class lists its context fingerprints and must carry a derivation;
  `parse_equivalence` refuses a class without one. The file holds no class, so `equivalent` behaves as `exact`.
- **Verify sampling (§4) has no owner yet.** No phase builds it, so nothing adds evidence to a class or splits
  one; classes are added by hand from measurement until an owner is named.
- Logical keys written under `logical-key@3`, `@4` or `@5` are not addressed; this is accepted before release.

## Amendment 2026-11-02: classes per backend by numerics class; verify sampling owned

Rulings P2-23, P2-43, P2-60, P2-83, P2-89 (Phase 2 Task 21; R-112, R-155). This amendment supersedes the
2026-11-01 statements that classes list context fingerprints and that verify sampling has no owner.

- **A class relates numerics classes, per backend.** `runtime/data/equivalence.yaml` is `equivalence@2.0`: per
  backend, classes whose members are numerics classes (`ExecutionContext.numerics`, compared as `numerics_key`,
  its JCS text), each with a derivation. Under `equivalent`, a stored context serves the current one when their
  fingerprints are equal or their numerics classes are in one class of the backend; the other context fields do
  not enter that test (P2-23). A numerics class is in at most one class of a backend; repeated YAML keys at any
  level and empty derivations are refused; `equivalence@1` is refused with `EquivalenceFormatRetired`, naming the
  regeneration. With no class `equivalent` behaves as `exact`.
- **A class is a clique of measured pairs.** Two numerics classes are measured equivalent when some comparison
  of theirs agreed within tolerance and none disagreed. Tolerance is not transitive, so every pair of a class is
  measured: A~B and B~C with A-C unmeasured never put A and C in one class. `scripts/regenerate_equivalence.py
  regenerate <stores>` takes maximal cliques largest first (ties by sorted members), each from the numerics
  classes no earlier class holds. Each class's derivation counts agreements, disagreements and keys and names the
  runs and tolerance profile digests. The table is regenerated, never hand-edited.
- **Verify sampling (§4) is owned by `run_call`.** `RunConfig.verify` is the fraction `k` in [0, 1] of
  cross-context hits (a hit not admitted by `exact`) recomputed. A hit is sampled when the first 32 bits of
  `value_digest("verify-sample", {key, stored fingerprint, current fingerprint})` fall below `k`, so the decision
  is reproducible. A sampled hit is not served: the backend's `tolerance@1.0` profile (from the folder the
  declaring package hands `run_call`, `Packaged.tolerance`) is read before execution, and a backend with none
  raises `NoToleranceProfile` with nothing executed, stored or recorded. The recomputation is compared with the
  stored result before anything is stored; the comparison is stored as an `equivalence-evidence@1.0` record under
  the store's `equivalence-evidence@1/`; then the outputs are stored and returned.
- **Provenance of verification.** A served hit records one `senselab:Reuse` activity; a sampled hit records one
  execution activity and no reuse, carrying `senselab:verifies`, the evidence record's canonical digest. Every
  reuse and execution activity carries `senselab:verifyFraction` (`k`) and `senselab:verifySampling` (the
  sampling digest's type, `verify-sample`) (`senselab-vocab@1.1`).
- **A disagreement splits the class, persistently.** A disagreeing record takes both numerics classes out of
  the class holding them. The record is the persisted split: every `ResultStore` over the same root applies the
  disagreements recorded in it when it first reads a non-empty table. It is logged with the mismatched output
  paths, never their values.
- **One comparison engine.** The tolerance profile model, `flatten`, `within` and the speaker relabelling are in
  `senselab_core.runtime.tolerance`. `within` compares the labels of every flattened `Intervals` (found by its
  `format` leaf under any path, never by a task or port name) under the optimal one-to-one time-overlap label map (P2-89; a pure-Python Hungarian assignment, so core needs no scipy); an unmatched speaker
  is a mismatch. `run_call` verification and `parity_reference.compare` both use it.

## Amendment log

- 2026-12-26: every entry records the entries it read and a lineage digest; a task may declare a provenance read of an
  input, whose answer enters its key; a backend declares its precision; `senselab-identity@9` (#850, #849; designed,
  not built).
- 2026-12-15: an env group changes the recorded context (`driver.env_group` and the lock) and, under the
  `keyed` environment mode of owner decision 25 (one checksum per lock), the key of each member; under `context`
  it never changes the key (Phase 4 Task 12c).
- 2026-12-01: one identity rule; upstream inputs keyed by content identity under the identity policy,
  the policy slice in the key (`logical-key@8`), `senselab-identity@3` (Phase 4 Task 4b-2).
- 2026-11-07: a server backend's key holds the attestation of the service answering the call (`service`,
  `logical-key@7`), implementing I-8's "the key uses the attested value" (Phase 3 Task 17, P3-40).
- 2026-11-01: model key is the weights digest or hub repo plus commit; source is context (`logical-key@5`,
  `execution-context@2.0`; H-R56); `equivalent` applied by default; equivalence classes are data with a
  derivation; verify sampling unowned (F1, F3, F4).
- 2026-11-01: backend params enter the key; batch formation and chunk grid enter only when the backend
  declares them output-affecting; one key builder, `runtime/keys.build_key(call, placement, context)`, with
  `kernel.declare.key_for` its kernel half (`logical-key@6`; P2-47, P2-48; Phase 2 Task 5b).
- 2026-11-01: Phase 2's `runtime/call.run_call` builds the `ExecutionContext` and sets `model_source` from
  `ResolvedModel.ref.source` (None for a model-less call); Phase 3 executors keep this when `InProcess` replaces
  `run_call`. The execution profile's `canonical_digest` is recorded on each execution activity
  (`senselab:executionProfile`), never in the key or the context fingerprint (P2-17, P2-37; Phase 2 Task 10b).
- 2026-11-01: clock re-binding is `kernel.time.rebind(output, stored_anchor, reader_anchor, timemap)`; `run_call`
  stores outputs on the clocks their recording inputs' identities name and re-binds them to the caller's anchors on
  every serve, so no key carries an anchor and one computation serves one content under every anchor; two recording
  inputs of one content on different anchors are refused (`AmbiguousClock`) (R-114, H-R59, P2-66). Chunked identity
  is verified per chunk on read and on `check` (ADR-005 amendment; R-109, P2-21). A local model's identity leaves out
  `.git`, `.hg` and `.svn` directories at any depth; every other file counts (R-118, P2-22) (Phase 2 Task 11b).

## Amendment 2026-11-02: tolerance profiles are keyed by task and backend

- A backend can serve more than one task, and its agreement differs by task. A tolerance profile is therefore
  keyed by task and backend, never by backend alone (P2-87); one profile per `(task, backend)` pair, each with its
  derivation (P2-41).
- A profile is measured on the calibration split and judged on the held-out split; a failure is a finding and no
  bound is refitted to it (P2-41).
- The `equivalent` policy above reads the profile of the call's own task and backend.
- 2026-11-02: `equivalence@2.0` classes per backend by numerics class, cliques of measured pairs; duplicate keys
  and empty derivations refused; verify sampling owned by `run_call` (`RunConfig.verify`), decided before storing,
  evidence `equivalence-evidence@1.0` in the store, splits persisted as evidence, verification recorded in
  provenance; table regenerated by `scripts/regenerate_equivalence.py` (R-112, R-155; P2-23, P2-43, P2-60, P2-83,
  P2-89; Phase 2 Task 21).
- 2026-11-03: the profile a verify comparison reads is `tolerance@2.0`, whose fields name index-free paths (ADR-006
  amendment 2026-11-03; Phase 2 Task 22f).
- 2026-11-02: equivalence members are (numerics class, env lock), `equivalence@3.0`, `equivalence-evidence@2.0`;
  consistency (`exact`, `equivalent`) vs availability (`tolerant`); `ExecutionContext.env_license`,
  `execution-context@3.1`, `store@5`; `RunConfig.licenses` (P2-92, P2-93; Phase 2 Task 34d).

## Amendment 2026-11-02: the producers of batch formation and chunk grid (Phase 2 Task 34a)

- `run_call` derives the placement's `batch_formation` and `chunk_grid` from the request it sends
  (`runtime.keys.request_components`): every request holds one item, so the batch formation is `single`, and the chunk
  grid is the backend's declared `BackendSpec.chunk_grid` (a grid that is a backend param is keyed as a param). A
  backend that declares either output-affecting therefore always has a value for the key (R-187).
- The backend contract gains `output_affecting_produced`: every declared output-affecting component has a value from
  `request_components`, and a backend that is not batch-invariant declares `batch_formation` output-affecting.
  `speech_to_text/transformers` now declares it, so its keys carry `batch_formation: single`.

## Amendment 2026-11-02: env versions are agents; equivalence members carry the env lock

Ruling P2-92 (owner item 45; supersedes the P2-23 reading in R-185). Phase 2 Task 34d.

- **A member of an equivalence class is a numerics class in one env lock.** `runtime/data/equivalence.yaml` is
  `equivalence@3.0`: per backend, classes of `{numerics, env_lock}` members (`member_key`, the JCS text of both),
  each with a derivation. `equivalence@1` and `@2.0` are refused with `EquivalenceFormatRetired`. Under
  `equivalent` a stored context serves the current one when their fingerprints are equal or their members are in one
  class of the backend; platform, wheel set, decoder and driver still do not enter that test (P2-23).
- **A class never spans env locks without evidence for that pair.** `EvidenceSide` records the env lock
  (`equivalence-evidence@2.0`, stored under `equivalence-evidence@2/`), and regeneration keys each pair by both
  members, so agreement within lock L1 and within lock L2 never joins L1 and L2. Splits act on members.
- **The packaged table is empty again.** Its one class (pyannote, cpu and cuda sm_90) was measured from
  `equivalence-evidence@1.0` records that carry no env lock, so it cannot be attributed to a lock pair; it returns
  when the verify-sampling run is repeated and the table regenerated.
- **Which policy is which.** `exact` and `equivalent` are the consistency policies: neither serves a result from
  another env lock unless a measured class holds that pair (`exact` never does). `tolerant` is the availability
  policy: it serves another env lock's result, and the reuse records both agents (ADR-010 amendment of this date).
  No policy was added.
- **Provenance agent of a result** carries its env lock (`senselab:envLock`), so a difference in env is always
  visible.

## Amendment 2026-11-02: the env license is context

Ruling P2-93 (owner item 46). Phase 2 Task 34d.

- `ExecutionContext.env_license` (a `License` or None) is the code license of the env, `backend_license` over its
  env lock's license records. It is recorded, never fingerprinted, like `host` (the writer's `host_token()`, never a name), `protocol` and `model_source`.
  Stored contexts were `execution-context@3.1` under `store@5/` (the 2026-11-08 amendment below makes them `@4.0` under `store@6/`), and `execution-context@2` is a
  retired store format (the store format gate, Task 34a).
- `RunConfig.licenses` (`LicensePolicy`, the user's allowed and refused SPDX ids, `allow` None meaning every id not
  refused) is the only thing that refuses a call for its license: a refused env or model license raises
  `LicenseRefused` before the env opens, and a stored result whose env license the policy refuses is not served.
  A subject with no license record is refused when a policy is named. With no policy, no license refuses a call.

## Amendment 2026-11-02: agreement is a standard comparison under configured thresholds

Ruling P2-95 (owner items 48, 49). Phase 2 Task 34e. Supersedes, in the amendments above, every statement that a
comparison is judged within a backend's tolerance profile, that a sampled hit's backend needs a profile
(`NoToleranceProfile`), that `Packaged.tolerance` hands `run_call` a folder of profiles, and that a class derivation
names tolerance profile digests.

- **Three comparisons only.** Two outputs agree when their hashes are equal, or leaf by leaf when each leaf is equal
  (`exact`) or within `numpy.isclose` of a named threshold (`close`, `|actual - expected| <= atol + rtol *
  |expected|`). `runtime.compare.compare` short-circuits on equal hashes and otherwise returns `Comparison`: agree,
  the field-level differences (path, rule, threshold name and bounds, both sides summarised, and why) and the
  thresholds' canonical digest.
- **Each kernel type declares how its fields compare,** as data: `runtime/data/comparison.yaml`
  (`comparison@1.0`), keyed by `<name>@<major>` of every wire format, each field an index-free path pattern with
  `exact` or `{close: <threshold>}`. A kernel value is found by its `format` leaf under any path; a leaf under a type
  with no rule for it, or on one side only, is a difference; a leaf outside any kernel value is exact. Identities and
  text are exact. `Intervals` declares `match_labels`, so its labels are compared after the optimal one-to-one
  time-overlap map (P2-89), the one relabelling there is.
  A kernel value whose type has no entry in the table is refused (`UndeclaredComparison`, naming its format tag),
  never compared as exact.
- **Thresholds are run config values,** never fitted. `runtime/data/run/default@1.yaml` (`run-config@1.0`) holds
  `thresholds`, each `{rtol, atol, derivation}`; `RunConfigFile.load(override)` deep-merges a user's run config (a
  mapping or YAML) over it and refuses an unknown name with the closest one. `RunConfig.thresholds` defaults to the
  packaged ones. The packaged defaults (`time_ns`, `probability`, `score`, `embedding`, `samples`, `value`) cite the
  ORCD measurements taken for the retired profiles as evidence for the written value. A benchmark may later evaluate
  which thresholds suit a backend; it informs a default and never sets one at run time.
- **Verify sampling** compares a sampled hit with its recomputation under `run.thresholds`; nothing is read before
  execution and no backend lacks what verification needs. `EquivalenceEvidence` records `thresholds`, the digest,
  in place of `tolerance` (`equivalence-evidence@3.0`, under the store's `equivalence-evidence@3/`); a class
  derivation names the threshold digests. Every activity a call writes records `senselab:verifyThresholds` (ADR-010
  amendment of this date).
- **Parity uses the same thresholds.** `parity_reference.py compare --config` and the parity tests
  (`$SENSELAB_PARITY_CONFIG`) load the run config through `RunConfigFile.load`; each decision is a
  `parity-comparison@1.0` record carrying the thresholds' digest.
- **Retired:** the tolerance profiles (`senselab/data/tolerance/`), `scripts/generate_tolerance.py` (`measure`,
  `generate`), `runtime.tolerance` with its coverage policy, `NoToleranceProfile` and its envelope row, and R-186's
  coverage target.
- 2026-11-02: per-type comparison as data, thresholds in the run config, verify evidence by thresholds digest;
  tolerance profiles retired (P2-95; Phase 2 Task 34e).

## Amendment 2026-11-08: measures are not results (Phase 3 Task 20R)

Design: [`calibration-probe.md`](../calibration-probe.md) §3, §4.2, §12. Adds to the Decision; replaces nothing in it.

- **A measure has its own identity.** What sizes a unit's batch, item cuts and workers is keyed by `MeasureUnit`,
  `identity_digest("measure-unit@1", fields)` over task and its version, backend and its version, all backend params, batch formation,
  model identity, the env's fingerprinted context fields (`env_lock`, `wheel_set`, `driver`, `platform`, `decoder`,
  `numerics`), service attestation, the canonical hardware class a worker reports, and observation format. It is a
  separate namespace: no `MeasureUnit` field or digest enters a `LogicalKey`, and none enters
  `ExecutionContext.fingerprint()`. A measure changes how work is cut, never what a result is.
- **A probe job is a job.** A job chosen to probe is keyed by `call_key` like any other, its result is put in the
  result store and served like any other, and the run yields it. The batch it is sent in is placement, never key. On
  a backend that declares `batch_formation` output-affecting, a batched probe item holds jobs of one bucket only, so
  each job's formation, and so its key, is the one it would have had in production (2026-11-07 amendment of
  ADR-004).
- **The probe asks the reuse predicate.** `ResultStore.admits(key_digest, context, policy, run)` decides whether a
  job would be served: an entry under the current fingerprint, or one the reuse policy admits, that the license rule
  admits and verify sampling would not recompute. `get` and `_serve` call the same predicate. A job it admits is put at
  once and never probed; every other job is a probe candidate, including one whose key has entries only under an old
  context. A probe request that comes back served is discarded and replaced.
- 2026-11-08: measures keyed by `MeasureUnit` in their own namespace; probe jobs keyed and stored as ordinary jobs;
  probe candidates are the jobs the reuse predicate would not serve (Phase 3 Task 20R).

## Amendment 2026-11-08: the context records the torch build (Phase 3 Task 20R-S2)

Owner ruling, 2026-11-08. A URL is a location, never a record value. `ExecutionContext.driver` holds `torch_build`,
derived by one function (`torch_build(index_url)`, the index URL's last path segment when it is a build tag, else
`other`), which the measures and a worker's ready mark use too. The index URL stays in the process environment and the
operator log. The context fingerprint is `context@5`; stored contexts are `execution-context@4.0` under `store@6/`.

## Amendment 2026-11-11: the equivalence table is a group's file (Phase 3 Task 24-6)

`runtime/data/equivalence.yaml` is no longer package data. The table holds classes measured on one group's resources
(sm_90 for the packaged one), so a default of it would be a site's figures shipped to every site. The runtime reads no
table by default: `ResultStore(equivalence=)` takes none, and a store with none admits no class under `equivalent`.
`load_equivalence(path)` reads a table a caller names, in the unchanged `equivalence@4.0`. The development table is
`benchmarks/data/equivalence.yaml`, written by `scripts/regenerate_equivalence.py`. The wheel carries no table and no
site profile.

## Amendment 2026-12-01: one identity rule, content keys on every edge (Phase 4 Task 4b-2)

**The rule.** Every input of a job, graph input or upstream, is keyed by `content_identity(value, policy)`: the digest
of its canonical form under the hasher the policy gives its kernel type, exact for a text or a file-backed value under
every policy. The slice is the digest of the non-exact hashers so applied, per port. A job's checksum is the key over
those identities and that slice. Matching, twin sharing and the L3 stop are exact checksum equality, with no lookup
candidate and no confirm step. A miss happens only when a type's precision is finer than the real noise, never as a
wrong hit.

- **Sharing across policies.** A key whose applied hashers are all exact is one key under every policy and its entry
  serves all of them. Any other key embeds its hashers and is reached only by a run applying the same ones. An entry's
  port identities are recomputed, or read only where the record's quantised hashers equal the run's.
- **The canonical walk.** Each kernel value, wherever an input holds it (in a list, a mapping or alone), is
  canonicalised under the hasher the policy gives its own type; every leaf outside a kernel value is exact. A list of
  kernel values of several types is therefore hashed member by member, and a raw number beside a kernel value is never
  quantised.
- **Upstream inputs.** An upstream input is keyed by the content identity its producer recorded for the port, not by
  the producer's key and port; a gather is `gather_identity` over its sources' identities in position order.
  `port_output_identity` and `port-output@1` are deleted; `InputIdentity` is `content:` or `gather:`. A job that
  recomputes an equal output leaves every downstream key as it was.
  - **Where a value is read is an address, never an identity.** `PlanFragment.reads` holds, per job and port, the
    producer's key digest, entry and port; the content identity is only the key's input. Two ports or two elements of
    equal content each read, and record in provenance, their own entry.
- **Graph inputs.** The rule keys them by `content_identity` at the key builder, with the manifest identity kept as
  the locator (Task 4b-3, `graph_input_identity`). Until Task 4b-3 Step 3 the code keys them by their bound exact
  identity, which equals the rule under `bytes` and for every file and text.
- **Port identities are recorded with their hasher.** The pool job computes, from the stored outputs (identity clocks,
  so independent of an input's anchor), each port's identity and the digest of the hashers applied, and is the one
  producer of them for an executed job: `ResultRef.port_identities` and `port_hashers`, `UpstreamRef.port_hasher`, and
  the section's `ports` (`{identity, hasher}`) beside `identity_policy` (`{name, digest, slice}`). A served entry's are
  read from its record when the record's quantised hashers equal the run's, else recomputed.
- **The slice** (`LogicalKey.identity_slice`, `logical-key@8`) is `keys.identity_slice`, the digest per port of the
  hasher digests of the values it read, built where the key is built (`fragments.job_key`). A port whose values were
  all hashed exact adds nothing, so every `bytes` slice is `EXACT_SLICE`. The policy's name is not in the key; its name
  and digest go to provenance (ADR-010).
- **pydra.** The job checksum plays pydra's `record_checksum` role, and `find` is pydra's exact-address lookup.
  Several entries at one checksum mean only other roots or contexts. pydra's `hash_object` reaches no senselab key.
- **Twins.** A twin is a job of the same checksum; nothing else is compared. It is served the entry its run's first job
  of that checksum committed, with that job's port identities, as an exact reuse.
- **Plan-time keys.** A node's key is known once every upstream result it reads is stored or has run. Until Task 5's
  chase, `plan_nodes` keys only the nodes fed by graph inputs and names the others `awaiting`
  (`fragments.awaiting`), never counted as hits or misses; pydra's `deferred` (element count unknown) is another
  state.
- **Formats.** `plan-fragment@4.0` (`reads` replaces `upstream` and `gathered`), `senselab-identity@3`. Every key
  changes once (P-14): a store of any other identity is refused with `StoreIdentityMismatch`, which names both
  identities and the fix.

## Amendment 2026-12-01: element identity (Phase 4 Task 4c)

Owner decision 9; the anchor rule P4-14; closes R-208.

- **An element is keyed as the same value is as a graph input.** A `map` over a node's `list[T]` port gives one job per
  item of each result of that node. The item's identity is `content_identity` of the item read alone as a `T` under
  the run's policy, so a recording's identity drops `identity` and `anchor.*`: equal samples at two spans are one
  identity and one key. Under `bytes` it equals the bound identity of that value as a graph input; the `close` case
  follows graph inputs keyed by the policy (Task 4b-3).
- **One producer.** The pool job computes each item's identity and hasher digest from the stored outputs, beside the
  port identities: `ResultRef.element_identities` and `element_hashers` (per `list[T]` port, in item order), recorded
  in the entry's `senselab` section as `elements` (`{port: [{identity, hasher}, ...]}`). A served entry's are read from
  its record under the same rule as `ports`, else recomputed.
- **List ports are values item by item.** A `list[T]` port of a kernel type is decoded and re-bound item by item, so
  its items are stored on the identity clock as a single value is, and its port identity is that of its decoded
  items. Each item's recording span is recorded (`ResultRef.element_lengths_ns`, an item ref's `length_ns`), so a
  backend whose formation its job's length picks reads elements like any recording input.
- **A read is an address.** `UpstreamRef.item` is the item index; the ref's `port_identity` and `port_hasher` are the
  item's. The executor decodes that item alone (`outputs.read_element`) and refuses it, as the job's content fault,
  when its identity under the run's policy is not the one the ref names (`ElementIdentityMismatch`). `PlanFragment`
  refuses an input whose identity is not that of the item its read names. Each dispatch round reads a parent's entry
  once for all its element jobs in that round and drops it with the round (`job.EntryReads`), so nothing is held past
  a round and no read has to be settled: 16 elements of one parent read 1 entry of 17,652 B instead of 16
  (282,432 B). A twin dispatched in a later round reads the entry once more.
- **Elements are named by pydra.** A mapped list port is a compiled node's `elements_<port>` output, a list of
  `ElementRef{key_digest, port, index, element_identity, element_hasher}`; the map compiles to pydra's split over it,
  nested in the source's splits. `JobRef.element` is pydra's state key, `(row, item)` under the records, and a job
  and pydra's error entry for it are named by pydra's `element_label`, so a failed element fails that element and its
  descendants alone. Items of one
  list with equal identities are twins: pydra runs one and the runner serves the other its entry, exact (R-305 for
  this case). `ElementRef` holds no `ResultRef`; its field names avoid `identity`, which the value contracts reserve
  for an identity derived from the value, and it carries the hasher digest the key's slice needs.
- **pydra's hash.** `hashing.register_kernel_hashes` makes pydra hash a kernel value as its exact content identity and
  an `ElementRef` as its item identity; that hash never enters a senselab key.
- **Contracts.** A result missing a declared `bool` port, or any output not of its declared type, is that item's
  content fault (`OutputTypeMismatch`). Identities given for a result (the pool job's, a twin's, a record's) must name
  exactly its list items and `bool` ports (`IdentitiesMismatch`); a stored record that does not is checked before its
  reuse is recorded, and the job goes to the pool, which serves the entry with identities taken from its outputs.
- **The shape run** (`check_runnable`; Task 5 extends it). An element split has exactly one `map` edge, from a list
  port of a node not split per element (no element axis in its splits, `graph.element_axis`), and reads its other
  inputs once. Every other element split is refused at plan time with one `NotRunYet` naming the node and its maps:
  one list on two ports, a split nested in another, an outer and an inner map into one node. Also not yet run: a
  `gather` over an element split, an element split fed per record (a record-bound side input or a graph input's
  `map`), and one fed a plain input by any node that runs per element, directly or through other plain nodes.
  Any other node that runs per element reads per-element inputs from at most one node (`NotRunYet` names its parents).
- **Formats.** `plan-fragment@5.0`, `senselab-identity@4` (ADR-006 amendment of this date).

## Amendment 2026-12-22: a span-keyed port keys a clip by its span (Phase 4 Task 29h)

Closes the Task 29h review's B-1. A clip's identity is the root of its frames alone (P4-14, Task 29e), so equal frames
at two spans of one source are one value and one key. That is right for a task that reads the frames alone, and wrong
for one that also reads the span's audio from the recording beside it (`video.localize_events`, whose pipeline passes
the whole recording's audio and lets the task cut each clip's span, R-391).

- **The task declares it.** `TaskSpec.span_keyed` names the `Video` input ports whose clip enters the key by its span on
  its source's clock as well as by its frames; any other name is refused at declaration. Every other port, and every
  other task, keys a clip by its frames alone, as before.
- **The span travels with the reference, unkeyed.** A list port of clips records each item's span in the entry's
  `senselab` section (`element_spans_ns`, `{port: [[start_ns, end_ns], ...]}`), read back into
  `ResultRef.element_spans_ns` and onto each `ElementRef.element_span_ns`. A graph input that is a clip carries its
  span on its `InputRef.input_span_ns`. Neither field enters a reference's digest by itself.
- **The consumer keys it.** A compiled node's span-keyed port converts its reference (`nodes.span_keyed`) so that its
  digest is `content_digest(placed_identity(identity, span), hasher)`, where `placed_identity` digests the frames'
  identity with the span (`clip-placement`). The record's reference names the span (`span_ns`). A whole video, an
  `Absent` and a reference with no recorded span are keyed as before.
- **A span is recorded or the read is refused (fix round 3).** Every result records a span or a None for each item
  of each list port and for each other port (`element_spans_ns`, `port_spans_ns`), so one `Absent` among a crop's
  clips leaves the others' spans; both sections are in `RECORDED_PORTS`, and an entry whose record lacks them is
  replaced at its own address and run again, never served. `signal.crop` is at version 4 so its earlier entries
  miss. Every reference says whether its span was recorded (`span_recorded`; a graph input's always is), and a
  span-keyed port refuses one whose span was not (`SpanUnrecorded`) instead of keying the clip by its frames.

## Amendment 2026-12-23: clock frames, where a graph consumer's anchor comes from (Phase 4, clock serve)

Supersedes, in the 2026-11-01 log line, "`run_call` ... re-binds them to the caller's anchors on every serve": the serve
step is now one rule for a call, a run's results and a job's reads. The 2026-11-01 rule stands (no key carries an
anchor; one computation serves one content under every anchor). What it left unsaid is that in a graph the consumer's
anchor of a stored value is in neither the store nor the value: it is a fact of the producing job in one run. The graph
executor stored outputs on identity clocks and never re-bound them, so a result timed on a derived copy (mono,
resampled) could not be placed on the original inside a graph, and a run's results came back on clocks the caller never
gave.

**Definitions.**
- *Canonical clocks* are the clock names stored values carry. A recording's or video's is its identity.
- A *frame* is ordered pairs `(canonical clock id, live TimeAnchor)` (`kernel.time.ClockFrame`). A pair names one
  content's start on both sides, so a frame moves names and anchors, never a time.
- A result's *origin* (`ValueClocks.origin`) is, for a recording on a clock of its own (a clip, a regularized
  series), its input recording's identity and the offset of its zero from that input's zero: a fact of content.

**Rules.**
1. **Workers compute on canonical clocks.** Before a worker sees an input, a recording or video is presented on its
   own identity clock with absolute start 0, whatever anchor it was read or held with. No live clock and no live
   absolute start reaches a worker; a result on a clock of its own therefore carries its offset from its input's zero.
2. **Clock agreement is declared and verified before lookup.** A backend compares clocks across ports only where its
   task declares `InputsAgree(ports, "clock_id")`; one list port named twice means its members. The host checks, from
   references alone, that every clock the group's values carry is one live clock (a recording's identity counts as its
   live clock). If not, the job is refused with `InconsistentInputs` at formation, before the store is read. If so,
   each value that is not a recording is relabelled onto the group's canonical name: the first recording's identity,
   else the first port's first clock. The relabel is a function of the key's contents, so the key stays sufficient.
   `TaskSpec.check_inputs` no longer compares clocks, and no backend does.
3. **Undeclared ports pass through** on their stored names; their anchors join the job's frame by rule 4b.
4. **One canonical clock, one live anchor, where the worker is told so.**
   - 4a. Among the values of one agreement group, one canonical clock bound to two anchors is refused at formation
     (`AmbiguousClock`), and so is a clock the group binds and an undeclared value binds otherwise.
   - 4b. Everywhere else a clock two values bind to different anchors is dropped from the job's frame
     (`ClockFrame.merged`). Outputs carrying it are served on the canonical clock with no absolute start: true of every
     recording of that content, and attributable to no one member. It is never an error and never first-wins.
   - 4c. The drop is recorded on the job's result (`ResultRef.unbound_clocks`) and its event.
5. **Frames are per value and a fact of (run, job).** A result carries `port_frames` and `element_frames`: each port's
   and each list item's frame, the job's frame restricted to the value's recorded clocks, plus, for a value with an
   origin, its own clock bound to `TimeAnchor(own clock, origin's live absolute start + offset)`. Two items of one
   identity therefore keep their own starts. One producer (`outputs.value_frames`, through `framed`) serves executed
   jobs, store hits and twins. Frames travel on `PortRef.clocks`, `ElementRef.clocks`, `UpstreamRef.frame` and the
   `finished` and `cache_hit` events, outside every registered digest, and are never written into an entry or looked up
   by entry address: twins share an entry and differ in frames.
   - A twin pydra settles as shared is given its own frames when it is settled (`runner._shared`), before any reader of
     it is formed; a twin whose clocks refuse it, or that reads a failed result, is settled failed, for pydra too, and
     fails its own element alone. A read pydra resolves through a nested workflow names no producer, so it is read on
     the frames of every job that gave its entry merged by 4b; the clocks so dropped travel on the read
     (`UpstreamRef.unbound`) and are named on the reader's result.
6. **One serve rule.** Each port is served on its frame and each list item on its own (`frame.to_live`), at
   `calls.call`, at `ResultSet.outputs` (from the event's frames) and, composed with rules 1 and 2, at a job's reads. A
   port whose frames bind nothing is returned undecoded.
7. **No live time in an entry.** Stored outputs hold no absolute start on any anchor; an entry records origins, which
   are offsets within content. The entry records, per port and per list item, the clocks the value carries, a recording
   or video's identity and its origin (`ValueClocks`, sections `port_clocks` and `element_clocks`).

**Not changed.** Two records holding the same file, each anchored on its identity, share one live clock by name and
are co-timed: a file's clock is its identity (ADR-005). Registered (R-402), not changed here.

**Formats.** `plan-fragment@11.0` (reads carry `clocks` and `frame`), `run-event@11.0` (a result's event carries its
`port_frames`, `element_frames` and `unbound_clocks`). `signal.crop` and `signal.regularize` are at new versions, since
their stored outputs no longer hold an absolute start. No other key changes. An entry whose record lacks `port_clocks`
or `element_clocks` is replaced at its own address and run again, never served, so every existing entry recomputes once
(owner decision, 2026-12-23: no derive-on-first-read path).

### Alternatives rejected
- **Skipping the store-time re-base.** A `resample` entry keyed by the mono mix would hold an anchor on one of its
  sources; a second recording with the same mix would be served another recording's clock.
- **A mapping node.** A conversion node in every pipeline that reads a derived copy's times (P-24); it asserts a
  zero-offset map from no evidence, and a run's results stay on stored clocks.
- **A clock equivalence recorded in the store.** Equivalence is transitive and the store is shared: one mono mix of
  two files would co-time two unrelated recordings, and whether a check passes would depend on what ran before (P-34).
- **Re-binding upstream values to live clocks in the worker.** A job with no recording input would store a live clock
  under a key of stored names, and two inputs co-timed in one run and not in another would share a key.
- **Refusing every collision (rule 4 applied to all reads).** A gather across records fails whenever two records share
  derived content, and a gather of per-clip results fails on any video with two identical clips (P-34).
- **One frame per job.** It cannot bind one clip identity to two starts; per-value frames can.
- **Storing a result's live absolute start.** It leaks one session's time to another under a content key, and a
  present-day start exceeds the I-JSON range entries are written in.

## Amendment 2026-12-26: an input can be asked for its provenance (#850)

Owner, 2026-12-26 ([`owner-requests.md`](../owner-requests.md)): an input should carry its full provenance and be able
to be asked for it, with any number of nodes in between; "provenance should be accurate". **State: designed, not
built.** Formats are in ADR-006, records in ADR-010 and readable fields in ADR-007, amendments of this date.

**What an entry records**
- **`reads`: one record per value a job read**, in port and position order. Each names the job's input port.
  - An upstream value: its entry's address, output identity and lineage digest, the producer's output port, the item,
    and the content identity and hasher.
  - An accepted `Absent`: its class and cause, its content identity and hasher and, when a job stored it, that entry's
    address, output identity, port, item and lineage digest. Its `source` is left out: it names a node of one plan. A
    read whose producer pydra does not name says so.
  - A graph input: the identity it was bound under.
  - A read mode that drops absent members records the positions dropped.
- This completes the 2026-12-01 rule that each read records its own entry. Today only a read of a list item does; a
  read of a whole port records the output identity alone, which two producers of equal bytes share.
- **`lineage`: one digest over the entry's address and its `reads`.** Each upstream read holds its own entry's lineage
  digest, so one digest fixes the whole chain. It costs one hash and no read: the digests arrive on the references,
  outside every reference's registered digest.
- **An entry's lineage names what made it.** It is that of the execution that produced the stored bytes, not what the
  current run would have used. A run that is served the entry records its own reads on its Reuse activity. So if a
  resampler's version 2 reproduces version 1's audio, a transcript made under version 1 is served and says version 1.
  Two stores can therefore answer differently for one plan; both answers are true.
- **Two jobs of one key in one run share one entry**, so its lineage is that of whichever ran first, and a declaring
  task's key can differ between two fresh runs. Each job's own reads are on its activity. A task whose decision must
  follow the plan's branch cannot rely on the answer when its branches give equal bytes.

**Asking**
- **One reader** walks the recorded contexts from entry to entry, opens no output, and checks each hop's output identity
  and lineage digest. It memoises by address and expected lineage digest. A cycle of addresses ends as `replaced`,
  since no chain of digests can contain itself.
- **A user** asks a `Result` for its lineage and gets the whole graph back to the sources, with times, node, and the run
  that made each entry.
- **A task** declares, per input port, a query: the tasks to stop at (`until`) and the context fields to read. Its body
  gets the answer to that query alone; any other read is refused, as for profile slices.
- **The answer** is the calls from the port back to the first `until` task on each path, or to the path's end. A node
  holds its full `CallIdentity`, the declared fields of its stored context, and its inputs. It holds no address, host,
  time, plan or node path.
- **A path ends** in an `until` task or in a leaf node:
  - `source`: a graph input or a bare value, for which no producer is claimed;
  - `absent`, with its cause: an `Absent` that no job stored;
  - `unrecorded`, with its reason: `not-in-store` when the address does not exist, `replaced` when a check of the hop
    fails, `producer-unnamed` for an `Absent` whose producer pydra does not name.
- **Any other failure to read a context** is an infrastructure gap of the job, never a leaf.
- **The answer is a flat list of nodes**, in order of first visit from the port, depth first. An edge is
  `{input port, output port, item, node}`, in port and position order. Equal nodes are merged after their inputs are. An
  `until` node is included and lists no inputs. Nested, a long chain would pass the canonical depth limit (64
  containers, ADR-006) and a shared node would be repeated.
- **A `source` leaf in a task's answer names no content identity.** The port's key already holds the identity its policy
  gives; adding the bound one would key a quantised input by its exact bytes. The user's view shows it.
- **A direct call** answers the same when it is given a port of a `Result`; a bare value is a `source`.
- **The body gets the answer its key holds.** The worker's answer must have the digest its reference carries, else the
  job is an infrastructure gap and stores nothing. A direct call checks the same before it stores.

**The key**
- A declaring port adds the digest of its answer to the consumer's key. The keys of tasks that declare nothing do not
  change with this rule.
- **This is a bounded exception** to §2 ("never part of the key") and to I-2 and I-4. A job's own context still never
  enters its own key. Allowlisted fields of upstream entries do, through a declared read. Each such field is in the
  context fingerprint, so the entry's address fixes it.
- **It bounds early cutoff too** (§1, and the 2026-12-01 "leaves every downstream key as it was"): a declaring task runs
  again when a call or field its answer shows changes, even if the bytes it reads do not. Removing an upstream entry
  can also change the answer, and so the key.
- Two producers of equal bytes give a declaring task two keys, so neither's result is served for the other. Under
  `equivalent` or `tolerant` the answer shows the context of the entry served, not the placement.

**Which entries a chain names**
- A gathered list gives one read per element, in position order.
- An item's lineage is that of the entry holding the list, plus its index. An entry that forwards items of several
  upstreams attributes all of them to each item.
- A route's merge has no entry, so a chain passes from its reader to the branch's job. A gate is not in the chain.
- Each loop round reads the previous round's entries, so the chain lists the rounds. A declaring task in a loop is
  expected to give `until`; without it each round stores the whole chain.

**Precision (#849)**
- `numerics.precision` is the constant `default` today, whatever a backend ran in.
- **No backend leaves a dtype to its library.** It declares its precision as a function of device kind, params and the
  pinned model, and passes the declared dtype, never `auto`. The value names weights and compute when they differ
  (`w4a16`).
- **A quantised checkpoint** fixes its own: the catalogue records it for `(id, revision)`. A backend that needs a
  recorded precision refuses a model without one.
- **The check** is made when the model is built, which may be after load; a mismatch fails the job.
- **A server** is started with the dtype as an argument, which its attested config digest covers.
- **A backend with no model** records `none`.
- It cannot be read off the model and recorded afterwards: the field is in the fingerprint an entry is looked up by
  before any model loads.
- It ships with `senselab-identity@9`, so no entry of that store says `default`. Equivalence classes and measures taken
  under `default` are taken again: `MeasureUnit` holds the numerics too.

**Stores.** The store identity becomes `senselab-identity@9`. A store of any other identity is refused, so every entry
is computed once more (P-14).

**Retention.** The MVP removes no committed entry by age. Before it does, lineage records move to a sidecar that
outlives the entries.

**Correction.** The 2026-12-01 element text gives `ElementRef{key_digest, ...}`; the field is `entry`, the address of
the entry read (ADR-006, amendment 2026-12-08).

### Alternatives rejected
- **Keying the whole lineage digest.** Any upstream change would then recompute every declaring task: the
  input-addressed key rejected above (R-39), and through the fingerprint the environment in the key (R-40).
- **A producer field on the value** (ADR-006, amendment of this date).
- **Lineage of the current run.** It would claim producers that did not make the stored bytes.
- **Choosing the first of two equal jobs by plan order.** The earlier job in plan order may not have started, so the
  other would have to wait for it.
- **Walking PROV documents.** They are per run, and an entry made in another run has its execution record there.

## Amendment 2026-12-27: what #937 built of the lineage and precision design

**Built:** `reads` and `lineage` in every entry, the readers `results.lineage(...)` and `Result.lineage()`, declared and
checked precision, and `senselab-identity@9`. **Not built:** the query a port declares, its delivery to the task body and
its digest in the key (#850).

- **Dropped members are reads.** A port that drops absent members records each one with its position, its cause and the
  job that stored it. Without this a result made from four of five members looked as if made from four.
- **Lists.** A list given to a call or by `.map` has one read per member. A JSON list given once for all records is one value.
- **An `Absent` that passed through skipped nodes** is followed along the record's own jobs to the job that stored it. Its
  identity is its class and cause alone, without the name of the job that gave it.
- **A reused entry:** the reads of this run come first, then those the entry was first made from, if the histories differ.
- **A value given by hand** has no recorded history and says so, also when it came from another direct call (#945). A
  source that cannot be known makes a lineage not `complete`.
- **Precision also covers TF32** on CUDA (`float32/tf32-conv`, `float32/tf32-matmul`, `float32/tf32`), since it changes
  results. The worker sets what is declared, so its own check cannot find a wrong declaration; only a comparison of
  outputs before and after can.
- **A model without a catalogue record** is taken to be unquantized and runs in the declared dtype. The worker refuses it
  if it is quantized. This relaxes the refusal in the amendment of 2026-12-26.
- **A precision mismatch** is a refusal held by the worker: it is not retried and does not rebuild the model.
- **The check cannot see** a forward pass in another process, such as a vLLM engine; its dtype is a server argument.

## Amendment 2026-12-28: an input can name an output of a stored result (#945)

- **Two ways to give it.** A record names the entry, the output and the item (`StoredInput`). A direct call takes a
  value a `Result` handed out; it is found by the object and its content. **Built:** the first. The second is designed.
- **Keys are unchanged.** The input's key is the content identity of the value, as when it is held in memory. Both ways
  share one entry, and either serves the other.
- **The job reads it as an upstream value** (`Upstream`), from the entry, and checks its identity. Neither the run
  folder nor the process that planned the run keeps a copy.
- **The job's `reads` name the producer.** An entry keeps the reads it was first made from, so a run that was given the
  value by hand still finds the producer of the first run there, under "the same content was first made from".
- **Lineage is a graph, and the mark belongs to the path.** Behind a stored input a run knows only what each entry
  records, and another job with an equal value may have made the entry first. So every read on every path behind it is
  printed under that heading. A path through the run's own jobs is not marked, also where both lead to one entry.
- **Not built:** a stored absence as an input. It is refused at planning, also for a task that takes an absence.
- **Two records of equal content and different origin** share a key, and each keeps the origin it was given.

### Alternatives rejected
- **The producer in the key.** Equal content would be computed again for each origin.
- **The origin in `inputs.json`.** Two calls of one key share the run folder. The activity's `reads` is the record of
  each call.
- **A table of values compared by content.** It would join equal values of two results.
