# ADR-007: Trust and privacy

**Status:** accepted 2026-10-30; amended 2026-11-01, 2026-11-02, 2026-11-08; last amended 2026-12-26.

## Context
Architect review §12 (R-48):
- any model reference could make senselab download and run arbitrary hub code, including through
  MCP;
- provenance exports carried file labels that can contain participant ids;
- shared stores had no access model.

## Decision

**Model code**
- **No implicit remote code.** Model sources (hub organisations, URLs, local roots) are allowlisted
  in the execution profile.
- **Remote code runs only in an isolated env,** with the network guard on after its weights and
  code are downloaded and pinned. Weights are loaded by identity (ADR-002).
- **MCP and agent roles cannot add sources** or relax the allowlist (design §4.10).

**Privacy**
- **Keys and identities are hashes** and carry no identifiers.
- **Provenance and BEP028 exports redact paths and file names** to entity-free labels by default.
  The mapping from labels to paths stays in the private run directory.
- **Stores are per project, with filesystem permissions.**
  - A shared store does not mix projects that have different data agreements.
  - Cross-project reuse is an explicit copy, recorded in provenance.

## Consequences
- A first use of a new model source needs a one-line profile change.
- Exports are publishable by default.

## Alternatives rejected
- **Trusting `trust_remote_code` per call.** Unauditable.
- **Redacting at publish time only.** Too easy to forget.

## Amendment 2026-11-01: export redaction is built with ADR-010 (D-4)

Owner decision D-4 ([`decisions-2026-11-01.md`](../decisions-2026-11-01.md)); finding A I-2
([`reviews/full-review-2026-11-01/adrs.md`](../reviews/full-review-2026-11-01/adrs.md)). The decision
stands. The Phase 1 BEP028 exporter writes file names and paths and does not meet it, so no Phase 1
export is publishable. The redaction is built in Phase 2, with the PROV-O store of ADR-010, and the
exporter's tests require it.

## Amendment 2026-11-01: redaction as built (P2-8; Phase 2 Task 4)

- **Scope.** Paths may appear in local operator logs and in storage-infrastructure errors (`StorageDir`,
  `storage_fault`, `WrongKindError`, the store's corrupt-entry errors). They never appear in a PROV document, in an
  export, or in an error raised by the provenance read, merge and write APIs or the export API.
- **A file is named by its content address and a label.** A `senselab:File` entity carries `senselab:fileLabel`,
  `file-<n>`, allocated per run, one per content address; a second path of the same bytes is added to that label's
  paths. The grammar is checked where a record enters a store (`ProvStore.add`) and where one is read back.
- **The map is private.** `<run>/private/labels@1.json` (`labels@1.0`, mode 0600, in a 0700 directory) holds
  `{label: {address, paths}}`, written under a lease. No document holds it, and `export` never copies it.
- **`senselab:modelSource` is a source kind and an identity, never a local path** (ADR-002); a path-shaped value
  (absolute, `~`, `./`, `../`, a drive letter, a backslash) is refused at the same boundary.
- **`export(run, dest)`** reads the run's documents once, validates, profile-checks and scans those bytes, and
  copies exactly them to `<dest>/prov/prov-<writer>_all.jsonld`. The scan refuses a document with any string, key
  included, equal to a segment or stem of a path in the label map however it is spelt (`./`, `//`, backslashes), or
  holding a BIDS `sub-`/`ses-` label. Nothing is copied on a refusal (`ProfileViolation`).
- **Errors.** `ProvStore.write` and the label map raise `RunIOError`: the errno text, no filename, cause or context.
  The original error is logged for the operator. An unreadable `prov/` raises `MalformedDocument` naming an error
  class.
- **Limits.** A path never recorded in the map and carrying no `sub-`/`ses-` label, such as an operator's model
  directory in a free-text attribute, is not detected. It belongs to the writer; `modelSource` is the one such
  attribute core refuses a path in. A per-run `senselab:fileLabel` sits inside a content-addressed node, so the same
  `content:` entity labelled differently in two runs conflicts in a cross-run union; export stays per run.

## Amendment 2026-11-02: catalogue metadata binds to the pinned revision (Phase 2 Task 34a)

- A catalogue entry's license, placement and resources describe `(id, revision)`, not `id`. A model reference that
  resolves to the entry's revision carries them; one that resolves to any other commit (`org/model@main` after the
  repository moved) carries `license: None`, unverified, and is placed as an uncatalogued model (R-176).

## Amendment 2026-11-08: identifier visibility is per audience

Owner, 2026-11-08: "identifier specification may depend on use-case, that shouldn't be a blanket rule but
dependent on who sees the identifiers". [`user-scenarios.md`](../user-scenarios.md) (Terms, UX-28, UX-45,
UX-50) governs; this amendment brings the decision in line.
- **Policy.** Visibility of participant and record identifiers (and of the accounts, hosts and sites that ran
  the work) is decided per audience by a policy the data owner sets for a project or dataset: real values,
  pseudonymous ids, or none. An AI agent sees what its principal may see.
- **Default.** With no policy set, the data owner sees real identifiers and every other audience sees
  pseudonymous ids.
- **Pseudonyms are stable per dataset**: one identifier maps to one pseudonym across runs, outputs and every
  audience allowed pseudonyms. This supersedes "allocated per run" for labels shown to an audience.
- **Exports and shared reports render for their recipient audience**, never above what the policy allows that
  audience. "Publishable by default" and the export refusal of paths and `sub-`/`ses-` labels describe the
  rule for a public audience, not for every recipient.

## Amendment 2026-11-09: placement records (Phase 3 Task 20R-12)

- The writers of a run's readable part are unchanged: the run's event log carries the `placement` events. Partitions,
  accounts, node names (as written and as expanded from `${VAR}`), the site hook's `why` and the notes are rendered
  under the audience rule by one helper before they are stored or raised, for every source of the value (profile,
  override, hook answer), a value a later layer replaced included, as is the text of `SiteRefused`; both render from
  one set of names collected as the layers are applied. The operator's text goes to the log.

## Amendment 2026-11-08: the host token's guarantee (Phase 3 Task 20R-S1)

- `host_token()` is a digest of a random per-host, per-boot value (Linux boot id, macOS boot session uuid, else a
  private file in the host's temporary directory), never of the host name. It says only whether two records share a
  host on one boot.
- Anyone with a shell on that node can compute the token and so link records to the node; a group reader without
  node access cannot name the host from it, and can tell that two runs shared a host on one boot. That is the stated
  guarantee. Naming a host to its user is the audience rule above, rendered from the user's local state.
- Service registries, vLLM start locks and server logs are keyed by `host_token()`, so no shared path or file holds a
  host name.
- A run's readable part is written only by the run, its event log and its queues, as path-free documents; every
  substrate's state (pydra's pickles, Slurm worker logs, the run's own profile file, placements, manifest, inputs) sits
  under `<run>/private/`, mode 0700. On an NFSv4-ACL filesystem an inherited ACE may survive that `chmod`; that is
  residual, and a site that shares runs over such ACLs restricts the parent.
- A stored fault message renders this host's name to `<host>`. IP address literals in a fault message are not
  rendered; they are out of this amendment.

## Amendment 2026-11-11: the run's license policy (Phase 3 Task 24, T24-2)

- The license policy is run state: `licenses.json` (`run-licenses@1`), written once at the run's first start, with its
  digest written beside each attempt's
  placement (`private/placements/<attempt>.licenses`; the placement document is unchanged). It is part of no identity. `resume`, `coordinate`, the pool workers and
  `plan(...).run()` on an existing run read it back; a resume given no policy runs under it.
- A policy `Q` is at least as strict as the stored `P` when the absent policy is read as `(allow = every id, refuse =
  none, allow_unlicensed_hits = false)` and: every id `Q` allows and does not refuse, `P` allows and does not refuse;
  and `Q` allows unlicensed hits only if `P` does. A resume may tighten a policy and never loosen it; a laxer one is
  refused (`LaxerLicensePolicy`) naming the field and the ids. To loosen it, plan the run in a fresh run directory.
- Local trust: run state is the owner's to edit. The digest attributes a policy to each attempt and detects damage; it
  does not resist an edit in place, to `plan.json` or to `licenses.json`.

- 2026-12-08 (Phase 4 Task 4d-7): a pool job's payload holds no input value. A graph input is written once per identity under the run's attempt root (`inputs/<identity>/value.json`, in a `0700` directory, arrays as `.npy` beside it) and read by the worker; the payload itself stays on the checked private-pickle path until pydra can carry a job of a store it cannot describe (execution.md amendment 2026-12-08).

## Amendment 2026-12-26: embeddings that can identify a person

Owner, 2026-12-26: "ok with treating any embeddings in a shared rule", and following the same person across recordings
is scientifically useful.
- **One rule for every modality.** An embedding made to tell people apart, of a voice, a face or anything else, is
  identifying data. No modality has a rule of its own.
- **It is an ordinary output.** It is a typed `Embedding` with its space declared, stored with the project's results
  under this ADR's store rules. Comparing embeddings across recordings of a project is allowed.
- **It stays in the project.** An export or shared report for any audience but the data owner leaves out the values, and
  names what it left out, unless the data owner's policy allows that audience identifying embeddings. A pseudonymous
  audience is not such an audience: an embedding can undo a pseudonym.
- **Labels from grouping** (`P0`, `P1`) are local to the recording or set they were computed on, and are not
  identifiers of a person. A match to a participant is the data owner's record and follows the identifier policy above.
- **A backend declares it.** A backend whose embedding is made to tell people apart says so in its declaration, so the
  rule follows the data and not a list of task names. An embedding made for another purpose, such as emotion or content,
  may still carry identity; its documentation says when that is known.
- **The embedding's space carries the mark.** A space names the model and revision, and a mean, an enrollment and a
  centered vector keep it, so the mark is looked up from the space and no format has a field for it. The answer is one of
  three: made to tell people apart, made for another purpose, or not known. Where backends that list the same model
  differ, the stricter answer wins: tells people apart, then not known, then another purpose.
- **Not known is treated as identifying.** A space no backend declares, or one written by hand, is left out of an export
  and named like a declared one, unless the data owner's policy allows it.
- **Many embeddings in one value.** The rule holds for the rows of an `EmbeddingRows` as for an `Embedding` (#1006). The
  check goes by the value's `space`, not by the type or a list of tasks.
- **State.** The declaration (`BackendSpec.embedding_purpose`) and the lookup from the space
  (`kernel/embedding_space.py`) are built (#970). `export` copies only a run's provenance documents today; the check that
  no document or export holds such a value is not built yet.

## Amendment 2026-12-26: what a task may read of an input's provenance, and exporting it (#850)

ADR-002 amendment of this date. **State: designed, not built.**
- **An allowlist.** A task may declare a read only of context fields on a packaged list, each with its derivation. The
  first list is `numerics.precision` and `numerics.device_kind`. A contract test checks every declaration against it.
- **Adding a field.** It must be in the context fingerprint and must name no host, site or account.
- **Never readable by a task:** `host`, `protocol`, `env_license`, `model_source`, and the plan, node, element, attempt,
  times and profile of an entry.
- **Params may be copied.** An answer holds the params of upstream calls, and a task may copy them into its outputs
  within a project's store. Such an output follows the rules of any other output.
- **One project.** The reader follows entries of the store it was asked in, and no other; an entry elsewhere is
  `unrecorded`.
- **Export.** A lineage leaves the project only as the PROV export (ADR-010), rendered for its audience. There is no
  second export form. A lineage shown to a user follows the same audience rule.
- **Another run's params.** An answer can hold params of a run other than the one exported. Until audience rendering is
  built, `export` refuses a document whose `senselab:provenanceRead` holds a call that no activity of the run carries.
