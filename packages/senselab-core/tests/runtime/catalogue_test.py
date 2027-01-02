"""The runtime catalogue and the SPDX-derived license records, over a toy catalogue."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from senselab_core.kernel.license import License, MissingLicense
from senselab_core.runtime.catalogue import BatchEvidence, Catalogue, CatalogueFormatRetired, UnknownModel
from senselab_core.runtime.fake_backend import FAKE
from senselab_core.runtime.licenses import (
    LicensePolicy,
    allows,
    backend_license,
    derive_flags,
    ids_of,
    license_record,
    parse_expression,
)

SHA = "a" * 40
DIGEST = "b" * 64


def _entry(id: str = "org/m", revision: str = SHA, license: str = "{expression: MIT}", extra: str = "") -> str:
    return f"""  - id: {id}
    revision: {revision}
    tasks: [t]
    backends: [b]
    stacks: [s]
    license:
      source: card
      verified: {{date: 2026-11-01, how: hf-card}}
      gated: false
      {license[1:-1].replace(", ", chr(10) + "      ")}
    {extra}
"""


def _text(*entries: str) -> str:
    return "format: catalogue@2.0\nentries:\n" + "".join(entries)


@pytest.mark.logic
@pytest.mark.parametrize(
    "expression,flags",
    [
        ("MIT", ("yes", "none", True)),
        ("CC-BY-NC-4.0", ("no", "none", True)),
        ("GPL-3.0-only", ("yes", "strong", True)),
        ("AGPL-3.0-or-later", ("yes", "network", True)),
        ("MIT AND CC-BY-NC-4.0", ("no", "none", True)),
        ("MIT OR GPL-3.0-only", ("yes", "none", True)),
        ("CC0-1.0 OR MIT", ("yes", "none", False)),
        ("(MIT AND MPL-2.0) OR GPL-2.0-only", ("yes", "weak", True)),
        ("GPL-3.0-or-later WITH GCC-exception-3.1", ("yes", "none", True)),
    ],
)
def test_flags_derived_from_spdx(expression: str, flags: tuple[str, str, bool]) -> None:
    """Flags follow the parsed expression: AND takes the stricter side, OR the more permissive."""
    assert tuple(derive_flags(expression)) == flags
    assert (
        lic := license_record(expression, source="s", verified={"date": "2026-11-01", "how": "manual"}, gated=False)
    )
    assert (lic.commercial_use, lic.copyleft, lic.attribution) == flags


@pytest.mark.logic
@pytest.mark.parametrize(
    "bad", ["mit OR ((", "", "MIT AND", "(MIT", "MIT MIT", "Not-A-License", "MIT OR Not-A-License"]
)
def test_malformed_expression_refused(bad: str) -> None:
    """An unparseable expression and an id outside the vendored table are refused."""
    with pytest.raises(ValueError):
        derive_flags(bad)


@pytest.mark.logic
def test_a_free_flag_that_contradicts_the_expression_is_refused() -> None:
    """A flag written beside the expression must equal the derived one; `how` is a closed set."""
    verified = {"date": "2026-11-01", "how": "hf-card"}
    for flags in ({"copyleft": "none"}, {"commercial_use": "yes"}, {"attribution": False}):
        expression = {"copyleft": "GPL-3.0-only", "commercial_use": "CC-BY-NC-4.0", "attribution": "MIT"}[
            next(iter(flags))
        ]
        with pytest.raises(ValueError, match="contradict"):
            license_record(expression, source="s", verified=verified, gated=False, flags=flags)
    license_record("MIT", source="s", verified=verified, gated=False, flags={"copyleft": "none"})
    with pytest.raises(ValidationError):
        license_record("MIT", source="s", verified={"date": "2026-11-01", "how": "guess"}, gated=False)


@pytest.mark.logic
def test_expression_helpers() -> None:
    """The moved parser reads ids and evaluates AND/OR against an allowed set."""
    tree = parse_expression("MIT OR (GPL-2.0-only AND Apache-2.0)")
    assert ids_of(tree) == ["MIT", "GPL-2.0-only", "Apache-2.0"]
    assert allows(tree, frozenset({"mit"})) and not allows(tree, frozenset({"apache-2.0"}))


@pytest.mark.logic
@pytest.mark.parametrize("revision", ["main", "v1.0", "A" * 40, "a" * 39, "a" * 41, "a" * 63])
def test_catalogue_refuses_ref_revision(revision: str) -> None:
    """A revision is a 40-hex commit or a 64-hex weights digest; a ref or a malformed hash is refused."""
    with pytest.raises(ValidationError, match="never a ref"):
        Catalogue.load(_text(_entry(revision=revision)))
    assert Catalogue.load(_text(_entry(revision=DIGEST))).entry("org/m").revision == DIGEST


@pytest.mark.logic
def test_why_a_model_is_the_default_is_said_for_a_task_it_is_the_default_of() -> None:
    """A reason for another task is refused, and so is one in a format that has no reasons."""
    more = "{model: a/b, measured: '9 against 8', source: 'https://x'}"
    why = f"why_default: {{t: {{why: It is the only one., more_accurate: {more}}}}}"
    text = _text(_entry("org/a", extra=f"default_for: [t]\n    {why}")).replace("@2.0", "@2.7")
    said = Catalogue.load(text).default("t").why_default["t"]
    assert said.why == "It is the only one." and said.more_accurate is not None and said.more_accurate.model == "a/b"
    with pytest.raises(ValidationError, match="not the default for"):
        Catalogue.load(text.replace("default_for: [t]", "default_for: []"))
    with pytest.raises(ValidationError, match="catalogue@2.7"):
        Catalogue.load(text.replace("@2.7", "@2.6"))


@pytest.mark.logic
def test_a_short_name_is_a_python_name_that_one_model_of_a_task_has() -> None:
    """Two models of different tasks may share one; a word of Python, a space, and an older format are refused."""
    text = _text(_entry("org/a", extra="name: Small"), _entry("org/b", extra="name: Large")).replace("@2.0", "@2.8")
    assert [e.name for e in Catalogue.load(text).entries] == ["Small", "Large"]
    for bad in ("Small", "class", "A B", "_a", "1a", "''"):
        with pytest.raises(ValidationError):
            Catalogue.load(text.replace("Large", bad))
    with pytest.raises(ValidationError, match="catalogue@2.8"):
        Catalogue.load(text.replace("@2.8", "@2.7"))


@pytest.mark.logic
def test_catalogue_lookup_defaults_and_sources(tmp_path: Path) -> None:
    """`entry`, `default` and `sources` over a toy catalogue read from text and from a path."""
    text = _text(
        _entry("org/a", extra="default_for: [t]"),
        _entry("other/b", revision=DIGEST),
        _entry("local-name", license="{expression: Apache-2.0}"),
    )
    path = tmp_path / "c.yaml"
    path.write_text(text)
    for catalogue in (Catalogue.load(text), Catalogue.load(path)):
        assert catalogue.default("t").id == "org/a"
        assert catalogue.entry("other/b").revision == DIGEST
        assert catalogue.sources() == ("org", "other")
        with pytest.raises(UnknownModel):
            catalogue.entry("org/none")
        with pytest.raises(UnknownModel):
            catalogue.default("nothing")


@pytest.mark.logic
@pytest.mark.parametrize(
    "text",
    [
        _text(_entry(), _entry()),
        _text(_entry("a/x", extra="default_for: [t]"), _entry("a/y", extra="default_for: [t]")),
        _text(_entry(extra="default_for: [other]")),
        _text(_entry(license="{expression: GPL-3.0-only, copyleft: none}")),
        _text(_entry(extra="resources: {a100: {}}")),
        "format: catalogue@3.0\nentries: []\n",
        "format: catalogue@2.0\nentries:\n  - id: org/m\n",
    ],
    ids=["repeat", "two-defaults", "default-not-in-tasks", "contradicting-flag", "resources", "major", "incomplete"],
)
def test_catalogue_refuses_bad_files(text: str) -> None:
    """Repeated ids, two defaults, a default outside the tasks, a contradicting flag, inline resources, a major."""
    with pytest.raises((ValidationError, ValueError)):
        Catalogue.load(text)


def _lic(expression: str, how: str = "pep639", date: str = "2026-11-01", gated: bool = False) -> License:
    return license_record(expression, source="lock", verified={"date": date, "how": how}, gated=gated)


@pytest.mark.logic
def test_backend_license_from_lock_records() -> None:
    """The code license is the AND of the lock's packages, flags derived, dated by the latest record."""
    got = backend_license(
        FAKE,
        {"a": _lic("MIT", date="2026-10-01"), "b": _lic("MPL-2.0", date="2026-11-01"), "c": _lic("MIT", gated=True)},
    )
    assert got.expression == "(MIT) AND (MPL-2.0)"
    assert (got.commercial_use, got.copyleft, got.gated) == ("yes", "weak", True)
    assert dict(got.verified) == {"date": "2026-11-01", "how": "pep639"}
    assert backend_license(FAKE, {"a": _lic("MIT"), "b": _lic("MIT", how="manual")}).verified["how"] == "manual"
    assert backend_license(FAKE, {"a": _lic("MIT")}).expression == "MIT"


@pytest.mark.logic
def test_a_license_policy_is_the_users_allowed_and_refused_ids() -> None:
    """A policy accepts what its allowed, unrefused ids satisfy (case ignored) and refuses a missing record."""
    either, both = _lic("MIT OR GPL-3.0-only"), _lic("MIT AND MPL-2.0")
    refuse_gpl, only_mit = LicensePolicy(refuse=frozenset({"gpl-3.0-only"})), LicensePolicy(allow=frozenset({"MIT"}))
    assert refuse_gpl.refusal("x", either) is None and refuse_gpl.refusal("x", both) is None
    assert only_mit.refusal("x", either) is None
    assert "MIT AND MPL-2.0" in str(only_mit.refusal("x", both))
    neither = LicensePolicy(refuse=frozenset({"MIT", "GPL-3.0-only"}))
    assert "x is licensed 'MIT OR GPL-3.0-only'" in str(neither.refusal("x", either))
    assert LicensePolicy().refusal("x", None) == "x has no license record"


@pytest.mark.logic
def test_backend_license_refuses_missing_and_empty_records() -> None:
    """A package without a record raises `MissingLicense`; no packages at all raise `ValueError`."""
    with pytest.raises(MissingLicense, match="package b"):
        backend_license(FAKE, {"a": _lic("MIT"), "b": None})
    with pytest.raises(ValueError, match="no lock records"):
        backend_license(FAKE, {})


@pytest.mark.logic
def test_backend_entry_is_the_first_model_else_the_task_default() -> None:
    """A backend runs its first declared model, else its task's catalogue default, else no model."""
    catalogue = Catalogue.load(_text(_entry("org/declared"), _entry("org/default", extra="default_for: [t]")))
    backend = FAKE.model_copy(update={"task": "t", "precision": {"cpu": "float32"}})
    declared = backend.model_copy(update={"models": ("org/declared",)})
    assert catalogue.backend_entry(declared) == catalogue.entry("org/declared")
    assert catalogue.backend_entry(backend) == catalogue.entry("org/default")
    assert Catalogue.load(_text(_entry())).backend_entry(backend) is None
    with pytest.raises(UnknownModel):
        Catalogue.load(_text(_entry())).backend_entry(backend.model_copy(update={"models": ("org/absent",)}))


@pytest.mark.logic
def test_a_catalogue_file_holds_no_resource_tables() -> None:
    """Measures are not the catalogue's: a file that names `resource_tables` is refused, not read."""
    with pytest.raises(ValueError, match="resource_tables"):
        Catalogue.load(_text(_entry()) + "resource_tables: []\n")


@pytest.mark.logic
def test_catalogue1_refused_as_retired() -> None:
    """A `catalogue@1.0` document is refused as retired, naming the rewrite, never read as corrupt."""
    with pytest.raises(CatalogueFormatRetired, match="catalogue@2.8"):
        Catalogue.load(_text(_entry(extra="resources: {}")).replace("catalogue@2.0", "catalogue@1.0"))


RUN = {
    "backend": "b",
    "backend_version": "1",
    "model": SHA,
    "env_lock": DIGEST,
    "backend_params": DIGEST,
    "device": "cuda",
    "sha": SHA,
    "job": "1",
    "verdict": "pass",
}
"""A passing batch-invariance run of backend `b`."""


@pytest.mark.logic
def test_batch_evidence_is_a_passing_run_at_a_commit() -> None:
    """Evidence names the commit and job that passed; a failing verdict or a ref is refused."""
    assert BatchEvidence.model_validate(RUN).verdict == "pass"
    for bad in ({"verdict": "fail"}, {"sha": "main"}, {"job": ""}, {"env_lock": ""}):
        with pytest.raises(ValidationError):
            BatchEvidence.model_validate({**RUN, **bad})


INPUT = "{audio_rate: {value: 16000, source: {file: preprocessor_config.json, key: sampling_rate}}}"


def _with_input(body: str, fmt: str = "catalogue@2.2") -> str:
    return _text(_entry(extra=f"input: {body}")).replace("catalogue@2.0", fmt)


@pytest.mark.logic
def test_an_entry_states_the_targets_its_processor_config_gives() -> None:
    """A target holds its value and the processor config file and key it was read from; the catalogue serves them."""
    catalogue = Catalogue.load(_with_input(INPUT))
    entry = catalogue.entry("org/m")
    assert entry.input is not None and entry.input.audio_rate is not None
    assert entry.input.audio_rate.source.model_dump() == {"file": "preprocessor_config.json", "key": "sampling_rate"}
    assert catalogue.input_targets("org/m") == {"audio_rate": 16000}
    assert Catalogue.load(_text(_entry())).input_targets("org/m") == {}
    with pytest.raises(UnknownModel):
        catalogue.input_targets("org/other")


@pytest.mark.logic
@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("{}", "no target"),
        ("{audio_rate: {value: 16000}}", "source"),
        ("{audio_rate: {value: 16000.5, source: {file: p.json, key: k}}}", "audio_rate"),
        ("{fps: {value: fast, source: {file: p.json, key: k}}}", "fps"),
        ("{resolution: {value: [256], source: {file: p.json, key: k}}}", "resolution"),
        ("{sampling_rate: {value: 1, source: {file: p.json, key: k}}}", "sampling_rate"),
        ("{audio_rate: {value: 16000, source: {file: '', key: k}}}", "file"),
    ],
)
def test_an_input_that_states_nothing_or_a_wrong_type_is_refused(body: str, match: str) -> None:
    """An input names at least one target, each typed as the task's param and sourced."""
    with pytest.raises(ValueError, match=match):
        Catalogue.load(_with_input(body))


@pytest.mark.logic
def test_an_input_is_a_catalogue_2_2_field() -> None:
    """A document that declares an older format and carries an `input` is refused."""
    assert Catalogue.load(_with_input(INPUT))
    with pytest.raises(ValueError, match="catalogue@2.2"):
        Catalogue.load(_with_input(INPUT, "catalogue@2.1"))


@pytest.mark.logic
def test_batch_invariance_is_a_catalogue_2_1_field() -> None:
    """A catalogue is written as `catalogue@2.8`; a `catalogue@2.0` document carrying evidence is refused."""
    assert Catalogue(entries=()).format == "catalogue@2.8"
    assert Catalogue.load("format: catalogue@2.1\nentries: []\nbatch_invariance: [" + json.dumps(RUN) + "]\n")
    with pytest.raises(ValueError, match="catalogue@2.1"):
        Catalogue.load("format: catalogue@2.0\nentries: []\nbatch_invariance: [" + json.dumps(RUN) + "]\n")


@pytest.mark.logic
def test_an_entry_may_declare_its_maximum_input_and_the_digests_of_its_files() -> None:
    """`max_input` is a positive sample count at a positive rate, `files` names to sha256 digests; both are optional."""
    plain = Catalogue.load(_text(_entry()))
    assert plain.entry("org/m").max_input is None and dict(plain.entry("org/m").files) == {}
    given = Catalogue.load(
        _text(_entry(extra=f"max_input: {{samples: 164080, sampling_rate: 16000}}\n    files: {{a/b.pb: {DIGEST}}}"))
    )
    entry = given.entry("org/m")
    assert (entry.max_input.samples, entry.max_input.sampling_rate) == (164080, 16000)  # type: ignore[union-attr]
    assert entry.max_input.seconds_ns == 10_255_000_000  # type: ignore[union-attr]
    assert dict(entry.files) == {"a/b.pb": DIGEST}
    for bad in (
        "max_input: {samples: 0, sampling_rate: 16000}",
        "max_input: {samples: 5, sampling_rate: -1}",
        "max_input: {samples: 5}",
        "files: {a: nothex}",
    ):
        with pytest.raises(ValidationError):
            Catalogue.load(_text(_entry(extra=bad)))


@pytest.mark.logic
def test_an_entry_of_a_url_is_pinned_by_the_digest_of_what_it_serves() -> None:
    """Its reference is a URL reference, and it adds no hub organisation."""
    address, digest = "https://example.org/w.pt", "d" * 64
    catalogue = Catalogue.load(_text(_entry(address, digest)))
    assert str(catalogue.entry(address).ref) == f"url:{address}#sha256={digest}" and catalogue.sources() == (
        "example.org",
    )


@pytest.mark.logic
def test_an_entry_names_the_languages_its_model_was_made_for() -> None:
    """Each is an ISO 639 code, held by its two letters; none is stated unless the card names them."""
    text = _text(_entry(extra="languages: [eng, yue]")).replace("catalogue@2.0", "catalogue@2.6")
    assert (
        Catalogue.load(text).entries[0].languages == ("en", "yue")
        and Catalogue.load(_text(_entry())).entries[0].languages == ()
    )
    with pytest.raises(ValueError, match="languages"):
        Catalogue.load(text.replace("eng", "Klingon"))
    with pytest.raises(ValueError, match="catalogue@2.6"):
        Catalogue.load(text.replace("catalogue@2.6", "catalogue@2.5"))
