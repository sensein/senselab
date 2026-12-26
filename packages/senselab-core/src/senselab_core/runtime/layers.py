"""The one loader of the three profile kinds (run config, dataset profile, execution profile).

`load_profile(kind, source, overrides=...)` merges layers in order: the kind's packaged default (a run config has
one), the `extends:` chain of `source`, `source` itself, then `overrides`. Mappings merge key by key and lists replace,
except the lists named in `ADDITIVE_KEYS`, which take the union: an exclusion is a floor that no later layer lifts.
`LoadedProfile.document` is the merged mapping as written; `expand_document` expands the variables of its values.
"""

import os
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import AfterValidator, JsonValue, PlainSerializer

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, thawed, value_digest
from senselab_core.kernel.declare import REGISTRY, DeclaredParams, Registry, is_whole, merged
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.config import ConfigError, load_yaml

ProfileKind = Literal["run", "dataset", "execution"]

ADDITIVE_KEYS: Final[Mapping[ProfileKind, frozenset[str]]] = {"execution": frozenset({"exclude_nodes"})}
"""Per kind, the keys of its schema whose lists add across layers."""

_EXTENDS = "extends"
_WHAT: Final[Mapping[ProfileKind, str]] = {"run": "run config", "dataset": "dataset profile", "execution": "profile"}
_PACKAGED_DIR: Final[Mapping[ProfileKind, str]] = {"run": "run", "dataset": "dataset", "execution": "profiles"}
_SUFFIXES: Final = (".yaml", ".yml")
_REF = re.compile(r"([\w.-]+):([\w.-]+)")
_VARIABLE = re.compile(r"\$\{(\w+)(:-[^}]*)?\}")


@dataclass(frozen=True)
class ProfileRef:
    """A packaged or published profile, `name:version`."""

    name: str
    version: str

    @classmethod
    def parse(cls, text: str) -> "ProfileRef":
        """Return the reference `name:version` that `text` writes.

        Raises:
            ConfigError: `text` is not two non-empty parts joined by one colon.
        """
        found = _REF.fullmatch(text)
        if found is None:
            raise ConfigError("profile reference", repr(text), "write it as name:version")
        return cls(found[1], found[2])

    def __str__(self) -> str:
        """Return `name:version`."""
        return f"{self.name}:{self.version}"


BASE_PROFILE: Final[Mapping[ProfileKind, ProfileRef]] = {"run": ProfileRef("default", "1")}
"""Per kind, the packaged profile that lies under every chain."""


class ExtendsCycle(ValueError, Refused):
    """An `extends:` chain that comes back to a profile it already reads."""


class UnsetProfileVariable(ValueError, Refused):
    """A value names an environment variable that is unset or empty and has no `${VAR:-fallback}`."""

    def __init__(self, key: str, variable: str) -> None:
        """Name the key path and the variable."""
        super().__init__(
            f"profile key {key!r} names ${{{variable}}}, which is not set: export {variable}, write the value"
            f" itself, or give a fallback as ${{{variable}:-fallback}}"
        )
        self.key, self.variable = key, variable


JsonDocument = Annotated[Mapping[str, JsonValue], AfterValidator(FrozenMapping), PlainSerializer(dict)]


class LoadedProfile(Frozen):
    """A profile read through its layers.

    Attributes:
        kind: Which of the three profiles it is.
        ref: `name:version` when `source` named a packaged profile; None for a file.
        document: The merged mapping as written, `extends` removed and variables not expanded.
        layers: Where each layer came from, base first: `name:version`, a file path, or `overrides`.
    """

    kind: ProfileKind
    ref: NonEmptyStr | None
    document: JsonDocument
    layers: tuple[NonEmptyStr, ...]

    def digest(self) -> str:
        """Return the digest of `document` alone, so where its values were written does not change it."""
        return value_digest(f"{type(self).__module__}.{type(self).__qualname__}", {"document": thawed(self.document)})


@dataclass(frozen=True)
class _Source:
    label: str
    key: str
    where: Traversable | Path
    directory: Path | None
    ref: str | None


def _versions(kind: ProfileKind) -> dict[str, list[str]]:
    directory = resources.files("senselab_core.runtime").joinpath("data", _PACKAGED_DIR[kind])
    found: dict[str, list[str]] = {}
    if directory.is_dir():
        for entry in sorted(directory.iterdir(), key=lambda e: e.name):
            if entry.name.endswith(".yaml") and "@" in entry.name:
                name, _, version = entry.name.removesuffix(".yaml").rpartition("@")
                found.setdefault(name, []).append(version)
    return found


def packaged_refs(kind: ProfileKind) -> tuple[ProfileRef, ...]:
    """Return every packaged profile of `kind`, by name and version."""
    return tuple(ProfileRef(n, v) for n, vs in sorted(_versions(kind).items()) for v in vs)


def packaged_file(kind: ProfileKind, name: str) -> Traversable:
    """Return the file of the packaged profile `name`: `name:version`, or a bare name that has one version."""
    return _locate(kind, name, None).where


def _packaged(kind: ProfileKind, ref: ProfileRef) -> _Source:
    directory = resources.files("senselab_core.runtime").joinpath("data", _PACKAGED_DIR[kind])
    return _Source(
        str(ref), f"packaged:{kind}:{ref}", directory.joinpath(f"{ref.name}@{ref.version}.yaml"), None, str(ref)
    )


def _locate(kind: ProfileKind, source: str | Path, directory: Path | None) -> _Source:
    text = os.fspath(source)
    if isinstance(source, Path) or os.sep in text or text.endswith(_SUFFIXES):
        path = Path(text) if directory is None or Path(text).is_absolute() else directory / text
        if not path.is_file():
            raise FileNotFoundError(f"{path}: not a profile file")
        return _Source(str(path), f"file:{path.resolve()}", path, path.resolve().parent, None)
    known = _versions(kind)
    ref = ProfileRef.parse(text) if ":" in text else None
    if ref is None and len(known.get(text, ())) > 1:
        raise FileNotFoundError(f"{text!r} names several packaged profiles; write one of {_refs(known)}")
    if ref is None and text in known:
        ref = ProfileRef(text, known[text][0])
    if ref is None or ref.version not in known.get(ref.name, ()):
        raise FileNotFoundError(f"{text!r} is neither a packaged profile {_refs(known)} nor a file path")
    return _packaged(kind, ref)


def _refs(known: Mapping[str, list[str]]) -> list[str]:
    return [f"{n}:{v}" for n, vs in sorted(known.items()) for v in vs]


def _chain(
    kind: ProfileKind, source: _Source, stack: tuple[_Source, ...], require: Collection[str]
) -> list[tuple[_Source, dict[str, Any]]]:
    if any(s.key == source.key for s in stack):
        raise ExtendsCycle(f"extends cycle: {' -> '.join(s.label for s in (*stack, source))}")
    document = load_yaml(source.where, _WHAT[kind])
    parent = document.pop(_EXTENDS, None)
    if parent is None:
        return [(source, document)]
    if not isinstance(parent, str) or not parent:
        raise ConfigError(_WHAT[kind], source.label, "extends is a profile name:version or a path")
    if missing := sorted(set(require) - set(document)):
        raise ConfigError(_WHAT[kind], source.label, f"a file that extends another states its own {missing}")
    return [*_chain(kind, _locate(kind, parent, source.directory), (*stack, source), require), (source, document)]


def merge_layers(
    kind: ProfileKind, base: Mapping[str, Any], top: Mapping[str, Any], registry: Registry = REGISTRY
) -> dict[str, Any]:
    """Return `top` merged over `base`: mappings merge, lists replace, and the kind's additive lists take the union.

    Raises:
        ConfigError: both hold a param that a task or backend of `registry` declares whole.
    """
    _refuse_whole_twice(kind, base, top, _whole_blocks(registry), "")
    return merged(base, top, ADDITIVE_KEYS.get(kind, frozenset()), model=None)


def _whole_blocks(registry: Registry) -> set[tuple[str, frozenset[str]]]:
    """Return the name and the members of every param declared whole."""
    models = {m for t in registry.tasks() for m in (t.params, *(b.params for b in registry.backends(t.name)))}
    return {
        (name, frozenset(field.annotation.model_fields))
        for model in models
        for name, field in model.model_fields.items()
        if is_whole(field) and isinstance(field.annotation, type) and issubclass(field.annotation, DeclaredParams)
    }


def _refuse_whole_twice(
    kind: ProfileKind,
    base: Mapping[str, Any],
    top: Mapping[str, Any],
    whole: Collection[tuple[str, frozenset[str]]],
    path: str,
) -> None:
    for key, value in top.items():
        held = base.get(key)
        if isinstance(held, Mapping) and isinstance(value, Mapping):
            if any(key == name and (set(held) <= members or set(value) <= members) for name, members in whole):
                raise ConfigError(_WHAT[kind], f"{path}{key}", "given whole or not at all; give it in one layer only")
            _refuse_whole_twice(kind, held, value, whole, f"{path}{key}.")


def load_profile(
    kind: ProfileKind,
    source: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    require: Collection[str] = (),
    registry: Registry = REGISTRY,
) -> LoadedProfile:
    """Return the profile `source` names, merged through its layers.

    `source` is a packaged profile (`name:version`, or a bare name when one version is packaged) or a path to a file.
    The layers are the kind's packaged default, the `extends:` chain of `source` (each `extends` a `name:version` or a
    path relative to the file that names it), `source`, then `overrides`; a sequence in `overrides` is read as a list.
    A file that extends another states each key in `require` itself. A param that a task or backend of `registry`
    declares whole is given in one layer only.

    Raises:
        FileNotFoundError: `source` or an `extends` is neither a packaged profile nor a file.
        ExtendsCycle: an `extends:` chain comes back to a profile it already reads.
        ConfigError: a layer cannot be read, is not a mapping, holds an `extends` that is not a string, or extends
            another without stating a key in `require`; or two layers hold a param declared whole.
    """
    chosen = _locate(kind, source, None)
    layers = _chain(kind, chosen, (), require)
    base = BASE_PROFILE.get(kind)
    if base is not None:
        packaged = _packaged(kind, base)
        if layers[0][0].key != packaged.key:
            layers.insert(0, (packaged, load_yaml(packaged.where, _WHAT[kind])))
    labels = [source.label for source, _ in layers]
    documents = [document for _, document in layers]
    if overrides is not None:
        labels.append("overrides")
        documents.append(thawed(overrides))
    merged: dict[str, Any] = {}
    for document in documents:
        merged = merge_layers(kind, merged, document, registry)
    return LoadedProfile(kind=kind, ref=chosen.ref, document=merged, layers=tuple(labels))


def expand_variables(raw: str) -> str:
    """Return `raw` with `${VAR}` and `${VAR:-fallback}` expanded; a variable unset and without fallback stays."""
    return _substitute(raw, lambda token, _name: token, ())


def _substitute(raw: str, unset: Callable[[str, str], str], keep: Collection[str]) -> str:
    def value(found: re.Match[str]) -> str:
        if found[1] in keep:
            return found[0]
        given = os.environ.get(found[1])
        if given:
            return given
        return found[2][2:] if found[2] is not None else unset(found[0], found[1])

    return _VARIABLE.sub(value, raw)


def expand_document(node: Any, key: str = "", *, keep: Collection[str] = ()) -> Any:  # noqa: ANN401 - any YAML node
    """Return `node` with the variables of every string value expanded from the environment.

    Only `${VAR}` and `${VAR:-fallback}` expand; a bare `$VAR` stays text. A variable named in `keep` is left as
    written. A list item that holds a variable and expands to the empty string is left out, so `${VAR:-}` is an
    optional item.

    Raises:
        UnsetProfileVariable: a value names a variable that is unset or empty and has no fallback, naming `key`'s path.
    """
    if isinstance(node, str):

        def refuse(_token: str, name: str) -> str:
            raise UnsetProfileVariable(key, name)

        return _substitute(node, refuse, keep)
    if isinstance(node, Mapping):
        return {k: expand_document(v, f"{key}.{k}" if key else str(k), keep=keep) for k, v in node.items()}
    if isinstance(node, list):
        items = [(item, expand_document(item, f"{key}[{i}]", keep=keep)) for i, item in enumerate(node)]
        return [new for old, new in items if not (new == "" and isinstance(old, str) and _VARIABLE.search(old))]
    return node
