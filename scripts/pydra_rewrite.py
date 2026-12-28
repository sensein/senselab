"""Rewrite pydra's ``pydra/`` tree so that it runs as ``senselab_core.vendor.pydra``.

`rewrite(tree, version, commit, dependencies)` takes ``{path: bytes}`` of pydra's ``pydra/`` directory (paths relative to it) and returns
the vendored tree. Every occurrence of the word ``pydra`` (`WORD`) in a Python token (of `tokens`, which reads a source
alike on every supported Python) falls in exactly one class; one in
none raises `UnclassifiedSelfName` and nothing is returned. Classes:

- ``I1`` ``from pydra[.x] import``; ``I2`` ``import pydra[.x]`` (without ``as``, a line
  ``from senselab_core.vendor import pydra`` follows, so the name stays bound); ``use`` a name bound that way.
- ``P1`` a string that is wholly a module path of the tree, optionally ``:attr``; ``P2`` an f-string whose head is a
  package path ending in ``.``; ``P3`` the bare root in an import call or `ROOT_TUPLES`; ``P4`` the root heading a
  list of module-name parts compared with an open slice; ``P5`` ``from``/``import``/``-m`` code inside a string.
- ``S`` a `STRUCTURAL` substitution; ``N`` a `PLAIN` name; ``D`` a comment, a string statement, or a message: an
  argument of a log, warning or exception call, of a ``raise``, of a `MESSAGE_KEYWORDS` keyword or `MESSAGE_SITES`.

Edits are made at token positions; no other token changes. Files under ``tests/`` and ``conftest.py`` are left out,
``utils/_version.py`` and ``utils/_engine.py`` (pydra's engine-identity declaration) are written from `version`, `commit`
and `dependencies`, and other files are copied unchanged. A vendored tree is a fixed point: rewriting it again returns it
unchanged.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

ROOT = "senselab_core.vendor.pydra"
PREFIX = "senselab_core.vendor."
ROOT_PARTS = tuple(ROOT.split("."))
BINDING = "from senselab_core.vendor import pydra"
VERSION_FILE = "utils/_version.py"
ENGINE_FILE = "utils/_engine.py"

WORD = re.compile(r"(?:(?<![\w.\-/@])|(?<=-m))pydra(?![\w\-@])")
PATH = re.compile(r"pydra(?:\.[A-Za-z_]\w*)*")
CODE = re.compile(r"(?:(?:(?<![\w.])from|(?<![\w.])import)\s+|(?<![\w-])-m\s*)(pydra(?:\.[A-Za-z_]\w*)*)")
IMPORT_CALLS = frozenset({"files", "import_module", "__import__", "find_spec"})
ROOT_TUPLES = frozenset({"LIBRARY_PACKAGES"})
MESSAGE_CALLS = frozenset({"debug", "info", "warning", "warn", "error", "exception", "critical", "log", "fail", "skip"})
MESSAGE_CALL_SUFFIXES = ("Error", "Exception", "Warning", "Exit")
MESSAGE_KEYWORDS = frozenset({"help", "msg", "message", "reason", "description"})
MESSAGE_SITES = frozenset(
    {
        ("engine/context.py", "_unknown"),
        ("engine/job.py", "details"),
        ("engine/portable/layout.py", "LegacyLayout"),
        ("engine/submitter.py", "_warn_once"),
        ("utils/hash.py", "add_exc_note"),
    }
)
"""Calls, or assigned names, of one file whose strings are messages: an error returned, a warning, an exception note."""


@dataclass(frozen=True)
class Structural:
    """One pinned substitution: `old` occurs exactly once in `path` and becomes `new`."""

    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Plain:
    """A string literal, as written, that names pydra but not as code; left alone in each of `paths`.

    With `bound`, only a value assigned to that name or passed as that keyword; such an entry is tried first.
    """

    text: str
    reason: str
    paths: tuple[str, ...]
    bound: str | None = None


STRUCTURAL = (
    Structural(
        "utils/hash.py",
        'parts[0] == "pydra" and (len(parts) == 1 or parts[1] in ENGINE_PACKAGES)',
        'parts[:3] == ["senselab_core", "vendor", "pydra"] and (len(parts) == 3 or parts[3] in ENGINE_PACKAGES)',
    ),
    Structural(
        "compose/base/task.py",
        'if parts[:2] == ["pydra", "compose"]:\n                return parts[2]',
        'if parts[:4] == ["senselab_core", "vendor", "pydra", "compose"]:\n                return parts[4]',
    ),
)

_ROOT_LOGGER = (
    "engine/context.py",
    "engine/job.py",
    "engine/lease.py",
    "engine/links.py",
    "engine/portable/adopt.py",
    "engine/portable/entry.py",
    "engine/portable/migrate.py",
    "engine/portable/store.py",
    "engine/state.py",
    "engine/store.py",
    "engine/workflow.py",
    "environments/base.py",
    "environments/docker.py",
    "environments/images.py",
    "environments/lmod.py",
    "environments/native.py",
    "environments/singularity.py",
    "utils/etelemetry.py",
    "utils/general.py",
    "utils/hash.py",
    "utils/mount_identifier.py",
    "utils/typing.py",
)

PLAIN = (
    Plain('"pydra"', "a logger name", _ROOT_LOGGER),
    Plain('"pydra"', "the user cache directory's application name", ("utils/general.py",), bound="appname"),
    Plain('"pydra"', "the name the engine is recorded under", ("engine/context.py",), bound="ENGINE"),
    Plain(
        '"pydra.pool"',
        "a logger name",
        ("workers/pool/beater.py", "workers/pool/pool.py", "workers/pool/substrate.py", "workers/pool/worker.py"),
    ),
    Plain('"pydra.resident"', "a logger name", ("engine/procgroup.py", "engine/resident.py")),
    Plain('"pydra.submitter"', "a logger name", ("engine/runner.py", "engine/submitter.py")),
    Plain(
        '"pydra.worker"',
        "a logger name",
        ("workers/base.py", "workers/cf.py", "workers/debug.py", "workers/sge.py", "workers/slurm.py"),
    ),
    Plain('"pydra.providers"', "the entry-point group providers register under", ("engine/resident.py",)),
    Plain('"pydra.warm.owner"', "a container label", ("environments/base.py",)),
    Plain('"pydra.warm.uid"', "a container label", ("environments/base.py",)),
    Plain('"pydra.documentation"', "a field metadata key", ("compose/base/field.py", "utils/hash.py")),
    Plain('b"pydra.Absent(cause="', "a hash tag", ("engine/absent.py",)),
    Plain('b"pydra.loop("', "a hash tag", ("engine/loop.py",)),
    Plain('"pydra.sif"', "a stat cache key", ("environments/images.py",)),
    Plain('f"pydra.fastio {len(helpers)}"', "a thread name", ("utils/fastio.py",), bound="name"),
    Plain('"pydra.fastio"', "a thread name prefix", ("utils/fastio.py",), bound="thread_name_prefix"),
)


class Token(NamedTuple):
    """A token of `tokens`: its type name (as `tokenize.tok_name` gives it), its text and its ``(row, col)`` span."""

    type: str
    string: str
    start: tuple[int, int]
    end: tuple[int, int]


QUOTE = re.compile(r"([A-Za-z]*)('''|\"\"\"|'|\")")
WORD_CHARS = re.compile(r"\w*")
STRING_PREFIXES = frozenset({"r", "u", "b", "br", "rb", "f", "fr", "rf"})
FIELD_DROPPED = frozenset({"NEWLINE", "ENDMARKER", "INDENT", "DEDENT"})
"""Token types the tokenizer adds around a field's expression, which the source does not hold."""


def tokens(source: str) -> list[Token]:
    """The tokens of `source`, the same on every supported Python.

    An f-string is ``FSTRING_START``, its literal parts and format specs as written (``FSTRING_MIDDLE``), each field as
    ``OP "{"``, its expression's tokens, ``OP "!"`` and the conversion ``NAME``, ``OP ":"`` and the spec, ``OP "}"``,
    then ``FSTRING_END``; other tokens are `tokenize`'s.
    """
    return _Scanner(source, _line_starts(source)).code(0, len(source), field=False)


def _line_starts(text: str) -> list[int]:
    """The offset of each line of `text` as `tokenize` counts lines, and of the line after the last."""
    starts = [0, *(m.end() for m in re.finditer("\n", text))]
    return starts if text.endswith("\n") else [*starts, len(text)]


def _position(starts: list[int], offset: int) -> tuple[int, int]:
    """The ``(row, col)`` of `offset` under line `starts`."""
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if starts[mid] <= offset else (lo, mid - 1)
    return lo + 1, offset - starts[lo]


@dataclass(frozen=True)
class _Scanner:
    source: str
    starts: list[int]

    def token(self, kind: str, a: int, b: int) -> Token:
        return Token(kind, self.source[a:b], _position(self.starts, a), _position(self.starts, b))

    def code(self, a: int, b: int, field: bool) -> list[Token]:
        """The tokens of ``source[a:b]``; a `field` expression is tokenized in parentheses, which are dropped."""
        text = f"({self.source[a:b]})" if field else self.source[a:b]
        shift, local = (a - 1 if field else a), _line_starts(text)
        raw = list(tokenize.generate_tokens(io.StringIO(text).readline))
        out: list[Token] = []
        i = 0
        while i < len(raw):
            t, kind = raw[i], tokenize.tok_name[raw[i].type]
            start = shift + local[t.start[0] - 1] + t.start[1]
            if kind == "FSTRING_START":
                depth, i = 1, i + 1
                while depth:
                    depth += {"FSTRING_START": 1, "FSTRING_END": -1}.get(tokenize.tok_name[raw[i].type], 0)
                    i += 1
                out += self.string(start)[0]
                continue
            end = shift + local[t.end[0] - 1] + t.end[1]
            if kind == "STRING":
                out += self.string(start)[0]
            elif not field:
                out.append(Token(kind, t.string, t.start, t.end))
            elif kind not in FIELD_DROPPED and a <= start and end <= b:
                out.append(self.token(kind, start, end))
            i += 1
        return out

    def string(self, a: int) -> tuple[list[Token], int]:
        """The tokens of the string literal at `a` (one ``STRING``, or an f-string's parts) and its end offset."""
        m = QUOTE.match(self.source, a)
        assert m is not None
        prefix, quote = m.group(1).lower(), m.group(2)
        parts: list[Token] = []
        body = self.literal(m.end(), quote, "r" in prefix, "f" in prefix, parts)
        end = body + len(quote)
        if "f" not in prefix:
            return [self.token("STRING", a, end)], end
        return [self.token("FSTRING_START", a, m.end()), *parts, self.token("FSTRING_END", body, end)], end

    def literal(self, i: int, quote: str | None, raw: bool, fields: bool, out: list[Token]) -> int:
        """Scan literal text from `i` to its closing `quote` (a format spec, `quote` None, ends at ``}``); append its
        parts and fields to `out` and return the offset of the terminator."""
        text, begin = self.source, i
        while not (text.startswith(quote, i) if quote else text[i] == "}"):
            if text[i] == "\\" and not raw and fields and text.startswith("N{", i + 1):
                i = text.index("}", i) + 1
            elif text[i] == "\\" and text[i + 1] not in "{}":
                i += 2
            elif fields and quote and text.startswith(("{{", "}}"), i):
                i += 2
            elif fields and text[i] == "{":
                out += [self.token("FSTRING_MIDDLE", begin, i)] if i > begin else []
                i = begin = self.field(i, raw, out)
            else:
                i += 1
        out += [self.token("FSTRING_MIDDLE", begin, i)] if fields and i > begin else []
        return i

    def field(self, i: int, raw: bool, out: list[Token]) -> int:
        """Append the tokens of the f-string field at `i` (its ``{``) to `out`; return the offset after its ``}``."""
        out.append(self.token("OP", i, i + 1))
        j = self.expression_end(i + 1)
        out += self.code(i + 1, j, field=True)
        if self.source[j] == "!":
            k = WORD_CHARS.match(self.source, j + 1).end()  # type: ignore[union-attr]
            out += [self.token("OP", j, j + 1), self.token("NAME", j + 1, k)]
            j = k
        if self.source[j] == ":":
            out.append(self.token("OP", j, j + 1))
            j = self.literal(j + 1, None, raw, True, out)
        out.append(self.token("OP", j, j + 1))
        return j + 1

    def expression_end(self, i: int) -> int:
        """The offset of the ``!``, ``:`` or ``}`` that ends the field expression starting at `i`."""
        text, depth = self.source, 0
        while depth or not (text[i] in ":}" or (text[i] == "!" and text[i + 1] != "=")):
            word = WORD_CHARS.match(text, i).end()  # type: ignore[union-attr]
            if text[i] in "'\"" or (text[word : word + 1] in ("'", '"') and text[i:word].lower() in STRING_PREFIXES):
                i = self.string(i)[1]
                continue
            if text[i] == "#":
                i = text.index("\n", i)
                continue
            depth += 1 if text[i] in "([{" else -1 if text[i] in ")]}" else 0
            i = max(word, i + 1)
        return i


class RewriteError(Exception):
    """The tree cannot be rewritten; nothing is written."""


class UnclassifiedSelfName(RewriteError):
    """A token holds the word pydra and falls in no class."""

    def __init__(self, path: str, line: int, token: str) -> None:
        """Name the file, line and token."""
        super().__init__(f"{path}:{line}: {token!r} names pydra in no class; classify it in scripts/pydra_rewrite.py")


class SiteMoved(RewriteError):
    """A `STRUCTURAL` or `PLAIN` entry does not match its file."""

    def __init__(self, path: str, text: str, found: int) -> None:
        """Name the file, the pinned text and how often it was found."""
        super().__init__(f"{path}: {text!r} found {found} times; correct its entry in scripts/pydra_rewrite.py")


@dataclass(frozen=True)
class Site:
    """One classified occurrence: its line, class and the edit made (``old == new`` for none)."""

    path: str
    line: int
    cls: str
    old: str
    new: str
    reason: str = ""


@dataclass
class _File:
    path: str
    source: str
    modules: frozenset[str]
    packages: frozenset[str]
    starts: list[int] = field(default_factory=list)
    tokens: list[Token] = field(default_factory=list)
    tree: ast.Module = field(default_factory=lambda: ast.Module(body=[], type_ignores=[]))
    parents: dict[int, ast.AST] = field(default_factory=dict)
    nodes: dict[int, ast.Constant] = field(default_factory=dict)
    literals: list[tuple[int, int, ast.AST]] = field(default_factory=list)
    docstrings: set[int] = field(default_factory=set)
    edits: list[tuple[int, int, str]] = field(default_factory=list)
    sites: list[Site] = field(default_factory=list)
    covered: list[tuple[int, int]] = field(default_factory=list)
    plain_used: set[Plain] = field(default_factory=set)

    def offset(self, row: int, col: int) -> int:
        return self.starts[row - 1] + col

    def line_of(self, offset: int) -> int:
        return _position(self.starts, offset)[0]

    def record(self, cls: str, start: int, end: int, new: str | None = None, reason: str = "") -> None:
        old = self.source[start:end]
        self.sites.append(Site(self.path, self.line_of(start), cls, old, old if new is None else new, reason))
        if new is not None and new != old:
            self.edits.append((start, end, new))

    def fail(self, offset: int, token: str) -> UnclassifiedSelfName:
        return UnclassifiedSelfName(self.path, self.line_of(offset), token)


def _names(tree: Mapping[str, bytes]) -> tuple[frozenset[str], frozenset[str]]:
    """The dotted module and package names of `tree` (``pydra`` first), tests left out."""
    modules: set[str] = set()
    packages: set[str] = {"pydra"}
    for path in tree:
        if not path.endswith(".py") or _left_out(path):
            continue
        parts = ["pydra", *path[: -len(".py")].split("/")]
        for i in range(2, len(parts)):
            packages.add(".".join(parts[:i]))
        if parts[-1] == "__init__":
            packages.add(".".join(parts[:-1]))
        else:
            modules.add(".".join(parts))
    return frozenset(modules), frozenset(packages)


def _left_out(path: str) -> bool:
    parts = path.split("/")
    return "tests" in parts[:-1] or parts[-1] == "conftest.py"


def _index(f: _File) -> None:
    f.starts = _line_starts(f.source)
    f.tokens = tokens(f.source)
    f.tree = ast.parse(f.source)
    lines = f.source.splitlines(keepends=True)
    for node in ast.walk(f.tree):
        for child in ast.iter_child_nodes(node):
            f.parents[id(child)] = node
        parent = f.parents.get(id(node))
        # An f-string's parts and format spec carry their own position only from 3.12; the f-string stands for them.
        if isinstance(parent, ast.JoinedStr) or (isinstance(parent, ast.FormattedValue) and node is parent.format_spec):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            col = len(lines[node.lineno - 1].encode()[: node.col_offset].decode())
            f.nodes[f.offset(node.lineno, col)] = node
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and isinstance(getattr(node, "value", ""), (str, bytes)):
            start = f.offset(node.lineno, len(lines[node.lineno - 1].encode()[: node.col_offset].decode()))
            last = (node.end_lineno or node.lineno) - 1
            end = f.offset(last + 1, len(lines[last].encode()[: node.end_col_offset or 0].decode()))
            f.literals.append((start, end, node))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            col = len(lines[node.lineno - 1].encode()[: node.col_offset].decode())
            f.docstrings.add(f.offset(node.lineno, col))


def _structural(f: _File) -> None:
    for entry in STRUCTURAL:
        if entry.path != f.path:
            continue
        olds, news = f.source.count(entry.old), f.source.count(entry.new)
        if (olds, news) == (1, 0):
            start = f.source.index(entry.old)
            f.record("S", start, start + len(entry.old), entry.new)
            f.covered.append((start, start + len(entry.old)))
        elif (olds, news) == (0, 1):
            start = f.source.index(entry.new)
            f.record("S", start, start + len(entry.new))
            f.covered.append((start, start + len(entry.new)))
        else:
            raise SiteMoved(f.path, entry.old, olds)


def _imports(f: _File) -> set[int]:
    """Rewrite the import statements; return the offsets of the ``pydra`` names they hold."""
    handled: set[int] = set()
    for node in ast.walk(f.tree):
        if isinstance(node, ast.ImportFrom):
            handled |= _import_from(f, node)
        elif isinstance(node, ast.Import):
            handled |= _import(f, node)
    return handled


def _import_from(f: _File, node: ast.ImportFrom) -> set[int]:
    begin, end = _start(f, node), _end(f, node)
    words = [
        f.offset(*t.start)
        for t in f.tokens
        if t.type == "NAME" and t.string == "pydra" and begin <= f.offset(*t.start) < end
    ]
    if node.level == 0 and node.module is not None and PATH.fullmatch(node.module):
        f.record("I1", words[0], words[0] + len("pydra"), PREFIX + "pydra")
        return {words[0]}
    if node.module == PREFIX[:-1] and [a.name for a in node.names] == ["pydra"]:
        f.record("I2", words[0], words[0] + len("pydra"))
        return set(words)
    return set()


def _start(f: _File, node: ast.stmt) -> int:
    line = f.source.splitlines(keepends=True)[node.lineno - 1]
    return f.offset(node.lineno, len(line.encode()[: node.col_offset].decode()))


def _end(f: _File, node: ast.stmt) -> int:
    lines = f.source.splitlines(keepends=True)
    row = node.end_lineno or node.lineno
    col = len(lines[row - 1].encode()[: node.end_col_offset or 0].decode())
    return f.offset(row, col)


def _import(f: _File, node: ast.Import) -> set[int]:
    handled: set[int] = set()
    lines = f.source.splitlines(keepends=True)
    bare = False
    for alias in node.names:
        if not PATH.fullmatch(alias.name):
            continue
        col = len(lines[alias.lineno - 1].encode()[: alias.col_offset].decode())
        start = f.offset(alias.lineno, col)
        f.record("I2", start, start + len("pydra"), PREFIX + "pydra")
        handled.add(start)
        bare = bare or alias.asname is None
    if bare:
        end = _end(f, node)
        line_end = f.starts[(node.end_lineno or node.lineno)] - 1
        indent = lines[node.lineno - 1][: len(lines[node.lineno - 1]) - len(lines[node.lineno - 1].lstrip())]
        if f.source[end:line_end].strip() and not f.source[end:line_end].strip().startswith("#"):
            raise f.fail(end, f.source[end:line_end])
        f.edits.append((line_end, line_end, f"\n{indent}{BINDING}"))
    return handled


def _string_units(f: _File) -> Iterator[tuple[int, int, str, bool]]:
    """Yield ``(start, end, masked body, is_fstring)`` per string literal and per f-string format spec; f-string fields
    are masked by NUL."""
    tokens = f.tokens
    braces: list[int] = []
    for i, t in enumerate(tokens):
        if t.type == "FSTRING_MIDDLE" and braces and braces[-1]:
            yield f.offset(*t.start), f.offset(*t.end), t.string, True
        elif t.type == "OP" and braces and t.string in ("{", "}"):
            braces[-1] += 1 if t.string == "{" else -1
        elif t.type == "FSTRING_END":
            braces.pop()
        elif t.type == "STRING":
            start, end = f.offset(*t.start), f.offset(*t.end)
            quote = QUOTE.match(t.string)
            assert quote is not None
            yield (
                start + quote.end(),
                end - len(quote.group(2)),
                f.source[start + quote.end() : end - len(quote.group(2))],
                False,
            )
        elif t.type == "FSTRING_START":
            j, depth = i + 1, 1
            while depth:
                depth += {"FSTRING_START": 1, "FSTRING_END": -1}.get(tokens[j].type, 0)
                j += 1
            braces.append(0)
            yield _fstring_unit(f, tokens[i:j])


def _fstring_unit(f: _File, tokens: list[Token]) -> tuple[int, int, str, bool]:
    begin, finish = f.offset(*tokens[0].end), f.offset(*tokens[-1].start)
    body = list(f.source[begin:finish])
    depth, field_start = 0, 0
    for t in tokens[1:-1]:
        if t.type == "OP" and t.string == "{":
            field_start = field_start if depth else f.offset(*t.start)
            depth += 1
        elif t.type == "OP" and t.string == "}" and depth:
            depth -= 1
            if not depth:
                for k in range(field_start, f.offset(*t.end)):
                    body[k - begin] = "\0"
    return begin, finish, "".join(body), True


def _in_covered(f: _File, offset: int) -> bool:
    return any(a <= offset < b for a, b in f.covered)


def _classify_string(f: _File, begin: int, body: str, is_fstring: bool, at: int) -> None:
    offset = begin + at
    head = re.match(r"[^\0]*", body).group(0)  # type: ignore[union-attr]
    for code in CODE.finditer(body):
        if code.start(1) == at:
            if code.group(1) not in f.modules | f.packages:
                raise f.fail(offset, code.group(0))
            f.record("P5", offset, offset + len("pydra"), PREFIX + "pydra")
            return
    if _root_context(f, begin, body, offset):
        return
    if (entry := _plain(f, begin, body)) is not None:
        f.record("N", offset, offset + len("pydra"), reason=entry.reason)
        return
    if not is_fstring and at == 0 and _is_path(f, body):
        f.record("P1", offset, offset + len("pydra"), PREFIX + "pydra")
        return
    if is_fstring and at == 0 and len(head) < len(body) and head.endswith(".") and head[:-1] in f.packages:
        f.record("P2", offset, offset + len("pydra"), PREFIX + "pydra")
        return
    if _is_message(f, begin):
        f.record("D", offset, offset + len("pydra"))
        return
    raise f.fail(offset, body)


def _is_message(f: _File, begin: int) -> bool:
    """Whether the literal at `begin` is message text: an argument of a log, warning or exception call, or of a
    `MESSAGE_KEYWORDS` keyword, reached through f-strings, concatenation and ``%``/``.format``."""
    node: ast.AST | None = _literal_at(f, begin)
    while node is not None:
        parent = f.parents.get(id(node))
        if isinstance(parent, ast.keyword):
            return parent.arg in MESSAGE_KEYWORDS
        if isinstance(parent, (ast.Assign, ast.AugAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            return any(isinstance(t, ast.Name) and (f.path, t.id) in MESSAGE_SITES for t in targets)
        if isinstance(parent, ast.Call):
            if any(a is node for a in parent.args):
                callee = _callee(parent)
                return (
                    callee in MESSAGE_CALLS
                    or callee.endswith(MESSAGE_CALL_SUFFIXES)
                    or isinstance(f.parents.get(id(parent)), ast.Raise)
                    or (f.path, callee) in MESSAGE_SITES
                )
            if parent.func is node or (isinstance(parent.func, ast.Attribute) and parent.func.value is node):
                node = parent
                continue
            return False
        if not isinstance(parent, (ast.JoinedStr, ast.FormattedValue, ast.BinOp, ast.Attribute)):
            return False
        node = parent
    return False


def _literal_at(f: _File, begin: int) -> ast.AST | None:
    """The innermost string literal of `f` holding offset `begin`."""
    held = [(end - start, n) for start, end, n in f.literals if start <= begin < end]
    return min(held, key=lambda h: h[0])[1] if held else None


def _callee(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _is_path(f: _File, body: str) -> bool:
    module, _, attr = body.partition(":")
    if attr and not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", attr):
        return False
    return module != "pydra" and module in f.modules | f.packages


def _plain(f: _File, begin: int, body: str) -> Plain | None:
    """The `PLAIN` entry the literal at `begin` is, marked used; None if none."""
    node = _literal_at(f, begin)
    parent = f.parents.get(id(node))
    names = {t.id for t in parent.targets if isinstance(t, ast.Name)} if isinstance(parent, ast.Assign) else set()
    names |= {parent.arg} if isinstance(parent, ast.keyword) and parent.arg else set()
    for entry in sorted(PLAIN, key=lambda e: e.bound is None):
        if f.path in entry.paths and (entry.bound is None or entry.bound in names):
            quote = len(entry.text) - len(entry.text.lstrip("bBrRuUfF")) + 1
            if f.source[begin - quote : begin + len(body) + 1] == entry.text:
                f.plain_used.add(entry)
                return entry
    return None


def _root_context(f: _File, begin: int, body: str, offset: int) -> bool:
    """Classify a bare ``"pydra"`` by its syntax: P3, P4 or a P4 already rewritten; False otherwise."""
    node = next((n for start, n in f.nodes.items() if start < begin <= start + 3 and n.value == "pydra"), None)
    parent = f.parents.get(id(node)) if body == "pydra" and node is not None else None
    if parent is None:
        return False
    if _is_import_call(parent) or _is_root_tuple(f, parent):
        f.record("P3", offset, offset + len("pydra"), ROOT)
        return True
    return _parts_list(f, begin, node, parent)


def _parts_list(f: _File, begin: int, node: ast.AST | None, parent: ast.AST) -> bool:
    """Classify ``"pydra"`` in a list of module-name parts compared with an open slice (P4)."""
    if not isinstance(parent, (ast.List, ast.Tuple)) or not _open_slice_compare(f.parents.get(id(parent))):
        return False
    values = [e.value if isinstance(e, ast.Constant) else None for e in parent.elts]
    index = next(i for i, e in enumerate(parent.elts) if e is node)
    end = begin + len("pydra")
    if not all(isinstance(v, str) for v in values):
        return False
    if index == 0:
        quote = f.source[begin - 1]
        f.record("P4", begin - 1, end + 1, ", ".join(f"{quote}{p}{quote}" for p in ROOT_PARTS))
        return True
    if index == len(ROOT_PARTS) - 1 and tuple(values[: index + 1]) == ROOT_PARTS:
        f.record("P4", begin, end)
        return True
    return False


def _is_import_call(parent: ast.AST) -> bool:
    if not isinstance(parent, ast.Call):
        return False
    func = parent.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    return name in IMPORT_CALLS


def _is_root_tuple(f: _File, parent: ast.AST) -> bool:
    assign = f.parents.get(id(parent))
    return (
        isinstance(parent, (ast.Tuple, ast.List))
        and isinstance(assign, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in ROOT_TUPLES for t in assign.targets)
    )


def _open_slice_compare(compare: ast.AST | None) -> bool:
    if not isinstance(compare, ast.Compare):
        return False
    for side in (compare.left, *compare.comparators):
        if isinstance(side, ast.Subscript) and isinstance(side.slice, ast.Slice):
            upper = side.slice.upper
            fixed = isinstance(upper, ast.Constant) and isinstance(upper.value, int) and upper.value >= 0
            return not fixed
    return False


def _binds_pydra(f: _File) -> bool:
    for node in ast.walk(f.tree):
        if isinstance(node, ast.Import) and any(PATH.fullmatch(a.name) and a.asname is None for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == PREFIX[:-1]:
            return True
    return False


def _check_plain(f: _File) -> None:
    for entry in PLAIN:
        if f.path in entry.paths and entry not in f.plain_used:
            raise SiteMoved(f.path, entry.text, 0)


def _names_and_comments(f: _File, handled: set[int]) -> None:
    """Classify comments (D) and the name ``pydra`` outside import statements (``use``)."""
    for before, t in zip([None, *f.tokens], f.tokens, strict=False):
        start = f.offset(*t.start)
        if t.type == "COMMENT":
            for m in WORD.finditer(t.string):
                f.record("D", start + m.start(), start + m.end())
            continue
        attribute = before is not None and before.string == "."
        if t.type != "NAME" or t.string != "pydra" or attribute or start in handled or _in_covered(f, start):
            continue
        if not _binds_pydra(f):
            raise f.fail(start, t.string)
        f.record("use", start, start + len("pydra"))


def _strings(f: _File) -> None:
    """Classify every occurrence of the word in a string literal."""
    for begin, _, body, is_fstring in _string_units(f):
        for m in WORD.finditer(body):
            offset = begin + m.start()
            if _in_covered(f, offset):
                continue
            if not is_fstring and _docstring(f, begin):
                f.record("D", offset, offset + len("pydra"))
                continue
            _classify_string(f, begin, body, is_fstring, m.start())


def rewrite_file(path: str, source: str, tree: Mapping[str, bytes]) -> tuple[str, list[Site]]:
    """Rewrite one Python file of `tree`; return the new source and every classified site."""
    modules, packages = _names(tree)
    f = _File(path, source, modules, packages)
    _index(f)
    _structural(f)
    _names_and_comments(f, _imports(f))
    _strings(f)
    _check_plain(f)
    out = source
    for start, end, new in sorted(f.edits, reverse=True):
        out = out[:start] + new + out[end:]
    return out, sorted(f.sites, key=lambda s: s.line)


def _docstring(f: _File, begin: int) -> bool:
    return any(start < begin <= start + 4 for start in f.docstrings)


def version_file(version: str) -> bytes:
    """``utils/_version.py``: pydra's `version`."""
    return f'__version__ = version = "{version}"\n'.encode()


def engine_file(version: str, commit: str, dependencies: Sequence[str]) -> bytes:
    """``utils/_engine.py``: the ``__engine_identity__`` pydra records the copy under, its `version`, `commit` and
    `dependencies`."""
    identity = {"version": version, "commit": commit, "requires": list(dependencies)}
    return f"__engine_identity__ = {identity!r}\n".encode()


def rewrite(tree: Mapping[str, bytes], version: str, commit: str, dependencies: Sequence[str]) -> dict[str, bytes]:
    """The vendored tree of pydra's `tree` at `version` and `commit`, with its recorded `dependencies`.

    Raises:
        RewriteError: if a token naming pydra falls in no class or a pinned site has moved.
    """
    out: dict[str, bytes] = {}
    for path in sorted(tree):
        if _left_out(path) or path in (VERSION_FILE, ENGINE_FILE):
            continue
        if path.endswith(".py"):
            out[path] = rewrite_file(path, tree[path].decode(), tree)[0].encode()
        else:
            out[path] = tree[path]
    out[VERSION_FILE] = version_file(version)
    out[ENGINE_FILE] = engine_file(version, commit, dependencies)
    return dict(sorted(out.items()))
