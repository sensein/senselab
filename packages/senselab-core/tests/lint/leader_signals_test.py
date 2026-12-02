"""Every signal to a worker's process group and every wait on its leader goes through one client method each.

Read from `worker_client.py`, matching by name whatever the receiver: `killpg` is referenced, and `kill`, `send_signal`
or `terminate` called, only in `_signal_group`, which only `WorkerClient._signal_leader_group` calls. A process wait,
a wait on the leader's exit or reaper event or on a local bound to one, and `_wait_for_exit` and `_members_gone` are
made only by `WorkerClient._await_leader`; `os.waitid` only by `_wait_exit`, which blocks only in the reaper `_reap`.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

SOURCE = Path(__file__).resolve().parents[2] / "src" / "senselab_core" / "runtime" / "worker_client.py"
SIGNALS = {"kill", "killpg", "send_signal", "terminate"}
PROCESS_WAITS = {"wait", "waitpid", "waitid", "wait3", "wait4", "poll", "communicate"}
LEADER_EVENTS = {"_exited", "_reaped"}
ONLY_IN: dict[str, set[str]] = {
    "signal": {"_signal_group"},
    "_signal_group": {"_signal_leader_group"},
    "process wait": {"_await_leader", "_wait_exit"},
    "blocking _wait_exit": {"_reap"},
    "leader event wait": {"_await_leader"},
    "_wait_for_exit": {"_await_leader"},
    "_members_gone": {"_await_leader"},
}
"""Each rule and the only functions that may break it."""


def _name(node: ast.AST | None) -> str | None:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


def _leader_event(node: ast.AST, aliases: set[str]) -> bool:
    """Whether `node` mentions the leader's exit or reaper event, or a local bound to one."""
    return any(_name(n) in LEADER_EVENTS or (isinstance(n, ast.Name) and n.id in aliases) for n in ast.walk(node))


def _aliases(function: ast.AST) -> set[str]:
    """The names `function` binds, directly or through each other, to a value mentioning a leader event."""
    aliases: set[str] = set()
    while True:
        bound = set(aliases)
        for node in ast.walk(function):
            targets: list[ast.expr]
            value: ast.expr | None
            if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
                targets, value = [node.target], node.iter
            elif isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.NamedExpr):
                targets, value = [node.target], node.value
            else:
                continue
            if value is not None and _leader_event(value, aliases):
                bound |= {n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)}
        if bound == aliases:
            return aliases
        aliases = bound


def _call_rule(call: ast.Call, aliases: set[str]) -> str | None:
    """The rule `call` breaks, if any."""
    name = _name(call.func)
    if name in SIGNALS:
        return "signal"
    if name in ("_signal_group", "_wait_for_exit", "_members_gone"):
        return name
    if name == "_wait_exit":
        unblocked = [kw for kw in call.keywords if kw.arg == "block" and ast.unparse(kw.value) == "False"]
        return None if unblocked else "blocking _wait_exit"
    if name not in PROCESS_WAITS:
        return None
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    events = call.args[:1] + [kw.value for kw in call.keywords if kw.arg == "event"]
    if any(_leader_event(e, aliases) for e in [receiver, *events] if e is not None):
        return "leader event wait"
    clock_wait = name == "wait" and receiver is not None and ast.unparse(receiver).lower().endswith("clock")
    return None if clock_wait else "process wait"


def _rules(node: ast.AST, aliases: set[str]) -> set[str]:
    """The rules `node` breaks, alone."""
    if isinstance(node, ast.ImportFrom):
        return {"signal"} if any(alias.name in SIGNALS for alias in node.names) else set()
    if _name(node) == "killpg" or (isinstance(node, ast.Constant) and node.value in SIGNALS):
        return {"signal"}
    rule = _call_rule(node, aliases) if isinstance(node, ast.Call) else None
    return set() if rule is None else {rule}


def callers(source: str) -> dict[str, set[str]]:
    """Map each rule in `ONLY_IN` to the innermost functions of `source` that break it."""
    found: dict[str, set[str]] = {rule: set() for rule in ONLY_IN}

    def visit(node: ast.AST, function: str, aliases: set[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, child.name, _aliases(child))
                continue
            for rule in _rules(child, aliases):
                found[rule].add(function)
            visit(child, function, aliases)

    visit(ast.parse(source), "<module>", set())
    return found


def test_each_leader_signal_and_wait_is_made_only_where_allowed() -> None:
    """Each rule is broken only by its allowed functions, and by each of them."""
    assert callers(SOURCE.read_text()) == ONLY_IN


BYPASSES = [
    ("os.kill(-pgid, 9)", "signal"),
    ("proc.kill()", "signal"),
    ("self._proc.send_signal(15)", "signal"),
    ("getattr(os, 'killpg')(pgid, 9)", "signal"),
    ("from os import killpg\n    killpg(pgid, 9)", "signal"),
    ("kp = os.killpg\n    kp(pgid, 9)", "signal"),
    ("self._proc.wait()", "process wait"),
    ("proc.poll()", "process wait"),
    ("os.waitpid(pid, 0)", "process wait"),
    ("_wait_exit(pid)", "blocking _wait_exit"),
    ("self._exited.wait(1.0)", "leader event wait"),
    ("ev = self._exited\n    self._clock.wait(ev, 1.0)", "leader event wait"),
    ("self._clock.wait(event=self._exited, timeout=1.0)", "leader event wait"),
    ("for event in [self._reaped]:\n        self._clock.wait(event, 1.0)", "leader event wait"),
]
"""Spellings of a signal or leader wait, each with the rule it breaks."""


@pytest.mark.parametrize(("body", "rule"), BYPASSES)
def test_a_signal_or_leader_wait_elsewhere_is_found_however_spelled(body: str, rule: str) -> None:
    """A function added to the module that signals the group or waits on the leader is reported under its rule."""
    source = SOURCE.read_text() + f"\n\ndef rogue(self, proc, pid, pgid):\n    {body}\n"
    assert "rogue" in callers(source)[rule]
