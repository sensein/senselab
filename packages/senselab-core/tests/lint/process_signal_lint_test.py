"""No process signal and no wait on a process anywhere in senselab-core, except vllm's process half.

A worker's process group is pydra's (`pydra.engine.procgroup`), so senselab sends no signal and waits on no process.
Read by AST from every module of `senselab_core`, however spelled: a reference to a signalling function (`kill`,
`killpg`, `send_signal`, `terminate`, `pthread_kill`) or a process wait (`waitpid`, `waitid`, `wait3`, `wait4`,
`os.wait`, a kqueue process filter), whether called, aliased, passed to `functools.partial` or named in a string to
`getattr`; `wait`, `poll` or `communicate` on a process-named receiver; and, outside its own module, any reference
to an allowed helper function. The vllm server and the supervisor it is launched through keep theirs until vllm's
process half moves to pydra.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "senselab_core"
SIGNALS = {"kill", "killpg", "send_signal", "terminate", "pthread_kill", "pidfd_send_signal"}
WAITS = {"waitpid", "waitid", "wait3", "wait4", "KQ_FILTER_PROC", "KQ_NOTE_EXIT"}
PROCESS_METHODS = {"wait", "poll", "communicate"}
PROCESSES = {"proc", "process", "popen", "leader", "server", "child", "group"}
"""Receiver names, by their last word, that hold a process."""
MODULES = {"os", "signal", "select"}
ALLOWED = {
    "runtime/vllm_server.py": {"_killpg", "VllmServer.stop", "VllmServer._live", "VllmServer._await_health"},
    "runtime/execution/supervisor.py": {
        "_exited",
        "_reap",
        "_kill",
        "Keeper.stop",
        "Supervisor.__exit__",
    },
}
"""The functions, by module, that signal or wait on a process: vllm's process half."""
HELPERS = {name: module for module, names in ALLOWED.items() for name in names if "." not in name}
"""The allowed module-level functions, each a signal or a wait wherever another module references it."""


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _process_receiver(node: ast.expr) -> bool:
    last = _name(node)
    return last is not None and last.lstrip("_").split("_")[-1].lower() in PROCESSES


def _breaks(node: ast.AST, helpers: frozenset[str]) -> bool:  # noqa: C901, PLR0911 - one case per node kind
    """Whether `node`, alone, references a signal, a process wait or one of `helpers`."""
    named = SIGNALS | WAITS
    if _name(node) in helpers and not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)):
        return True
    if isinstance(node, ast.alias):
        found = node.name in named | helpers
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        found = node.func.attr in SIGNALS
    elif isinstance(node, ast.Attribute):
        receiver, from_module = node.value, _name(node.value) in MODULES
        found = (
            (node.attr in PROCESS_METHODS and _process_receiver(receiver))
            or (from_module and node.attr == "wait")
            or (node.attr in named and (from_module or _process_receiver(receiver)))
        )
    elif isinstance(node, ast.Name):
        found = isinstance(node.ctx, ast.Load) and node.id in named
    else:
        found = isinstance(node, ast.Constant) and node.value in named
    return found


def offenders(source: str, helpers: frozenset[str] = frozenset(HELPERS)) -> set[str]:
    """The innermost functions (`Class.method` for a method) of `source` that signal or wait on a process."""
    found: set[str] = set()

    def visit(node: ast.AST, scope: str, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, scope, f"{prefix}{child.name}.")
                continue
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, f"{prefix}{child.name}", f"{prefix}{child.name}.")
                continue
            if _breaks(child, helpers):
                found.add(scope)
            visit(child, scope, prefix)

    visit(ast.parse(source), "<module>", "")
    return found


def test_no_process_signal_outside_pydra() -> None:
    """Only the allowed functions of vllm's process half signal or wait on a process, and each of them does."""
    found = {}
    for path in sorted(p for p in PACKAGE.rglob("*.py") if not p.is_relative_to(PACKAGE / "vendor" / "pydra")):
        module = path.relative_to(PACKAGE).as_posix()
        others = frozenset(name for name, owner in HELPERS.items() if owner != module)
        names = offenders(path.read_text(encoding="utf-8"), others)
        if names:
            found[path.relative_to(PACKAGE).as_posix()] = names
    assert found == ALLOWED


BYPASSES = [
    "os.kill(-pgid, 9)",
    "os.killpg(pgid, 9)",
    "proc.kill()",
    "self._proc.send_signal(15)",
    "self.process.terminate()",
    "getattr(os, 'killpg')(pgid, 9)",
    "from os import killpg as kp\n    kp(pgid, 9)",
    "kp = os.killpg\n    kp(pgid, 9)",
    "functools.partial(os.kill, pid)(9)",
    "partial(os.killpg, pid, 9)()",
    "signal.pthread_kill(tid, 9)",
    "os.waitpid(pid, 0)",
    "os.waitid(os.P_PID, pid, os.WEXITED)",
    "os.wait()",
    "from os import waitpid\n    waitpid(pid, 0)",
    "functools.partial(os.waitpid, pid)(0)",
    "self._proc.wait()",
    "proc.poll()",
    "self.leader.communicate()",
    "w = self._proc.wait\n    w()",
    "functools.partial(self._group.proc.wait, 1)()",
    "select.kevent(pid, filter=select.KQ_FILTER_PROC, fflags=select.KQ_NOTE_EXIT)",
    "from senselab_core.runtime.execution.supervisor import _kill\n    _kill(pid, 9)",
    "from senselab_core.runtime.vllm_server import _killpg as k\n    k(pgid, 9)",
    "supervisor._reap(pid)",
]
"""Spellings of a process signal or wait."""


@pytest.mark.parametrize("body", BYPASSES)
def test_a_signal_or_process_wait_is_found_however_spelled(body: str) -> None:
    """A function that signals or waits on a process is found, under any of these spellings."""
    assert offenders(f"def rogue(self, proc, pid, pgid, tid):\n    {body}\n") == {"rogue"}


@pytest.mark.parametrize("body", ["self._clock.wait(event, 1.0)", "run.wait()", "self._stop.wait(poll_s)"])
def test_a_wait_on_an_event_or_a_run_is_not_a_process_wait(body: str) -> None:
    """A wait on an event, a clock or a run is not reported."""
    assert offenders(f"def fine(self, event, run, poll_s):\n    {body}\n") == set()
