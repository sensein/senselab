"""Every signal to a worker's process group and every wait on its leader goes through one client method each.

Read from `worker_client.py`: `os.killpg` is called only by `_signal_group`, which only
`WorkerClient._signal_leader_group` calls; `_wait_for_exit`, `_members_gone` and the leader `Popen`'s `wait` are
called only by `WorkerClient._await_leader`; nothing waits on the leader's exit event directly.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

SOURCE = Path(__file__).resolve().parents[2] / "src" / "senselab_core" / "runtime" / "worker_client.py"
ONLY_IN: dict[str, str | None] = {
    "os.killpg": "_signal_group",
    "_signal_group": "_signal_leader_group",
    "_wait_for_exit": "_await_leader",
    "_members_gone": "_await_leader",
    "proc.wait": "_await_leader",
    "wait(self._exited)": None,
}
"""Each call that signals the group or waits on the leader, by its source form, and the one function that makes it."""


def _form(call: ast.Call) -> str:
    name = ast.unparse(call.func)
    if name.endswith(".wait") and call.args and ast.unparse(call.args[0]) == "self._exited":
        return "wait(self._exited)"
    return name


def callers(source: str) -> dict[str, set[str]]:
    """Map each form in `ONLY_IN` to the innermost functions of `source` that call it."""
    found: dict[str, set[str]] = {form: set() for form in ONLY_IN}

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else function
            if isinstance(child, ast.Call) and (form := _form(child)) in found:
                found[form].add(function)
            visit(child, inner)

    visit(ast.parse(source), "<module>")
    return found


def test_each_leader_signal_and_wait_has_one_caller() -> None:
    """Each form is called only by its one function, and each that has one is called."""
    assert callers(SOURCE.read_text()) == {form: {function} - {None} for form, function in ONLY_IN.items()}


def test_a_second_caller_is_found() -> None:
    """A `killpg` or a leader wait outside its function is reported with the function that makes it."""
    source = "def _signal_group():\n    os.killpg(1, 9)\n\ndef elsewhere(self):\n    os.killpg(1, 15)\n"
    source += "    self._clock.wait(self._exited, 1)\n"
    found = callers(source)
    assert found["os.killpg"] == {"_signal_group", "elsewhere"} and found["wait(self._exited)"] == {"elsewhere"}
