"""Run a command where nothing outside the computer can be reached, and read whom its processes tried to reach.

Run as a script with a backend's label and a network policy, it sends one item through that
backend, under the profile `SENSELAB_TEST_PROFILE` names.
"""

import ipaddress
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

ISOLATE = """
set -e
echo "nameserver 127.0.0.1" > "$1.resolv"
mount --bind "$1.resolv" /etc/resolv.conf
echo "127.0.0.1 localhost $(uname -n)" > "$1.hosts"
mount --bind "$1.hosts" /etc/hosts
ip link set lo up
ip route add local default dev lo src 127.0.0.1
trace="$1"
shift
exec strace -f -qq --seccomp-bpf -xx -s 512 -e trace=connect,sendto,sendmsg,sendmmsg -o "$trace" "$@"
"""
"""In namespaces of its own: only the loopback device, every address on it, and name lookups sent to it unanswered,
but for this computer's own name."""
HOLD_S = 130.0
"""How long an offline backend stays loaded after its answer: a report on a timer shows only if it outlives that."""
UNREAD_LOOKUP = "a name lookup whose name was not read"
"""The contact of a socket connected to a name server that is sent no query the trace shows, such as by a `write`."""
OUTCOMES = {0: "answered", 3: "refused"}
"""What the exit status of `main` says of its one item: it has an output, or a fault. Any other: the process stopped."""
CALL = re.compile(r"^(\d+) +\w+\((\d+),")
"""The process and the descriptor of a traced call."""
ADDRESS = re.compile(r'sin6?_port=htons\((\d+)\).*?(?:inet_addr\(|inet_pton\(AF_INET6, )"([^"]*)"')
SENT = re.compile(r'"((?:\\x[0-9a-f]{2})+)"')
QUERY = re.compile(
    rb"..[\x00\x01][\x00\x20]\x00\x01\x00\x00\x00\x00\x00[\x00\x01]((?:[\x01-\x3f][\w-]+)+)\x00", re.DOTALL
)
"""A DNS query of one name, up to the name's end; its labels each follow a byte of their length."""


def _plain(text: str) -> bytes:
    return bytes.fromhex(text.replace("\\x", "")) if text.startswith("\\x") else text.encode()


def contacts(trace: str) -> set[str]:
    """Return the names looked up and the `address:port` outside this computer reached for in `trace`."""
    found = set()
    asking = set()
    for line in trace.splitlines():
        call = CALL.match(line)
        on = call.groups() if call else None
        for port, text in ADDRESS.findall(line):
            if port == "53" and " connect(" in line:
                if on in asking:
                    found.add(UNREAD_LOOKUP)
                asking.add(on)
            address = ipaddress.ip_address(_plain(text).decode())
            address = getattr(address, "ipv4_mapped", None) or address
            if not (address.is_loopback or address.is_unspecified):
                found.add(f"{address}:{port}")
        for sent in SENT.findall(line):
            if (query := QUERY.match(_plain(sent))) is not None:
                labels, name = query[1], []
                while labels:
                    name.append(labels[1 : 1 + labels[0]].decode())
                    labels = labels[1 + labels[0] :]
                found.add(".".join(name))
                asking.discard(on)
    return found | ({UNREAD_LOOKUP} if asking else set())


class Run(NamedTuple):
    """A run's outcome (`OUTCOMES`, else `stopped`), the end of its output, and its `contacts` when it was traced."""

    outcome: str
    output: str
    contacts: set[str]


def summary(network: str, done: Run, own: set[str]) -> str:
    """Return what became of an isolated run of `main` under `network`, and its contacts other than `own`."""
    held = f", then held {HOLD_S:g} s" if network == "offline" and done.outcome == "answered" else ""
    return f"{network} {done.outcome}{held}, {done.contacts - own or 'no contact'}"


def run(argv: list[str], env: Mapping[str, str] | None = None) -> Run:
    """Run `argv` with the environment `env`, this process's when None."""
    done = subprocess.run(
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False, env=env
    )
    return Run(OUTCOMES.get(done.returncode, "stopped"), done.stdout[-4000:], set())


def run_isolated(argv: list[str], trace: Path, env: Mapping[str, str] | None = None) -> Run:
    """Run `argv` as `run` does, under `ISOLATE`, its calls recorded in `trace`."""
    done = run(["unshare", "--map-root-user", "--net", "--mount", "sh", "-c", ISOLATE, "sh", str(trace), *argv], env)
    return done._replace(contacts=contacts(trace.read_text()))


def exit_code(result: Mapping[str, Any]) -> int:
    """Return the exit status that says what became of the item `result` answers (`OUTCOMES`)."""
    from senselab_worker.faults import FaultClass  # noqa: PLC0415 - read by the child process alone

    if "outputs" in result:
        return 0
    return 3 if result["error"]["fault"] == FaultClass.CONTENT else 1


def main(label: str, network: str) -> None:
    """Send one item through the backend `label` names, under the site profile with `network`, and exit."""
    from senselab._api.packaged import PACKAGED  # noqa: PLC0415 - read by the child process alone
    from senselab_core.kernel.declare import backend_label  # noqa: PLC0415 - as above
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - as above
    from senselab_core.testing.contracts import run_first  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above
    from speech_fixture import speech  # noqa: PLC0415 - as above

    registry = PACKAGED.registry
    [(task, backend)] = [
        (t, b) for t in registry.tasks() for b in registry.backends(t.name) if backend_label(registry, b) == label
    ]
    workers = RealWorkers(ExecutionProfile.load(Path(os.environ["SENSELAB_TEST_PROFILE"]), {"network": network}))
    try:
        result = run_first(task, backend, workers(task.name, backend.name), speech())
        if network == "offline" and exit_code(result) == 0:
            time.sleep(HOLD_S)
    finally:
        workers.close()
    print(result.get("error", ""))
    sys.exit(exit_code(result))


if __name__ == "__main__":
    main(*sys.argv[1:])
