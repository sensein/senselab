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
from pathlib import Path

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
    for line in trace.splitlines():
        for port, text in ADDRESS.findall(line):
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
    return found


def run_isolated(argv: list[str], trace: Path, *, may_stop: bool = False) -> set[str]:
    """Run `argv` under `ISOLATE`, its calls recorded in `trace`, and return its `contacts`.

    Raises:
        AssertionError: it does not exit 0, unless it `may_stop` at a contact it needed and has made one.
    """
    done = _run(["unshare", "--map-root-user", "--net", "--mount", "sh", "-c", ISOLATE, "sh", str(trace), *argv])
    found = contacts(trace.read_text()) if trace.is_file() else set()
    assert done.returncode == 0 or (may_stop and found), done.stdout[-4000:]
    return found


def checked(argv: list[str]) -> None:
    """Run `argv`; raise `AssertionError` with the end of its output when it does not exit 0."""
    done = _run(argv)
    assert done.returncode == 0, done.stdout[-4000:]


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False
    )


def main(label: str, network: str) -> None:
    """Send one item through the backend `label` names, under the site profile with `network`.

    An item the backend refuses for its content is answered: `mms` runs its model on it first.
    """
    from senselab._api.packaged import PACKAGED  # noqa: PLC0415 - read by the child process alone
    from senselab_core.kernel.declare import backend_label  # noqa: PLC0415 - as above
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - as above
    from senselab_core.testing.contracts import run_first  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above
    from senselab_worker.faults import FaultClass  # noqa: PLC0415 - as above
    from speech_fixture import speech  # noqa: PLC0415 - as above

    registry = PACKAGED.registry
    [(task, backend)] = [
        (t, b) for t in registry.tasks() for b in registry.backends(t.name) if backend_label(registry, b) == label
    ]
    workers = RealWorkers(ExecutionProfile.load(Path(os.environ["SENSELAB_TEST_PROFILE"]), {"network": network}))
    try:
        result = run_first(task, backend, workers(task.name, backend.name), speech())
        if network == "offline":
            time.sleep(HOLD_S)
    finally:
        workers.close()
    assert "outputs" in result or result["error"]["fault"] == FaultClass.CONTENT, result


if __name__ == "__main__":
    main(*sys.argv[1:])
