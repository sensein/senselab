"""Whom each packaged backend tries to reach once its model is in the cache: nobody offline, the Hub alone online."""

import json
import os
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

import contacts_fixture
import pytest
from contacts_fixture import HOLD_S, UNREAD_LOOKUP, Run, contacts, exit_code, run, run_isolated, summary
from huggingface_hub import constants
from senselab._api.packaged import PACKAGED
from senselab_core.kernel.declare import BackendSpec, backend_label
from senselab_core.runtime.launch import OPT_OUTS
from senselab_worker.faults import FaultClass

REGISTRY = PACKAGED.registry
TIER_BUDGETS = json.loads((Path(__file__).parent / "data" / "tier_budgets.json").read_text())["tiers"]
"""Each test tier's budget and its derivation."""
RUNS = 3
"""A backend's runs: one that fetches what is missing, then one isolated under each network policy."""
BACKENDS = [
    pytest.param(
        backend,
        id=backend_label(REGISTRY, backend),
        marks=[
            pytest.mark.vllm_server(starts=RUNS)
            if backend.server is not None
            else pytest.mark.timeout(RUNS * TIER_BUDGETS["env"]["budget_s"] + HOLD_S),
            *([] if "cpu" in backend.devices else [pytest.mark.gpu]),
        ],
    )
    for task in REGISTRY.tasks()
    for backend in REGISTRY.backends(task.name)
]
OWN_ADDRESS = {"8.8.8.8:80", "2001:4860:4860::8888:80"}
"""What vLLM connects a datagram socket to, sending nothing, to read this computer's own address."""
CONTROL = """
import ctypes, os, socket, struct
libc = ctypes.CDLL(None)
address = struct.pack("=H2s4s8x", 2, (443).to_bytes(2, "big"), bytes([192, 0, 2, 1]))
libc.connect(libc.socket(2, 1, 0), address, len(address))
try:
    socket.getaddrinfo("reports.invalid", 443)
except OSError:
    pass
lookup = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
lookup.connect(("127.0.0.1", 53))
os.write(lookup.fileno(), bytes.fromhex("123401000001000000000000067265706f727407696e76616c69640000010001"))
"""
"""Connects to an address from C code, looks up a name, and looks up another by a `write`."""


def _hex(sent: bytes) -> str:
    return "".join(f"\\x{byte:02x}" for byte in sent)


@pytest.mark.logic
def test_the_names_and_outside_addresses_of_a_trace_are_read() -> None:
    """In either form strace writes an address; what stays on the computer is no contact."""
    query = b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x05stats\x04vllm\x02ai\x00\x00\x01\x00\x01"
    lines = [
        '7 connect(3, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("127.0.0.1")}, 16) = 0',
        f'7 sendmmsg(3, [{{msg_hdr={{msg_iov=[{{iov_base="{_hex(query)}", iov_len=31}}]}}}}], 1, 0 <unfinished ...>',
        "7 connect(4, {sa_family=AF_INET6, sin6_port=htons(443), sin6_flowinfo=htonl(0), "
        'inet_pton(AF_INET6, "2001:db8::1", &sin6_addr), sin6_scope_id=0}, 28) = -1 ENETUNREACH',
        f'8 connect(5, {{sa_family=AF_INET, sin_port=htons(80), sin_addr=inet_addr("{_hex(b"192.0.2.1")}")}}, 16) = 0',
        '8 connect(6, {sa_family=AF_INET6, sin6_port=htons(9), inet_pton(AF_INET6, "::ffff:127.0.0.1", &x)}, 28)',
        f'8 connect(7, {{sa_family=AF_UNIX, sun_path="{_hex(b"/run/socket")}"}}, 110) = 0',
    ]
    assert contacts("\n".join(lines)) == {"stats.vllm.ai", "2001:db8::1:443", "192.0.2.1:80"}
    assert contacts(lines[0]) == {UNREAD_LOOKUP}
    assert contacts("\n".join([lines[0], *lines[:2]])) == {"stats.vllm.ai", UNREAD_LOOKUP}
    assert contacts("\n".join(lines[:2] * 2)) == {"stats.vllm.ai"}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        ({"outputs": {}}, "answered"),
        ({"error": {"fault": FaultClass.CONTENT}}, "refused"),
        ({"error": {"fault": FaultClass.INFRASTRUCTURE}}, "stopped"),
    ],
)
def test_only_an_output_is_an_answer(result: dict[str, object], outcome: str) -> None:
    """A fault of the item is a refusal, since a model that never loaded is filed as one too."""
    done = run([sys.executable, "-c", f"import sys; sys.exit({exit_code(result)})"])
    assert done.outcome == outcome


@pytest.mark.logic
@pytest.mark.parametrize(
    ("network", "outcome", "held"),
    [("offline", "answered", True), ("offline", "stopped", False), ("online", "answered", False)],
)
def test_a_run_is_said_to_be_held_only_when_it_was(network: str, outcome: str, held: bool) -> None:
    """An offline run that answered."""
    assert (f"then held {HOLD_S:g} s" in summary(network, Run(outcome, "", set()), set())) == held


@pytest.mark.env
def test_transformers_reads_the_variable_that_turns_its_conversion_requests_off() -> None:
    """The installed release names it where a model is loaded."""
    files = metadata.files("transformers") or []
    [source] = [f for f in files if f.as_posix() == "transformers/modeling_utils.py"]
    assert "DISABLE_SAFETENSORS_CONVERSION" in source.read_text(encoding="utf-8")


@pytest.mark.env
@pytest.mark.model
def test_a_contact_from_any_code_is_recorded(tmp_path: Path) -> None:
    """The control of the test below: a connection from C code and both name lookups are seen."""
    done = run_isolated([sys.executable, "-c", CONTROL], tmp_path / "trace")
    assert done.outcome == "answered", done.output
    assert done.contacts == {"192.0.2.1:443", "reports.invalid", UNREAD_LOOKUP}


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_backend_reaches_for_nothing_but_the_hub(
    backend: BackendSpec, request: pytest.FixtureRequest, site_profile: object, tmp_path: Path
) -> None:
    """Its worker, or its server, and all they start, with what it needs already on this computer.

    A resolver that connects on one thread and sends on another also gives `UNREAD_LOOKUP`, a false alarm: look for
    that first, in the trace.
    """
    label = request.node.callspec.id
    own = OWN_ADDRESS if (backend.env.name or "").startswith("vllm") else set()
    command = [sys.executable, contacts_fixture.__file__, label]
    env = {**os.environ, **OPT_OUTS} if backend.env.kind == "server" else None  # as its client's pool worker
    fetched = run([*command, "online"], env)
    assert fetched.outcome == "answered", fetched.output
    offline, online = (run_isolated([*command, n], tmp_path / n, env) for n in ("offline", "online"))
    print(f"{label}: {summary('offline', offline, own)}; {summary('online', online, own)}")
    assert offline.outcome == "answered", offline.output
    assert not offline.contacts - own
    assert online.contacts - own <= {urlsplit(constants.ENDPOINT).hostname}
    assert online.outcome == "answered" or online.contacts - own, online.output
