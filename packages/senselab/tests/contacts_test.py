"""Whom each packaged backend tries to reach once its model is in the cache: nobody offline, the Hub alone online."""

import json
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

import contacts_fixture
import pytest
from contacts_fixture import HOLD_S, checked, contacts, run_isolated
from huggingface_hub import constants
from senselab._api.packaged import PACKAGED
from senselab_core.kernel.declare import BackendSpec, backend_label

REGISTRY = PACKAGED.registry
TIER_BUDGETS = json.loads((Path(__file__).parent / "data" / "tier_budgets.json").read_text())["tiers"]
"""Each test tier's budget and its derivation."""
RUNS = ("online", "offline", "online")
"""A backend's runs: one that fetches what is missing, then one isolated under each network policy."""
BACKENDS = [
    pytest.param(
        backend,
        id=backend_label(REGISTRY, backend),
        marks=[
            pytest.mark.vllm_server(starts=len(RUNS))
            if backend.server is not None
            else pytest.mark.timeout(len(RUNS) * TIER_BUDGETS["env"]["budget_s"] + HOLD_S),
            *([] if "cpu" in backend.devices else [pytest.mark.gpu]),
        ],
    )
    for task in REGISTRY.tasks()
    for backend in REGISTRY.backends(task.name)
]
OWN_ADDRESS = {"8.8.8.8:80", "2001:4860:4860::8888:80"}
"""What vLLM connects a datagram socket to, sending nothing, to read this computer's own address."""
CONTROL = """
import ctypes, socket, struct
libc = ctypes.CDLL(None)
address = struct.pack("=H2s4s8x", 2, (443).to_bytes(2, "big"), bytes([192, 0, 2, 1]))
libc.connect(libc.socket(2, 1, 0), address, len(address))
try:
    socket.getaddrinfo("reports.invalid", 443)
except OSError:
    pass
"""
"""Connects to an address from C code, and looks up a name."""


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


@pytest.mark.env
def test_transformers_reads_the_variable_that_turns_its_conversion_requests_off() -> None:
    """The installed release names it where a model is loaded."""
    files = metadata.files("transformers") or []
    [source] = [f for f in files if f.as_posix() == "transformers/modeling_utils.py"]
    assert "DISABLE_SAFETENSORS_CONVERSION" in source.read_text(encoding="utf-8")


@pytest.mark.env
@pytest.mark.model
def test_a_contact_from_any_code_is_recorded(tmp_path: Path) -> None:
    """The control of the test below: a connection from C code and a name lookup are both seen."""
    found = run_isolated([sys.executable, "-c", CONTROL], tmp_path / "trace")
    assert found == {"192.0.2.1:443", "reports.invalid"}


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_backend_reaches_for_nothing_but_the_hub(
    backend: BackendSpec, request: pytest.FixtureRequest, site_profile: object, tmp_path: Path
) -> None:
    """Its worker, or its server, and all they start, with what it needs already on this computer."""
    label = request.node.callspec.id
    first, *isolated = RUNS
    command = [sys.executable, contacts_fixture.__file__, label]
    checked([*command, first])
    own = OWN_ADDRESS if (backend.env.name or "").startswith("vllm") else set()
    found = {n: run_isolated([*command, n], tmp_path / n, may_stop=n == "online") - own for n in isolated}
    print(f"{label}, offline for {HOLD_S:g} s after its answer:", found)
    assert not found["offline"], found
    assert found["online"] <= {urlsplit(constants.ENDPOINT).hostname}, found
