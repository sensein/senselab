"""The transient-fault classifier, the retry policy and retry."""

import ast
import errno
import inspect
import os
import socket
import ssl
import urllib.error
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from types import ModuleType

import httpx
import numpy
import pytest
import senselab_core.runtime.retry as retry_module
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from lease_clock_fixture import ManualClock
from senselab_core.runtime.faults import is_transient
from senselab_core.runtime.retry import RetryPolicy, retry_on_transient_error
from senselab_core.runtime.storage import storage_fault
from senselab_worker import codec
from senselab_worker.faults import ArrayIntegrityError, ArrayReadError, FaultClass, classify

POLICY = RetryPolicy(attempts=3, first_backoff_s=1.0)


def _http_error(status: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.org/f", status, "status", Message(), None)


@pytest.mark.logic
def test_a_definitive_404_is_not_retried(hub_error: Callable[..., Exception]) -> None:
    """A missing repo, whose status is only on `.response.status_code`, is permanent."""
    exc = hub_error(404, RepositoryNotFoundError)
    assert not hasattr(exc, "code") and not hasattr(exc, "status_code")
    assert is_transient(exc) is False


@pytest.mark.logic
def test_a_try_is_logged_without_the_query_of_an_address(caplog: pytest.LogCaptureFixture, clock: ManualClock) -> None:
    """The query of an address can hold a signature."""
    tries = iter([ConnectionResetError("503 for https://files.example/a?X-Signature=secret"), None])

    def once() -> None:
        if (error := next(tries)) is not None:
            raise error

    with caplog.at_level("WARNING", "senselab"):
        retry_on_transient_error(once, POLICY, clock=clock)
    assert "https://files.example/a. Retrying" in caplog.text and "secret" not in caplog.text


@pytest.mark.logic
def test_a_gated_403_is_not_retried(hub_error: Callable[..., Exception]) -> None:
    """403 means the token lacks access; waiting does not grant it."""
    assert is_transient(hub_error(403, GatedRepoError)) is False


@pytest.mark.logic
@pytest.mark.parametrize(("status", "transient"), [(429, True), (500, True), (503, True), (404, False), (401, False)])
def test_an_http_status_decides_for_every_client(
    hub_error: Callable[..., Exception], status: int, transient: bool
) -> None:
    """429 and 5xx are transient and every other status is permanent, from the Hub, httpx and urllib alike."""
    request = httpx.Request("GET", "https://example.org/f")
    response = httpx.Response(status, request=request)
    assert is_transient(hub_error(status)) is transient
    assert is_transient(httpx.HTTPStatusError("s", request=request, response=response)) is transient
    assert is_transient(_http_error(status)) is transient


@pytest.mark.logic
@pytest.mark.parametrize(("status", "transient"), [(429, True), (500, True), (503, True), (404, False), (401, False)])
def test_each_clients_own_error_carries_its_status(
    hub_client: ModuleType, hub_error: Callable[..., Exception], status: int, transient: bool
) -> None:
    """The Hub's error and its HTTP client's own `raise_for_status` error classify alike, by status alone."""
    url = "https://huggingface.co/api/models/org/m/revision/main"
    with pytest.raises(hub_client.HTTPStatusError) as plain:
        hub_client.Response(status, request=hub_client.Request("GET", url)).raise_for_status()
    assert is_transient(hub_error(status)) is transient
    assert is_transient(plain.value) is transient


@pytest.mark.logic
def test_the_status_is_read_from_any_response_not_one_client_class() -> None:
    """An error of a client the classifier does not import is classified by its `response.status_code`."""

    class OtherClientError(Exception):
        def __init__(self, status: int) -> None:
            super().__init__(status)
            self.response = type("Response", (), {"status_code": status})()

    assert is_transient(OtherClientError(503)) is True
    assert is_transient(OtherClientError(404)) is False


@pytest.mark.logic
def test_the_hub_clients_transport_errors_are_retried(hub_client: ModuleType) -> None:
    """A connect error or timeout of the Hub's own HTTP client, and of httpx, is transient."""
    for client in (hub_client, httpx):
        assert is_transient(client.ConnectError("connection refused")) is True
        assert is_transient(client.ReadTimeout("timed out")) is True


@pytest.mark.logic
def test_connection_and_timeout_errors_are_retried() -> None:
    """Statusless network failures, in the shapes each client raises them, are transient."""
    assert is_transient(httpx.ConnectError("connection refused")) is True
    assert is_transient(httpx.ReadTimeout("timed out")) is True
    assert is_transient(ConnectionResetError("reset by peer")) is True
    assert is_transient(TimeoutError("timed out")) is True
    assert is_transient(urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))) is True
    assert is_transient(urllib.error.URLError("unknown url type: ftp")) is False


@pytest.mark.logic
@pytest.mark.parametrize(
    "code", [errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT, errno.ECONNRESET, errno.EIO, errno.ESTALE, errno.ENETUNREACH]
)
def test_a_transient_errno_is_retried(code: int) -> None:
    """An `OSError` whose errno names a fault that can clear by itself is transient."""
    assert is_transient(OSError(code, "x")) is True


@pytest.mark.logic
@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError(errno.ENOENT, "no such file"),
        PermissionError(errno.EACCES, "denied"),
        IsADirectoryError(errno.EISDIR, "is a directory"),
        OSError(errno.ENOSPC, "full"),
        OSError("no errno"),
        ValueError("bad argument"),
    ],
)
def test_a_permanent_fault_is_not_retried(exc: Exception) -> None:
    """A missing file, a refused permission, a full disk or a programming error is permanent."""
    assert is_transient(exc) is False


@pytest.mark.logic
def test_only_a_temporary_name_resolution_failure_is_transient() -> None:
    """`socket.gaierror` carries an `EAI_*` code, not an errno: only `EAI_AGAIN` is transient."""
    assert is_transient(socket.gaierror(socket.EAI_AGAIN, "try again")) is True
    assert is_transient(socket.gaierror(socket.EAI_NONAME, "unknown host")) is False


@pytest.mark.logic
def test_cause_cycle_terminates() -> None:
    """A cause chain or a `URLError` reason that loops back is walked once and is permanent."""
    a, b = OSError("a"), OSError("b")
    a.__cause__, b.__cause__ = b, a
    assert is_transient(a) is False
    looped = urllib.error.URLError("x")
    looped.reason = looped
    assert is_transient(looped) is False
    wrapped = OSError("no errno")
    wrapped.__cause__ = urllib.error.URLError(wrapped)
    assert is_transient(wrapped) is False


@pytest.mark.logic
@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        (ssl.SSLEOFError(8, "EOF in violation of protocol"), True),
        (ssl.SSLZeroReturnError(6, "TLS connection closed"), True),
        (ssl.SSLSyscallError(5, "syscall"), True),
        (ssl.SSLWantReadError(2, "want read"), True),
        (ssl.SSLError(errno.EIO, "SSL code that equals EIO"), False),
        (ssl.SSLError(errno.EINTR, "SSL code that equals EINTR"), False),
        (ssl.SSLCertVerificationError(1, "certificate verify failed"), False),
    ],
    ids=repr,
)
def test_ssl_error_classified_by_type(exc: ssl.SSLError, transient: bool) -> None:
    """An `SSLError` carries an SSL code where an errno would be: its class decides, never the errno table."""
    assert is_transient(exc) is transient
    assert is_transient(urllib.error.URLError(exc)) is transient


@pytest.fixture
def clock(lease_clock: Callable[..., ManualClock]) -> ManualClock:
    """A clock whose sleeps are recorded and advance it."""
    return lease_clock()


@pytest.mark.logic
def test_retry_surfaces_a_permanent_os_error_on_the_first_attempt(clock: ManualClock) -> None:
    """A `FileNotFoundError` inside a retried call raises at once, with no backoff."""
    calls = {"n": 0}

    def _missing() -> str:
        calls["n"] += 1
        raise FileNotFoundError(errno.ENOENT, "no such file", "/models/w.bin")

    with pytest.raises(FileNotFoundError):
        retry_on_transient_error(_missing, POLICY, clock=clock)
    assert calls["n"] == 1 and clock.slept == []


@pytest.mark.logic
def test_retry_stops_on_a_404_and_backs_off_on_a_429(hub_error: Callable[..., Exception], clock: ManualClock) -> None:
    """A 404 raises on the first attempt; a 429 is retried after the policy's first backoff."""
    calls = {"n": 0}

    def _not_found() -> str:
        calls["n"] += 1
        raise hub_error(404, RepositoryNotFoundError)

    with pytest.raises(RepositoryNotFoundError):
        retry_on_transient_error(_not_found, POLICY, clock=clock)
    assert calls["n"] == 1

    calls["n"] = 0

    def _throttled_once() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise hub_error(429)
        return "ok"

    assert retry_on_transient_error(_throttled_once, POLICY, clock=clock) == "ok"
    assert calls["n"] == 2 and clock.slept == [1.0]


@pytest.mark.logic
def test_the_retry_policy_is_the_argument_and_no_environment_variable(
    monkeypatch: pytest.MonkeyPatch, clock: ManualClock
) -> None:
    """The attempts and the doubling backoff come from the policy passed; `SENSELAB_HF_MAX_RETRIES` is not read."""
    monkeypatch.setenv("SENSELAB_HF_MAX_RETRIES", "1")
    calls = {"n": 0}

    def _down() -> str:
        calls["n"] += 1
        raise ConnectionResetError(errno.ECONNRESET, "reset")

    with pytest.raises(ConnectionResetError):
        retry_on_transient_error(_down, RetryPolicy(attempts=4, first_backoff_s=0.5), clock=clock)
    assert calls["n"] == 4 and clock.slept == [0.5, 1.0, 2.0]
    assert "max_retries" not in inspect.signature(retry_on_transient_error).parameters


@pytest.mark.logic
def test_retry_imports_no_undeclared_http_client() -> None:
    """The retry and fault modules import neither `requests` nor anything optionally."""
    for module in (retry_module, inspect.getmodule(is_transient)):
        tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert "requests" not in imported
        guarded = [n for t in ast.walk(tree) if isinstance(t, ast.Try) for n in ast.walk(t)]
        assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in guarded)


@pytest.mark.logic
@pytest.mark.parametrize(
    "err",
    [
        OSError(errno.EIO, "i/o error"),
        OSError(errno.ESTALE, "stale handle"),
        PermissionError(errno.EACCES, "denied"),
        FileNotFoundError(errno.ENOENT, "missing"),
        TimeoutError("timed out"),
    ],
)
def test_storage_faults_are_classified_by_the_same_classifier(err: OSError) -> None:
    """A storage fault is transient exactly when its cause is, and only a transient one tells the caller to retry."""
    fault = storage_fault(err, Path("/store"))
    assert is_transient(fault) is is_transient(err)
    assert ("retry" in str(fault)) is is_transient(err)


@pytest.mark.logic
@pytest.mark.parametrize("call", ["open", "read"])
@pytest.mark.parametrize("code", [errno.EIO, errno.ESTALE, errno.EAGAIN, errno.EINTR, errno.EACCES, errno.ENOENT])
def test_an_array_read_failure_keeps_its_errno_through_is_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, code: int
) -> None:
    """A failed open or read of an array file is an `ArrayReadError` that `is_transient` judges by its errno."""
    ref = codec.to_wire(numpy.arange(4), array_dir=tmp_path, at="line")

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, call, fail)
    with pytest.raises(ArrayReadError) as caught:
        codec.from_wire(ref, array_dir=tmp_path)
    monkeypatch.undo()
    err = caught.value
    assert isinstance(err, ArrayIntegrityError) and isinstance(err, OSError) and err.errno == code
    assert is_transient(err) == is_transient(OSError(code, "x"))
    assert classify(err) is FaultClass.INFRASTRUCTURE


@pytest.mark.logic
def test_a_missing_array_file_is_a_permanent_read_error_and_a_mismatch_is_not_an_oserror(tmp_path: Path) -> None:
    """A missing file is `ArrayReadError` with ENOENT; bytes that fail their sha256 are integrity, not I/O."""
    ref = codec.to_wire(numpy.arange(4), array_dir=tmp_path, at="line")
    path = Path(ref["__array__"]["path"])
    data = path.read_bytes()
    path.unlink()
    with pytest.raises(ArrayReadError) as missing:
        codec.from_wire(ref, array_dir=tmp_path)
    assert missing.value.errno == errno.ENOENT and not is_transient(missing.value)
    path.write_bytes(data[:-1] + b"\x01")
    with pytest.raises(ArrayIntegrityError) as mismatch:
        codec.from_wire(ref, array_dir=tmp_path)
    assert not isinstance(mismatch.value, OSError)
