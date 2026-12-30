"""Shared fixtures of the senselab tests."""

import os
import sys
from collections.abc import Callable, Iterator
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import RealWorkers


@pytest.fixture
def real_worker(site_profile: Callable[..., ExecutionProfile]) -> Iterator[RealWorkers]:
    """Backend workers on their catalogue models, in the envs of `SENSELAB_TEST_PROFILE`."""
    workers = RealWorkers(site_profile())
    yield workers
    workers.close()


class _HubThatGrants:
    """The Hub's client, which lets the user have every model without being asked over the network."""

    def __init__(self, client: Any) -> None:  # noqa: ANN401 - the type is the Hub's own
        self._client = client

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - whatever the client has
        return getattr(self._client, name)

    def get(self, url: str, **options: Any) -> Any:  # noqa: ANN401 - as the client's
        if url.endswith("/auth-check"):
            return SimpleNamespace(status_code=HTTPStatus.OK)
        return self._client.get(url, **options)


@pytest.fixture(autouse=True)
def hub_not_asked_for_access(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test without real models plan a run of a model behind a sign-up, whose work a stand-in does."""
    if request.node.get_closest_marker("model") is None:
        session = huggingface_hub.get_session
        monkeypatch.setattr(huggingface_hub, "get_session", lambda: _HubThatGrants(session()))


@pytest.fixture(autouse=True)
def importable_by_pool_workers(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let pool worker processes import the test's own module and its fixtures, which a job's payload may name."""
    here = str(Path(str(request.node.fspath)).parent)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([here, *filter(None, [os.environ.get("PYTHONPATH")])]))


@pytest.fixture(autouse=True)
def default_sessions_closed() -> Iterator[None]:
    """Close the process's default pool sessions a test opened, stopping their workers."""
    yield
    warm = sys.modules.get("senselab_core.runtime.execution.warm")
    if warm is not None:
        warm.close_default_sessions()
