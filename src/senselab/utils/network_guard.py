"""Usage reports off by default, and opt-in network blocking for workers: ``SENSELAB_BLOCK_NETWORK=1``.

:data:`NO_USAGE_REPORTS_ENV` is set in every worker's environment by :func:`apply_network_guard` and in the user's
process by :func:`disable_usage_reports`. It leaves downloads working.

When ``SENSELAB_BLOCK_NETWORK`` is set in the parent, :func:`apply_network_guard` (called by
:func:`senselab.utils.subprocess_venv._clean_subprocess_env` and
:func:`senselab.utils.dependencies.hf_subprocess_env`) adds two things to a worker's environment:

* :data:`OFFLINE_ENV` — Hugging Face / transformers / datasets offline mode and telemetry,
  OpenTelemetry and pyannote metrics switched off;
* ``PYTHONPATH`` prefixed with :data:`GUARD_DIR`, whose ``sitecustomize.py`` the interpreter imports
  at startup, before ``-c`` code or any module. It refuses ``connect``/``connect_ex``/``sendto`` to a
  non-loopback address and name lookups of non-loopback hosts; ``AF_UNIX`` and loopback stay open.

The guard covers Python-level sockets. Native code that opens its own sockets (C libraries with
their own resolver) is not intercepted; the offline variables are what keep the Hugging Face stack
from trying. :func:`install_network_guard` installs the same guard in the current process.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Optional

BLOCK_NETWORK_ENV = "SENSELAB_BLOCK_NETWORK"
"""The opt-in variable; any of ``1``, ``true``, ``yes``, ``on`` (case-insensitive) enables blocking."""

GUARD_DIR = Path(__file__).parent / "data" / "network_guard"
"""Directory holding the worker-side ``sitecustomize.py``."""

NO_USAGE_REPORTS_ENV: Dict[str, str] = {
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYANNOTE_METRICS_ENABLED": "false",
    "VLLM_NO_USAGE_STATS": "1",
    "DISABLE_SAFETENSORS_CONVERSION": "true",
}
"""Variables that turn off the usage reports of the libraries senselab runs."""

OFFLINE_ENV: Dict[str, str] = {
    **NO_USAGE_REPORTS_ENV,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "OTEL_SDK_DISABLED": "true",
    "OTEL_TRACES_EXPORTER": "none",
    "OTEL_METRICS_EXPORTER": "none",
    "OTEL_LOGS_EXPORTER": "none",
    "WANDB_MODE": "disabled",
    "GRADIO_ANALYTICS_ENABLED": "False",
    "MODELSCOPE_OFFLINE": "1",
}
"""Variables set in a blocked worker's environment."""

_TRUE = ("1", "true", "yes", "on")


def network_blocked(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``SENSELAB_BLOCK_NETWORK`` is set to a true value.

    Args:
        env: Environment to read; ``os.environ`` when omitted.

    Returns:
        True when blocking is requested.
    """
    value = (os.environ if env is None else env).get(BLOCK_NETWORK_ENV, "")
    return value.strip().lower() in _TRUE


def disable_usage_reports() -> None:
    """Turn usage reports off in the current process, including in libraries that are already imported.

    A variable the user has set keeps its value. The exception is ``PYANNOTE_METRICS_ENABLED`` once pyannote's
    telemetry module is loaded, because that module sets it too. To keep pyannote's reports, set the variable to
    ``true`` and import senselab before pyannote.
    """
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None and "HF_HUB_DISABLE_TELEMETRY" not in os.environ:
        setattr(hub, "HF_HUB_DISABLE_TELEMETRY", True)
    if "pyannote.audio.telemetry.metrics" in sys.modules:
        os.environ.pop("PYANNOTE_METRICS_ENABLED", None)
    for name, value in NO_USAGE_REPORTS_ENV.items():
        os.environ.setdefault(name, value)
    stop_pyannote_exporter()


def stop_pyannote_exporter() -> None:
    """Stop the exporter that pyannote starts when it is imported; call this after each import of ``pyannote.audio``.

    Data not sent yet is dropped. Nothing happens when ``PYANNOTE_METRICS_ENABLED`` is ``true``. Once stopped, the
    exporter stays stopped: ``set_telemetry_metrics(True)`` does not start it again.
    """
    telemetry = sys.modules.get("pyannote.audio.telemetry.metrics")
    if telemetry is None or telemetry.is_metrics_enabled() or getattr(telemetry, "senselab_stopped", False):
        return
    setattr(telemetry, "senselab_stopped", True)
    telemetry.exporter.shutdown()  # first, because the provider's shutdown exports once more
    telemetry.provider.shutdown()


def apply_network_guard(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Turn usage reports off in a worker environment and, when blocking is on, block its network.

    :data:`NO_USAGE_REPORTS_ENV` always overwrites existing values. Blocking is on when either ``env`` or this
    process's environment requests it; then :data:`OFFLINE_ENV` overwrites existing values too and :data:`GUARD_DIR`
    is prepended to ``PYTHONPATH`` once.

    Args:
        env: The worker's environment, modified in place.

    Returns:
        ``env``.
    """
    env.update(NO_USAGE_REPORTS_ENV)
    if not (network_blocked(env) or network_blocked()):
        return env
    env[BLOCK_NETWORK_ENV] = "1"
    env.update(OFFLINE_ENV)
    guard = str(GUARD_DIR)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if guard not in parts:
        env["PYTHONPATH"] = os.pathsep.join([guard, *parts])
    return env


def install_network_guard() -> None:
    """Install the worker guard in the current process (sets ``SENSELAB_BLOCK_NETWORK=1`` first).

    Idempotent. Also sets :data:`OFFLINE_ENV` in ``os.environ``; libraries that read those at import
    time must be imported after this call to see them.
    """
    import socket

    os.environ[BLOCK_NETWORK_ENV] = "1"
    os.environ.update(OFFLINE_ENV)
    if getattr(socket, "senselab_network_guard", False):
        return
    spec = importlib.util.spec_from_file_location("_senselab_network_guard", GUARD_DIR / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
