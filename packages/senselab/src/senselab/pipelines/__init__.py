"""The packaged pipelines: each module's `build()` returns a `Pipeline`; `packaged_pipelines` lists them."""

from collections.abc import Mapping, Sequence
from typing import Any

from senselab_core.kernel.pipeline import PipelineError
from senselab_core.runtime.layers import LoadedProfile


def run_config_section(
    config: LoadedProfile | None, name: str, required: Sequence[str], settings: Sequence[str]
) -> Mapping[str, Any]:
    """Return `pipelines.<name>` of the run config `config`: a mapping holding every key of `required`, only `settings`.

    Raises:
        PipelineError: `config` is no run config, the section is missing or no mapping, it lacks a required key, or it
            has a key outside `settings`.
    """
    if config is None or config.kind != "run":
        raise PipelineError(f"{name} reads a run config giving pipelines.{name}.{' and '.join(required)}")
    section = config.document.get("pipelines")
    found = section.get(name) if isinstance(section, Mapping) else None
    if not isinstance(found, Mapping):
        raise PipelineError(f"pipelines.{name} of the run config is a mapping with {list(required)}")
    unknown, missing = sorted(set(found) - set(settings)), [k for k in required if k not in found]
    if unknown or missing:
        raise PipelineError(
            f"pipelines.{name} of the run config lacks {missing} or has unknown {unknown}; "
            f"its keys are {list(settings)}"
        )
    return found
