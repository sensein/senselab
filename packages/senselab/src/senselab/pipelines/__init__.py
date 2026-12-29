"""The packaged pipelines: each module's `build()` returns a `Pipeline`; `packaged_pipelines` lists them."""

from collections.abc import Mapping, Sequence
from typing import Any

from senselab_core.kernel.pipeline import PipelineError
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.layers import LoadedProfile

from senselab._api.facade import PIPELINES, pipeline_sections, section_read, session

Config = LoadedProfile | RunConfig | None
"""What a packaged pipeline is built with: a run config, or None for the session's."""


def run_config_section(
    config: Config, name: str, required: Sequence[str], settings: Sequence[str]
) -> Mapping[str, Any]:
    """Return `pipelines.<name>` of the run config `config`, or of the session's (`senselab.use`) when it is None.

    It is a mapping that holds every key of `required` and only `settings`. With nothing `required` the section may be
    missing: the mapping is then empty.

    Raises:
        PipelineError: `config` is no run config, the section is missing or no mapping, it lacks a required key, or it
            has a key outside `settings`.
    """
    section_read(name)
    given = session().config if config is None else config
    if isinstance(given, LoadedProfile):
        if given.kind != "run":
            raise PipelineError(f"{name} reads a run config, not a {given.kind} profile")
        given = RunConfig(settings={PIPELINES: given.document.get(PIPELINES) or {}})
    found = pipeline_sections(given).get(name)
    if found is None:
        if required:
            raise PipelineError(f"{name} reads a run config giving {PIPELINES}.{name}.{' and '.join(required)}")
        return {}
    if not isinstance(found, Mapping):
        raise PipelineError(f"{PIPELINES}.{name} of the run config is a mapping with {list(required or settings)}")
    unknown, missing = sorted(set(found) - set(settings)), [k for k in required if k not in found]
    if unknown or missing:
        raise PipelineError(
            f"{PIPELINES}.{name} of the run config lacks {missing} or has unknown {unknown}; "
            f"its keys are {list(settings)}"
        )
    return found
