"""DRAFT: `@sl.pipeline`, a pipeline written as a function, and its call on values like a tool's."""

import inspect
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

import senselab_core
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset as DatasetProtocol
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.pipelines import BUILD, StepValueError, Written
from senselab_core.runtime.execution.pipelines import Pipeline as CorePipeline
from senselab_core.runtime.execution.results import ResultSet

from senselab._api.call import ApiError, bound, check_inputs, checked, opened, reraise

_CORE, _SENSELAB = Path(senselab_core.__file__).parent, Path(__file__).parents[1]


def _written_by_a_user(file: str) -> bool:
    """Whether `file` holds pipelines: it is not senselab's own code, or it is one of its packaged pipelines."""
    path = Path(file)
    inside = path.is_relative_to(_CORE) or path.is_relative_to(_SENSELAB)
    return not inside or path.is_relative_to(_SENSELAB / "pipelines")


def _error(error: Exception, name: str) -> ApiError:
    """Return the `ApiError` of a mistake in pipeline `name`, with the line of the function that made it."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if _written_by_a_user(f.filename)]
    where = f"{Path(frames[-1].filename).name}, line {frames[-1].lineno}, in {frames[-1].name}: " if frames else ""
    if isinstance(error, StepValueError):
        return ApiError("step_value", f"{where}{error}", "use route(...) or each(...), or a setting of the pipeline")
    return ApiError("invalid_pipeline", f"{where}{error}", f"correct the function of the pipeline {name!r}")


class Pipeline(CorePipeline):
    """DRAFT: a pipeline written as a function (`sl.pipeline`).

    It is called as a tool is: on a file or a value, and it gives a result with each output by its name; on a dataset
    with `.map(data)`; with other settings in the call, or kept by `with_params`. Call it inside another pipeline, and
    its steps become steps of that one. `inputs` has the type of each input, and `params` the value of each setting.
    """

    def with_params(self, **settings: Any) -> Self:  # noqa: ANN401 - settings by keyword
        """Return the same pipeline with other settings: `find.with_params(model="org/model")`.

        Raises:
            ApiError: it has no such setting.
        """
        held = self.signature.parameters
        optional = [held[name].replace(default=None) for name in self.setting_names]
        bound(self.name, inspect.Signature(optional), (), settings)
        return super().with_params(**settings)

    def write(self) -> Written:
        """Run the function once and return its graph, as it is planned.

        Raises:
            ApiError: the function has a mistake; the message names the step and the line.
        """
        try:
            return super().write()
        except Exception as error:
            last = traceback.extract_tb(error.__traceback__)[-1]
            if isinstance(error, ApiError) or _written_by_a_user(last.filename):
                raise
            raise _error(error, self.name) from error

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - `Outputs` inside a pipeline, else a result
        """Run the pipeline on its inputs and return its result; settings can be given too, by keyword.

        Inside another pipeline, add its steps to that one and return its outputs.

        Raises:
            ApiError: an input is missing or wrong, or a step failed; the message names it.
        """
        given = bound(self.name, self.signature, args, kwargs).arguments
        if settings := {name: given.pop(name) for name in self.setting_names if name in given}:
            return self.with_params(**settings)(**given)
        present = {p: v for p, v in given.items() if v is not None or p not in self.optional}
        check_inputs(self.name, self.inputs, {p: v for p, v in present.items() if not isinstance(v, Absent)})
        build = BUILD.get()
        if build is not None:
            return self.add_to(build, given)
        return self._run(present)

    @checked()
    def map(self, dataset: DatasetProtocol, *, bind: Mapping[str, str] | None = None) -> ResultSet:
        """Run the pipeline on every record of the dataset and return its `ResultSet`, as a tool's `map` does.

        An input reads `bind[input]`, else the record input of its name.
        """
        from senselab._api.facade import map_over  # noqa: PLC0415 - the facade imports this module

        return map_over(self, dataset, bind)

    def _run(self, inputs: dict[str, Any]) -> Result:
        """Run the pipeline on one record that has `inputs`."""
        from senselab._api.facade import run_once  # noqa: PLC0415 - the facade imports this module

        try:
            return run_once(self, opened(self.inputs, inputs))
        except Exception as error:
            reraise(error)


def pipeline(function: Callable[..., Any]) -> Pipeline:
    """DRAFT: make a pipeline of a function (`@sl.pipeline`).

    Its positional parameters are the inputs, each with a type, and its keyword-only parameters are the settings, each
    with a default. Every tool called in it is a step. It returns its outputs by name:

        @sl.pipeline
        def voice(audio: Audio, *, model: str | None = None):
            mono = sl.signal.channels(audio, op="mean")
            return {"turns": sl.audio.diarize(mono.channels, model=model).turns}

    A tool is called as outside, in either form: `sl.audio.diarize(audio, model=model)`, or `sl.audio.Diarize(model)`
    to keep a tool with its settings, or to name its step (`.named("turns")`). `route` takes either.
    A step's output has no value while the function runs: choose on it with `sl.route`, and run a tool on each item of
    it with `sl.each`.

    Raises:
        ApiError: a parameter has no type, or a type or default that is not allowed.
    """
    try:
        return Pipeline(function)
    except PipelineError as error:
        raise _error(error, function.__name__) from None
