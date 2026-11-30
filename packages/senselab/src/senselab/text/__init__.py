"""Text tasks: `senselab.text.<task>` and its configured class, generated from the declarations."""

from typing import Any

from senselab._api.namespaces import generated_attribute


def __getattr__(name: str) -> Any:  # noqa: ANN401 - a generated class or function
    """Return the generated task class or function `name` of `text`."""
    return generated_attribute("text", name)
