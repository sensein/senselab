"""A host backend whose output depends on part of its input only, so different inputs can give equal outputs.

`text` gives its stem (`a~1` gives `a`) on `value`; `number` gives a one-component embedding of it on `vector`;
`value` gives `read:<value>`; `vector` gives its first component as text.
"""

from typing import Any

from senselab_core.kernel.results import Embedding


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _outputs(port: str, value: Any) -> dict[str, object]:  # noqa: ANN401 - an input value of any port
    if port == "text":
        return {"value": str(value).split("~")[0]}
    if port == "number":
        return {"vector": Embedding(vector=[float(value)], space="fixture")}
    if port == "vector":
        return {"value": repr(float(value.vector[0]))}
    return {"value": f"read:{value}"}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's outputs from its one input."""
    return [{"outputs": _outputs(*next(iter(item["inputs"].items())))} for item in items]
