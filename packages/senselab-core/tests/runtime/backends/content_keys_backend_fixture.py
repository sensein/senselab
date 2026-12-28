"""A host backend whose output depends on part of its input only, so different inputs can give equal outputs.

By the item's input ports: `text` gives its stem (`a~1` gives `a`) on `value`; `number` gives a one-component
embedding of it on `vector`; `both` gives its value on `x` and on `y`; `left` and `right` give `<left>|<right>`;
`vector` gives its first component as text, with `:<tag>` when a `tag` is given; `call` and `environment` give
`<call>/<environment>`; `list` (`1,2`) gives its items on `numbers` and `vectors` the first component of each,
`+`-joined; `audio` gives its identity; `value` gives `read:<value>`.
"""

from typing import Any

from senselab_core.kernel.results import Embedding


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _outputs(inputs: dict[str, Any]) -> dict[str, object]:  # noqa: PLR0911 - one return per input shape
    if "text" in inputs:
        return {"value": str(inputs["text"]).split("~")[0]}
    if "number" in inputs:
        return {"vector": Embedding(vector=[float(inputs["number"])], space="fixture")}
    if "both" in inputs:
        return {"x": inputs["both"], "y": inputs["both"]}
    if "left" in inputs:
        return {"value": f"{inputs['left']}|{inputs['right']}"}
    if "call" in inputs:
        return {"value": f"{inputs['call']}/{inputs['environment']}"}
    if "list" in inputs:
        return {"numbers": str(inputs["list"]).split(",")}
    if "vectors" in inputs:
        return {"value": "+".join(repr(float(held.vector[0])) for held in inputs["vectors"])}
    if "vector" in inputs:
        tag = f":{inputs['tag']}" if "tag" in inputs else ""
        return {"value": repr(float(inputs["vector"].vector[0])) + tag}
    if "audio" in inputs:
        return {"value": inputs["audio"].identity}
    return {"value": f"read:{inputs['value']}"}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's outputs from its inputs."""
    return [{"outputs": _outputs(item["inputs"])} for item in items]
