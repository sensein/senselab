"""The keys of a model's structured reply, as its JSON schema orders them and as its prompt shows them.

A constrained model has to write an object's keys in the schema's order. Compare the two lists in a test of each task
that sends both: a prompt that shows another order asks the model for a reply the schema refuses.
"""

import re
from collections.abc import Mapping
from typing import Any


def schema_keys(schema: Mapping[str, Any]) -> list[str]:
    """Return the keys of the objects in `schema`, each followed by those inside its value, in the schema's order.

    Only `properties` and `items` are followed, not `$ref`, `anyOf` or `prefixItems`.
    """
    found: list[str] = schema_keys(schema["items"]) if "items" in schema else []
    for name, value in schema.get("properties", {}).items():
        found += [name, *schema_keys(value)]
    return found


def shown_keys(text: str) -> list[str]:
    """Return the keys of the JSON-like example `text`, in the order it shows them.

    Give it the example alone, not the whole prompt: every quoted word before a colon is taken for a key.
    """
    return re.findall(r'"(\w+)"\s*:', text)
