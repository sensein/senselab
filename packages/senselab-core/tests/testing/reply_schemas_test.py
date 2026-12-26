"""The keys of a reply as its schema orders them and as its prompt shows them."""

import pytest
from senselab_core.testing.reply_schemas import schema_keys, shown_keys

pytestmark = pytest.mark.logic


def _object(**properties: object) -> dict[str, object]:
    return {"type": "object", "properties": properties}


def test_the_keys_of_nested_objects_follow_the_key_that_holds_them() -> None:
    """A list's items and an object's value are read in place, as an example of the reply shows them."""
    text = {"type": "string"}
    schema = _object(kind=text, rows={"type": "array", "items": _object(b=text, a=text)}, note=text)
    assert schema_keys(schema) == ["kind", "rows", "b", "a", "note"]
    assert schema_keys({"type": "array", "items": schema}) == schema_keys(schema)
    assert shown_keys('{"kind": "x" | "y", "rows": [{"b" : "a", "a": "b"}], "note": "z"}') == schema_keys(schema)


def test_another_order_is_another_list() -> None:
    """Two schemas of the same keys in two orders are told apart."""
    assert schema_keys(_object(a={}, b={})) != schema_keys(_object(b={}, a={}))
