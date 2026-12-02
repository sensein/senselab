import json
from fileformats.application import Json
from senselab_core.vendor.pydra.compose import python


@python.define
def LoadJson(file: Json) -> dict | list:
    with open(file) as f:
        return json.load(f)
