"""The closed vocabularies of a scene description, its prompts, the JSON schema of a reply and the reply's validation.

Imports are stdlib, so the worker envs and the host read one copy.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

LAYOUTS = ("gallery", "speaker_view", "screen_share", "single", "other")
DISTRACTIONS = ("pets", "children", "tv_screen", "phone_use", "eating", "moving_background", "noise_source_visible")
NO_DISTRACTION = "none"
"""The reply's word for a tile with no distraction; it is no column."""
TILE_CHOICES: Mapping[str, tuple[str, ...]] = {
    "setting": ("home", "office", "clinic", "vehicle", "outdoors", "classroom", "other", "unknown"),
    "background_type": ("real", "virtual", "blurred", "unknown"),
    "lighting": ("good", "dim", "backlit", "uneven", "unknown"),
    "head_framing": ("centered", "partial", "off_frame"),
}
"""A tile's fields that take one value of a closed set."""
_FLAGS = ("camera_on", "other_people_present")
_TILE_KEYS = (
    "camera_on",
    "n_people_visible",
    "setting",
    "background_type",
    "lighting",
    "other_people_present",
    "distractions",
    "head_framing",
)
"""A tile's keys in the prompt's order, in which a constrained model has to write them."""
_KEYS = frozenset({"layout", "n_tiles", "tiles", "notes"})
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)
_N_TILES = re.compile(r'"n_tiles"\s*:\s*"?(-?\d+)(?:\.0+)?"?\s*(?=[,}]|$)')
_SEPARATORS = re.compile(r"[\s\-]+")


class InvalidReply(ValueError):
    """A reply that is not a scene description; the message says where."""


class Limits(NamedTuple):
    """The most a reply may hold: participant tiles, and characters of its remark."""

    max_tiles: int
    max_notes_chars: int


def limits_of(params: Mapping[str, Any]) -> Limits:
    """Return the limits in the task's `params`."""
    return Limits(int(params["max_tiles"]), int(params["max_notes_chars"]))


class CutOff(InvalidReply):
    """A reply that ended at the token limit; what it lacks is not in its text."""


class Contradiction(InvalidReply):
    """A reply at odds with itself: only the frame could tell which part is right, so its text cannot be corrected."""


def describe_prompt(template: Mapping[str, Any]) -> str:
    """Return the prompt sent with a frame: `template["describe"]` with its `{schema}`."""
    return str(template["describe"]).replace("{schema}", str(template["schema_text"]))


def repair_prompt(template: Mapping[str, Any], text: str, error: str) -> str:
    """Return the prompt that asks for the invalid reply `text` corrected: `template["repair"]` filled in.

    `text` and `error` are cut to `template["repair_max_chars"]` characters.
    """
    limit = int(template["repair_max_chars"])
    values = {"{schema}": str(template["schema_text"]), "{error}": error[:limit], "{text}": text[:limit]}
    return re.sub(r"\{(?:schema|error|text)\}", lambda m: values[m.group()], str(template["repair"]))


def schema(limits: Limits) -> dict[str, Any]:
    """Return the JSON schema a reply is constrained to; `parse` checks the counts, whose range grammars skip."""
    distractions = {"type": "string", "enum": [*DISTRACTIONS, NO_DISTRACTION]}
    fields: dict[str, Any] = {
        **{name: {"type": "boolean"} for name in _FLAGS},
        "n_people_visible": {"type": "integer"},
        **{name: {"type": "string", "enum": list(values)} for name, values in TILE_CHOICES.items()},
        "distractions": {"type": "array", "items": distractions, "maxItems": len(DISTRACTIONS)},
    }
    tile = {name: fields[name] for name in _TILE_KEYS}
    return _object(
        {
            "layout": {"type": "string", "enum": list(LAYOUTS)},
            "n_tiles": {"type": "integer"},
            "tiles": {"type": "array", "items": _object(tile), "maxItems": limits.max_tiles},
            "notes": {"type": "string", "maxLength": limits.max_notes_chars},
        }
    )


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _keys(value: object, known: frozenset[str], optional: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise InvalidReply(f"{where}: not an object")
    unknown, missing = sorted(value.keys() - known), sorted(known - optional - value.keys())
    if unknown or missing:
        raise InvalidReply(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return value


def _choice(value: object, values: Sequence[str], where: str) -> str:
    """Return the one of `values` that `value` names after case, space and hyphen folding."""
    found = _SEPARATORS.sub("_", value.strip().lower()) if isinstance(value, str) else None
    if found is None or found not in values:
        raise InvalidReply(f"{where}: {value!r} is not one of {list(values)}")
    return found


def _count(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidReply(f"{where}: {value!r} is not an integer of at least 0")
    return value


def _flag(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidReply(f"{where}: {value!r} is not true or false")
    return value


def _tile(value: object, where: str) -> dict[str, Any]:
    tile = _keys(value, frozenset(_TILE_KEYS), frozenset(), where)
    listed = tile["distractions"]
    if not isinstance(listed, list):
        raise InvalidReply(f"{where}.distractions: not a list")
    named = {_choice(d, (*DISTRACTIONS, NO_DISTRACTION), f"{where}.distractions") for d in listed}
    return {
        **{name: _flag(tile[name], f"{where}.{name}") for name in _FLAGS},
        "n_people_visible": _count(tile["n_people_visible"], f"{where}.n_people_visible"),
        **{name: _choice(tile[name], values, f"{where}.{name}") for name, values in TILE_CHOICES.items()},
        "distractions": tuple(d for d in DISTRACTIONS if d in named),
    }


def _check_tiles(value: object) -> None:
    """Refuse a decoded reply that lists more tiles than it counts, whatever else is wrong with it.

    A count written as text or with a decimal point is read here as in `_check_broken`; `parse` refuses it afterwards.
    """
    if not isinstance(value, dict):
        return
    listed, counted = value.get("tiles"), _N_TILES.match(f'"n_tiles": {json.dumps(value.get("n_tiles"))}')
    if isinstance(listed, list) and counted:
        _refuse_over(len(listed), int(counted[1]))


def _check_broken(body: str) -> None:
    """Refuse a reply that is no JSON when its text shows more tiles than it counts.

    A tile is seen by its keys; inside a JSON text their quotes are escaped, so a remark that names them is no tile.
    """
    counted = _N_TILES.search(body)
    if counted:
        _refuse_over(max(len(re.findall(rf'"{key}"\s*:', body)) for key in _TILE_KEYS), int(counted[1]))


def _refuse_over(listed: int, counted: int) -> None:
    if listed > counted:
        raise Contradiction(f"tiles: {listed} listed, n_tiles is {counted}")


def parse(text: str, limits: Limits) -> dict[str, Any]:
    """Return the description in a reply: `layout`, `n_tiles`, `tiles` (the main one first) and `notes`.

    The reply is one JSON object, alone or inside a code fence or other text. Words of the closed sets are matched
    after case, space and hyphen folding; `notes` is None when it is left out, null or blank. Nothing else is coerced
    or filled in.

    Raises:
        InvalidReply: naming the first field that is not as `schema` states it.
        Contradiction: if it lists more tiles than its `n_tiles`, whatever else is wrong with it.
    """
    body = _FENCE.sub("", text)
    first, last = body.find("{"), body.rfind("}")
    if not 0 <= first < last:
        _check_broken(body)
        raise InvalidReply("no JSON object in the reply")
    try:
        value = json.loads(body[first : last + 1])
    except ValueError as error:
        _check_broken(body)
        raise InvalidReply(f"not JSON: {error}") from error
    _check_tiles(value)
    found = _keys(value, _KEYS, frozenset({"notes"}), "reply")
    if not isinstance(found["tiles"], list):
        raise InvalidReply("tiles: not a list")
    if len(found["tiles"]) > limits.max_tiles:
        raise InvalidReply(f"tiles: {len(found['tiles'])}, at most {limits.max_tiles}")
    notes = found.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise InvalidReply(f"notes: {notes!r} is not text")
    if notes is not None and len(notes) > limits.max_notes_chars:
        raise InvalidReply(f"notes: {len(notes)} characters, at most {limits.max_notes_chars}")
    layout, n_tiles = _choice(found["layout"], LAYOUTS, "layout"), _count(found["n_tiles"], "n_tiles")
    tiles = [_tile(tile, f"tiles[{i}]") for i, tile in enumerate(found["tiles"])]
    return {
        "layout": layout,
        "n_tiles": n_tiles,
        "tiles": tiles,
        "notes": notes if notes and notes.strip() else None,
    }


SCENE_COLUMNS = (
    "n_tiles",
    "n_camera_on",
    "n_people_visible",
    "other_people_present",
    *(f"layout.{value}" for value in LAYOUTS),
    *(f"distraction.{value}" for value in DISTRACTIONS),
)
"""The value columns of a frame: counts over its tiles, then flags (1 or 0), a layout's and any tile's."""
TILE_COLUMNS = (
    "camera_on",
    "n_people_visible",
    "other_people_present",
    *(f"{name}.{value}" for name, values in TILE_CHOICES.items() for value in values),
    *(f"distraction.{value}" for value in DISTRACTIONS),
)
"""The value columns of a tile: the count of people, and flags (1 or 0)."""


def scene_row(found: Mapping[str, Any]) -> list[float]:
    """Return the values of `SCENE_COLUMNS` for a description of `parse`."""
    tiles = found["tiles"]
    return [
        float(found["n_tiles"]),
        float(sum(t["camera_on"] for t in tiles)),
        float(sum(t["n_people_visible"] for t in tiles)),
        float(any(t["other_people_present"] for t in tiles)),
        *(float(found["layout"] == value) for value in LAYOUTS),
        *(float(any(value in t["distractions"] for t in tiles)) for value in DISTRACTIONS),
    ]


def tile_row(tile: Mapping[str, Any]) -> list[float]:
    """Return the values of `TILE_COLUMNS` for one tile of a description."""
    return [
        float(tile["camera_on"]),
        float(tile["n_people_visible"]),
        float(tile["other_people_present"]),
        *(float(tile[name] == value) for name, values in TILE_CHOICES.items() for value in values),
        *(float(value in tile["distractions"]) for value in DISTRACTIONS),
    ]
