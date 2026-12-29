"""A host backend with list outputs, a reader of their elements and a `bool` output.

By the item's input ports: `spans` (`"a,b,a"`; `""` for none) gives on `segments` one recording per letter, its samples
the letter's and its anchor its position on one parent clock, so equal letters are equal samples at different spans,
or for `content` a content absence and for `review:<path>` an environment absence until `<path>` exists, then `z`;
`counted` gives the same with their number on `value`; `parts` (`"yes,no"`) gives its
parts on `answers`;
`recording` gives itself twice on `segments`, on its own clock; `audio` (or `clip`) gives the sum of its samples on
`value`; `fragile` fails the recording of letter `a` and gives any other's sum; `answer` gives `yes` as true, `no` as
false, `review:<path>` an environment absence until `<path>` exists, `missing` no output and anything else a content
absence on `ok`. On `value`: `title` gives `t:<title>` and fails for
`fail`; `segment` and `label` give `<label>/<sum>`; `left` and `right` give `<left>&<right>`; `values` gives them
`+`-joined, after `<label>:` when a `label` is given, and fails when one is `t:veto`; `flags` gives each flag, or
`absent:<cause>`, `+`-joined; `maybe` gives `m:<maybe>`, or for `content` and `environment` an absence of that class;
`kept` gives `k:<kept>` or `absent:<cause>`; `items` gives them `+`-joined. `some` gives on `values` `s:<some>` and a
content absence, or for classes (`content,environment`) an absence of each in that order. `noted` and `heard` give
`<noted>/<note>` and `<sum>/<note>`, the note `None` when it is left out. `step` (`<n>|<rule>`) gives a loop round's
next `<n>|<rule>` on `value` and whether it is the last on `done` (`_step`).
"""

from pathlib import Path
from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_worker.faults import ContentFault

RATE = 8000
SAMPLES = 80
NS_PER_SPAN = 10**9
COPIES = 2


def samples(letter: str) -> numpy.ndarray:
    """Return the samples of `letter`: a ramp whose slope is the letter's position in the alphabet."""
    return numpy.arange(SAMPLES, dtype=numpy.float32) * (ord(letter) - ord("a") + 1) / SAMPLES


def segment(letter: str, position: int) -> Audio:
    """Return the recording of `letter` at `position`: samples of the letter, anchored at the position's start."""
    held = Audio.from_array(samples(letter), RATE)
    return Audio(groups=held.groups, anchor=TimeAnchor(clock_id="parent", absolute_start_ns=position * NS_PER_SPAN))


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _sum(audio: Any) -> str:  # noqa: ANN401 - a recording a job read
    return repr(round(float(sum(g.data.sum() for g in audio.groups.values())), 3))


REVIEW = "review:"
"""An `answer` prefix: `review:<path>` is an environment absence (`awaiting-review`) until `<path>` exists."""
VETO = "t:veto"
"""The member of `values` it refuses: the title of `veto`."""
ABSENT_CAUSES = {"content": "no-speech", "environment": "resource-unavailable"}
"""The cause of the absence `maybe` gives for each class."""
UNREADABLE = "unreadable"
"""What `maybe`, `spans`, `right` and `about` give a content absence of this cause for."""


def _absent(value: object) -> object:
    return f"absent:{value.cause}" if isinstance(value, Absent) else value


def _absence_outputs(inputs: dict[str, Any]) -> dict[str, object] | None:
    """Return the outputs of the absence tasks' input sets (`maybe`, `some`, `kept`, `items`), None for another."""
    if "maybe" in inputs:
        held = inputs["maybe"]
        if held == UNREADABLE:
            return {"value": Absent(cause_class="content", cause=UNREADABLE)}
        cause = ABSENT_CAUSES.get(held)
        return {"value": f"m:{held}" if cause is None else Absent(cause_class=held, cause=cause)}
    if "some" in inputs:
        classes = [name for name in inputs["some"].split(",") if name in ABSENT_CAUSES]
        held = [Absent.model_validate({"cause_class": c, "cause": ABSENT_CAUSES[c]}) for c in classes]
        return {"values": held or [f"s:{inputs['some']}", Absent(cause_class="content", cause="no-speech")]}
    if "kept" in inputs:
        kept = inputs["kept"]
        return {"value": _absent(kept) if isinstance(kept, Absent) else f"k:{kept}"}
    if "items" in inputs:
        return {"value": "+".join(inputs["items"])}
    return None


def _step(step: str) -> dict[str, object]:
    """Return the round after `<n>|<rule>`, whose count reaches `L` in rule `<kind><L>`.

    `u` is done at `L`; `c` stops counting at `L` and is never done; `a` is a content absence at `L`; `w<L>:<path>` is
    done at `L` once `<path>` exists, an environment absence before.
    """
    count, rule = step.split("|", 1)
    limit, _, path = rule[1:].partition(":")
    reached = int(count) + 1 >= int(limit)
    following = min(int(count) + 1, int(limit)) if rule[0] == "c" else int(count) + 1
    done: object = reached and rule[0] == "u"
    if reached and rule[0] == "a":
        done = Absent(cause_class="content", cause="unfitted")
    if reached and rule[0] == "w":
        done = True if Path(path).exists() else Absent(cause_class="environment", cause="awaiting-review")
    return {"value": f"{following}|{rule}", "done": done}


def _outputs(inputs: dict[str, Any]) -> dict[str, object]:  # noqa: PLR0911 - one branch per input set
    if "step" in inputs:
        return _step(str(inputs["step"]))
    if "title" in inputs:
        return {"value": f"t:{inputs['title']}"}
    if "segment" in inputs:
        return {"value": f"{inputs['label']}/{_sum(inputs['segment'])}"}
    if UNREADABLE in (inputs.get("right"), inputs.get("about")):
        return {"value": Absent(cause_class="content", cause=UNREADABLE)}
    if "left" in inputs:
        return {"value": f"{inputs['left']}&{inputs['right']}"}
    if "values" in inputs:
        joined = "+".join(inputs["values"])
        return {"value": f"{inputs['label']}:{joined}" if "label" in inputs else joined}
    if "admitted" in inputs:
        return {"value": "+".join(str(_absent(v)) for v in inputs["admitted"])}
    if "flags" in inputs:
        return {"value": "+".join(str(_absent(f)) for f in inputs["flags"])}
    if "audio" in inputs or "clip" in inputs:
        return {"value": _sum(inputs["audio"] if "audio" in inputs else inputs["clip"])}
    return _gate(inputs["answer"])


def _noted_outputs(inputs: dict[str, Any]) -> dict[str, object] | None:
    """Return the outputs of the input sets with a note that may be left out (`noted`, `heard`), None for another."""
    if "noted" in inputs:
        return {"value": f"{inputs['noted']}/{inputs.get('note')}"}
    if "heard" in inputs:
        return {"value": f"{_sum(inputs['heard'])}/{inputs.get('note')}"}
    return None


def _audio_outputs(inputs: dict[str, Any]) -> dict[str, object] | None:
    """Return the outputs of the input sets that give recordings (`quiet`, `echo`, `first`), None for another."""
    if "quiet" in inputs:
        return {"segments": [segment("z", 0).model_copy(update={"anchor": inputs["quiet"].anchor})]}
    if "echo" in inputs:
        return {"audio": inputs["echo"]}
    if "first" in inputs:
        return {"audio": inputs["first"][0]}
    return None


def _list_outputs(inputs: dict[str, Any]) -> dict[str, object] | None:
    """Return the outputs of the input sets that give a list (`spans`, `counted`, `recording`), or None."""
    if "spans" in inputs:
        return {"segments": _segments(str(inputs["spans"]))}
    if "parts" in inputs:
        return {"answers": inputs["parts"].split(",")}
    if "counted" in inputs:
        found = _segments(str(inputs["counted"]))
        if inputs["counted"] == UNREADABLE:
            return {"segments": found, "value": found}
        return {"segments": found, "value": len(found) if isinstance(found, list) else 0}
    if "recording" in inputs:
        return {"segments": [inputs["recording"]] * COPIES}
    return None


def _segments(spans: str) -> object:
    """Return the recordings of `spans`, or an absence in place of the list (the module docstring)."""
    if spans == "content":
        return Absent(cause_class="content", cause=ABSENT_CAUSES["content"])
    if spans == UNREADABLE:
        return Absent(cause_class="content", cause=UNREADABLE)
    if spans.startswith(REVIEW):
        if not Path(spans.removeprefix(REVIEW)).exists():
            return Absent(cause_class="environment", cause="awaiting-review")
        spans = "z"
    return [segment(letter, i) for i, letter in enumerate(filter(None, spans.split(",")))]


def _gate(answer: object) -> dict[str, object]:
    """Return the outputs of `answer` (`gate`): `ok`, or none for `missing`."""
    if answer == "missing":
        return {}
    if str(answer).startswith(REVIEW):
        reviewed = Path(str(answer).removeprefix(REVIEW)).exists()
        return {"ok": True if reviewed else Absent(cause_class="environment", cause="awaiting-review")}
    return {"ok": answer == "yes" if answer in ("yes", "no") else Absent(cause_class="content", cause="unfitted")}


class Unhearable(ContentFault):
    """The recording of letter `a`, which `fragile` refuses."""


class Untitled(ContentFault):
    """The title `fail`, which `title` refuses."""


class Vetoed(ContentFault):
    """A `values` list holding `t:veto`, which `values` refuses."""


def _letter(audio: Audio) -> str:
    """Return the letter whose samples `audio` holds (`samples`)."""
    data = next(iter(audio.groups.values())).data
    assert data is not None
    return chr(ord("a") + round(float(data.ravel()[1]) * SAMPLES) - 1)


def _entry(inputs: dict[str, Any]) -> dict[str, Any]:
    if "fragile" in inputs and _letter(inputs["fragile"]) == "a":
        return {"error": Unhearable("the recording of letter a is not read")}
    if inputs.get("title") == "fail":
        return {"error": Untitled("the title fail is refused")}
    if VETO in inputs.get("values", ()):
        return {"error": Vetoed(f"values holding {VETO} are refused")}
    held = {"audio": inputs["fragile"]} if "fragile" in inputs else inputs
    readers = (_absence_outputs, _noted_outputs, _audio_outputs, _list_outputs, _outputs)
    return {"outputs": next(given for read in readers if (given := read(held)) is not None)}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's outputs from its inputs, or its error."""
    return [_entry(item["inputs"]) for item in items]
