"""The samples of a sound as a store entry holds them: a FLAC file, with the exponent of its whole numbers.

`as_entry` puts `{"format": "flac-samples@1.0", "flac": <bytes>, "exponent": e, "frames": n}` in the place of the
`(channels, frames)` array of each sound. The rest of the sound's wire form stays, with its rate and channels beside it,
so what a reader of a part needs is known before the FLAC is opened. `flac` is a whole FLAC file; pydra keeps it as a
member of the entry, `<sha256>.bin`. A number `k` of it, of 24 bits, is the float32 sample `k / 2**23 * 2**e`.
`resolved` gives the array back.

Sound that FLAC cannot hold keeps its array: more than 8 channels, or a rate that is no whole number or that
no file states. So does every value that is no sound. The bytes depend on the FLAC library, so no identity is taken of
them.
"""

import io
from collections.abc import Callable, Mapping
from typing import Any

import numpy
import soundfile

from senselab_core.kernel.formats import readable
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import WIRE_FORMATS
from senselab_core.runtime import pcm
from senselab_core.runtime.sound_files import FLAC, MAX_RATE, flac_holds

FORMAT = "flac-samples@1.0"
"""The format of the samples of a sound held as FLAC."""
_AUDIO = next(tag for tag, kind in WIRE_FORMATS.items() if kind is Audio)
_SUBTYPE, _EMPTY_BITS = f"PCM_{pcm.LONG}", 32 - pcm.LONG


def as_entry(outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return stored `outputs` with the samples of each sound, in a list or not, as FLAC where FLAC can hold them.

    Raises:
        ValueError: the samples of a sound are not rounded (`pcm.held`).
    """
    return {port: _each(form, _encoded) for port, form in outputs.items()}


def resolved(outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return entry `outputs` with the samples of each sound as the array they were stored from.

    Raises:
        ValueError: the samples of a sound are in a form this version does not read.
    """
    return {port: _each(form, _decoded) for port, form in outputs.items()}


def _each(form: object, convert: Callable[[Mapping[str, Any]], object]) -> object:
    if isinstance(form, list):
        return [_each(f, convert) for f in form]
    if not (isinstance(form, Mapping) and readable(_AUDIO, form.get("format"))):
        return form
    group = form["groups"][Audio.GROUP]
    return {**form, "groups": {**form["groups"], Audio.GROUP: {**group, "data": convert(group)}}}


def _encoded(group: Mapping[str, Any]) -> object:
    data, rate = group["data"], group["sampling_rate"]
    if not isinstance(data, numpy.ndarray) or rate > MAX_RATE or rate != int(rate):
        return data
    if not flac_holds(int(rate), len(data)):
        return data
    exponent, encoded = pcm.fitted_exponent(data), io.BytesIO()
    with soundfile.SoundFile(encoded, "w", int(rate), len(data), _SUBTYPE, format=FLAC) as f:
        for block in pcm.blocks(data):
            whole, moved = pcm.rounded(block, pcm.LONG, exponent=exponent)
            if moved:
                raise ValueError(f"the samples of a sound to store are not rounded: one would move by {moved}")
            f.write(whole.T << _EMPTY_BITS)
    return {"format": FORMAT, "flac": encoded.getvalue(), "exponent": exponent, "frames": data.shape[1]}


def _decoded(group: Mapping[str, Any]) -> object:
    data = group["data"]
    if not isinstance(data, Mapping):
        return data
    if not readable(FORMAT, data.get("format")):
        raise ValueError(f"the samples of a stored sound are {data.get('format')!r}, which this version does not read")
    samples = numpy.empty((len(group["channels"]), data["frames"]), dtype=numpy.float32)
    with soundfile.SoundFile(io.BytesIO(data["flac"])) as f:
        for block in pcm.blocks(samples):
            block[...] = f.read(block.shape[1], dtype="float64", always_2d=True).T * 2.0 ** data["exponent"]
    return samples
