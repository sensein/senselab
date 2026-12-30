"""`signal.mel_filter_bank`: mel bands of a linear spectrogram, such as `signal.spectrogram` gives with `linear`.

The backend `numpy` and its worker (`load`, `handle`) are this module. The bank itself is
`spectrogram.mel_filter_bank`; this tool only reads the bins back out of the spectrogram.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.spectrogram import EMPTY_BANDS, empty_bands_note, mel_filter_bank

WORKER_MODULE = "senselab.signal.tasks.mel_filter_bank"


class MelFilterBankParams(TaskParams):
    """Params of `signal.mel_filter_bank`: `n_mels`, and `rate`, the sampling rate the spectrogram was made at."""

    n_mels: int = Field(
        default=128,
        ge=1,
        description="Number of mel bands, below the number of bins. A band that holds no bin is zeros.",
        examples=[128],
    )
    rate: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Sampling rate of the series the spectrogram was made from, in Hz: `Intervals` carries no rate, "
        "and the mel edges are frequencies.",
        examples=[16000.0],
        json_schema_extra={"contract_probe": 16000.0},
    )


@task(
    name="signal.mel_filter_bank",
    version="1",
    kind="transform",
    input_forms={"spectrogram": "senselab.signal.tasks.forms:linear_spectrogram"},
    other_counts=EMPTY_BANDS,
)
class MelFilterBank:
    """Mel bands of a linear spectrogram, one column per band, on the spectrogram's own frame cells.

    The input is the `linear` output of `signal.spectrogram`: columns `<channel>.bin<k>`, in bin order, in one
    unit per channel. The bands are HTK mel from 0 Hz to Nyquist, unnormalized, as `signal.spectrogram` with
    `scale="mel"` makes them; `rate` is the rate the spectrogram was made at, which its rows do not carry. The
    result keeps the input's times, labels, clock and time step, with one `<channel>.mel<k>` column per band in
    the channel's unit. A band that holds no bin is zeros, counted as `empty_mel_bands`. A table without `bin`
    columns, or with bins out of order, is refused.
    """

    inputs = {"spectrogram": Intervals}
    outputs = {"mel_spectrogram": Intervals}
    Params = MelFilterBankParams


@series.host_backend("signal.mel_filter_bank", WORKER_MODULE, requirements=("numpy", "scipy"), version="1")
class Numpy:
    """The mel bank over a spectrogram in numpy and scipy."""


def _bin_groups(source: Intervals) -> list[tuple[str, list[int], str]]:
    """Return `(channel, bin column indices, unit)` per channel, in first-appearance order.

    Raises:
        ContentFault: if there are no value columns, a column is not `<channel>.bin<k>`, or a channel's bins
            are not `0, 1, 2, ...` in order.
    """
    if source.values is None or not source.value_names:
        raise ContentFault("a spectrogram without value columns has no bins to make mel bands of")
    groups: list[tuple[str, list[int], str]] = []
    by_channel: dict[str, int] = {}
    for index, name in enumerate(source.value_names):
        channel, dot, suffix = name.rpartition(".")
        if not dot or not suffix.startswith("bin") or not suffix[3:].isdigit():
            raise ContentFault(f"column {name!r} is not `<channel>.bin<k>`: not a linear spectrogram")
        if channel not in by_channel:
            by_channel[channel] = len(groups)
            groups.append((channel, [], source.value_units[index]))
        groups[by_channel[channel]][1].append(index)
        if int(suffix[3:]) != len(groups[by_channel[channel]][1]) - 1:
            raise ContentFault(f"the bins of {channel!r} are not 0, 1, 2, ... in order: {list(source.value_names)}")
    return groups


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _notes(inputs: Mapping[str, Any], params: MelFilterBankParams) -> list[dict[str, Any]]:
    """Return the note counting the empty mel bands of an item, when it has any."""
    _, indices, _ = _bin_groups(series.series_of(inputs["spectrogram"]))[0]
    if len(indices) < 2:  # noqa: PLR2004 - DC and Nyquist; `_work` refuses it
        return []
    bank = mel_filter_bank(params.rate, params.n_mels, 2 * (len(indices) - 1))
    return empty_bands_note("signal.mel_filter_bank", bank)


def _work(inputs: Mapping[str, Any], params: MelFilterBankParams) -> dict[str, Any]:
    source = series.series_of(inputs["spectrogram"])
    groups = _bin_groups(source)
    assert source.values is not None
    n_bins = len(groups[0][1])
    if n_bins < 2 or any(len(indices) != n_bins for _, indices, _ in groups):  # noqa: PLR2004 - DC and Nyquist
        raise ContentFault("a linear spectrogram needs at least 2 bins, the same number for every channel")
    bank = mel_filter_bank(params.rate, params.n_mels, 2 * (n_bins - 1))
    per_channel = [source.values[:, indices] @ bank.T for _, indices, _ in groups]
    names = tuple(f"{channel}.mel{k}" for channel, _, _ in groups for k in range(params.n_mels))
    return {
        "mel_spectrogram": Intervals(
            start_ns=source.start_ns,
            end_ns=source.end_ns,
            label=source.label,
            clock_id=source.clock_id,
            time_step_ns=source.time_step_ns,
            value_names=names,
            value_units=tuple(unit for _, _, unit in groups for _ in range(params.n_mels)),
            values=numpy.column_stack(per_channel),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"mel_spectrogram": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MelFilterBankParams, _work, _notes)
