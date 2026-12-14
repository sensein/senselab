"""Samples of the dataset-profile types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.dataset_profile import ArtifactRef, DatasetProfile, EntitySpec, SeriesLayout, ViewSpec
from senselab_core.kernel.signals import ChannelInfo

Register = Callable[..., None]


def register_dataset_profile_samples(register: Register) -> None:
    """Register samples of `DatasetProfile` and its parts with `register` (`values.register_samples`)."""
    channel = ChannelInfo(name="x", type="accel", units="g")
    layouts = (
        SeriesLayout(columns={"ax": channel}, rate=50.0, clock_id="device"),
        SeriesLayout(time_column="t", time_unit="ms", columns={"ax": channel}, clock_id="device"),
    )
    register(
        EntitySpec,
        lambda: [EntitySpec(source="sub", level=0), EntitySpec(source="ses", level=1)],
        invalid_updates=[{"source": ""}, {"level": -1}],
    )
    register(SeriesLayout, lambda: list(layouts), invalid_updates=[{"rate": 0.0}, {"clock_id": ""}])
    register(
        ViewSpec,
        lambda: [
            ViewSpec(suffix="audio", kind="Audio"),
            ViewSpec(suffix="motion", kind="RegularSeries", layout=layouts[0]),
        ],
        invalid_updates=[{"suffix": ""}, {"kind": ""}],
    )
    register(
        ArtifactRef,
        lambda: [ArtifactRef(uri="a.json", sha256="ab" * 32), ArtifactRef(uri="b.json", sha256="cd" * 32)],
        invalid_updates=[{"uri": ""}, {"sha256": "xyz"}],
    )
    register(
        DatasetProfile,
        lambda: [
            DatasetProfile(
                name="toy",
                entities={"participant": EntitySpec(source="sub", level=0)},
                sidecar={"age": "participant.age"},
                views={"motion": ViewSpec(suffix="motion", kind="RegularSeries", layout=layouts[1])},
                fitted={"onset": 0.25, "peak": None, "peaks": {"speech": {"band_hz": 300.0}}},
                artifacts={"peaks": ArtifactRef(uri="p.json", sha256="ab" * 32)},
            ),
            DatasetProfile(name="empty"),
        ],
        invalid_updates=[{"format": "dataset-profile@2.0"}, {"name": ""}, {"fitted": {"onset": "x"}}],
    )
