"""Samples of the identity policy types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.identity import FrameGrid, Grid, IdentityPolicy, TypeHasher

Register = Callable[..., None]


def register_identity_samples(register: Register) -> None:
    """Register samples of `Grid`, `FrameGrid`, `TypeHasher` and `IdentityPolicy` (`values.register_samples`)."""
    register(
        Grid,
        lambda: [Grid(step=1e-6, relative=0.0), Grid(step=1e-9, relative=1e-6)],
        invalid_updates=[{"step": 0.0}, {"relative": -1.0}, {"step": float("inf")}],
    )
    register(
        FrameGrid,
        lambda: [FrameGrid(frames=1), FrameGrid(frames=3)],
        invalid_updates=[{"frames": 0}, {"frames": 1.5}, {"frames": True}],
    )
    quantised = TypeHasher(
        canonical="quantised", precision={"a.*": Grid(step=0.5, relative=0.0), "b": FrameGrid(frames=1)}
    )
    register(
        TypeHasher,
        lambda: [TypeHasher(), quantised],
        invalid_updates=[{"canonical": "fuzzy"}, {"precision": 5}],
    )
    register(
        IdentityPolicy,
        lambda: [IdentityPolicy(name="p", types={}), IdentityPolicy(name="q", types={"t@1": quantised})],
        invalid_updates=[{"name": ""}, {"format": "other@1.0"}],
    )
