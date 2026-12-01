"""Samples of the identity policy types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.identity import Grid, IdentityPolicy, TypeHasher

Register = Callable[..., None]


def register_identity_samples(register: Register) -> None:
    """Register samples of `Grid`, `TypeHasher` and `IdentityPolicy` with `register` (`values.register_samples`)."""
    register(
        Grid,
        lambda: [Grid(step=1e-6, relative=0.0), Grid(step=1e-9, relative=1e-6)],
        invalid_updates=[{"step": 0.0}, {"relative": -1.0}, {"step": float("inf")}],
    )
    quantised = TypeHasher(canonical="quantised", precision={"a.*": Grid(step=0.5, relative=0.0)}, ignore=("id",))
    register(
        TypeHasher,
        lambda: [TypeHasher(), quantised],
        invalid_updates=[{"canonical": "fuzzy"}, {"ignore": 5}],
    )
    register(
        IdentityPolicy,
        lambda: [IdentityPolicy(name="p", types={}), IdentityPolicy(name="q", types={"t@1": quantised})],
        invalid_updates=[{"name": ""}, {"format": "other@1.0"}],
    )
