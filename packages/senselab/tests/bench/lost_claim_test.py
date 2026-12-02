"""`benchmarks/scale/lost_claim.py`: a request outlasts the pool's notice of a lost claim, or the run is refused."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from senselab_core.runtime.execution.warm import lease_settings
from senselab_core.runtime.profiles import ExecutionProfile

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "scale" / "lost_claim.py"
SITE_LEASE = {"stale_after_s": 300, "renew_fraction": 0.33, "attribute_delay_s": 60}
"""The lease of the site profile whose step ran a 60 s request: pydra looks at a claim every 99 s."""


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lost_claim", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_request_outlasts_the_claims_renewal_interval() -> None:
    """With no hold given, a request lasts past the interval at which the pool worker and its beater see the claim."""
    profile = ExecutionProfile.load("laptop", {"lease": SITE_LEASE})
    renew = lease_settings(profile, profile.lease.attribute_delay_s).renew_interval
    assert _module().hold_seconds(profile, None) > renew


def test_a_hold_the_pool_cannot_notice_a_break_within_is_refused() -> None:
    """A request no longer than the renewal interval would end before a break is seen: the run is refused."""
    profile = ExecutionProfile.load("laptop", {"lease": SITE_LEASE})
    with pytest.raises(ValueError, match="renew"):
        _module().hold_seconds(profile, 60.0)
