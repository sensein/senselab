"""A model key names a loaded state by a commit or weights digest; the worker keeps no cache of states."""

import importlib.util

import pytest
from senselab_worker import serve
from senselab_worker.model_key import check_model_key

COMMIT = "a" * 40
DIGEST = "b" * 64


@pytest.mark.logic
@pytest.mark.parametrize("identity", [COMMIT, DIGEST])
def test_a_key_pinned_by_commit_or_digest_is_accepted(identity: str) -> None:
    """A key of four non-empty strings whose identity is a 40-hex commit or 64-hex digest passes."""
    check_model_key(("fake", identity, "cpu", "float32"))


@pytest.mark.logic
@pytest.mark.parametrize("identity", ["main", "v1.0", COMMIT[:-1], COMMIT.upper(), "a" * 41])
def test_key_refuses_a_ref(identity: str) -> None:
    """A model identity that is not a 40-hex commit or 64-hex digest is refused."""
    with pytest.raises(ValueError, match="never a ref"):
        check_model_key(("fake", identity, "cpu", "float32"))


@pytest.mark.logic
@pytest.mark.parametrize("key", [("fake", COMMIT, "cpu"), ("", COMMIT, "cpu", "f32"), ["fake", COMMIT, "cpu", "f32"]])
def test_key_must_be_four_strings(key: object) -> None:
    """A key is a tuple of four non-empty strings."""
    with pytest.raises(ValueError, match="model key"):
        check_model_key(key)


@pytest.mark.logic
def test_the_worker_keeps_no_model_cache() -> None:
    """A worker process loads its one state directly: no cache module, budget or cached load remains."""
    assert importlib.util.find_spec("senselab_worker.model_cache") is None
    assert [n for n in ("UNBOUNDED_BYTES", "cached_load", "ModelCache") if hasattr(serve, n)] == []
