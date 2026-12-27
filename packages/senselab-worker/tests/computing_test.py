"""`computing`: torch work with TF32 where a precision allows it, whatever the process holds, then as it was."""

import pytest

torch = pytest.importorskip("torch")

from senselab_worker.precision import EXACT, computing, forwards  # noqa: E402 - after the torch skip


def _flags() -> tuple[bool, bool]:
    return torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32


def _set(conv: bool, matmul: bool) -> None:
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = conv, matmul


@pytest.fixture
def tf32_on() -> object:
    """Leave the process with TF32 on, as importing speechbrain does, and put it back."""
    saved = _flags()
    _set(True, True)
    yield
    _set(*saved)


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_inside_the_block_tf32_is_off_and_after_it_the_process_is_as_it_was() -> None:
    """Conv and matmul TF32 are off inside and restored after."""
    before = _flags()
    assert before == (True, True)
    with computing(EXACT):
        assert _flags() == (False, False)
    assert _flags() == before


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_the_process_is_restored_when_the_block_raises() -> None:
    """An error in the block does not leave TF32 off."""
    with pytest.raises(RuntimeError, match="boom"), computing(EXACT):
        raise RuntimeError("boom")
    assert _flags() == (True, True)


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_blocks_nest() -> None:
    """A block inside a block restores to the outer block's state, not to the process's."""
    with computing(EXACT):
        with computing(EXACT):
            assert _flags() == (False, False)
        assert _flags() == (False, False)
    assert _flags() == (True, True)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("precision", "flags"),
    [
        ("float32", (False, False)),
        ("float32/tf32-conv", (True, False)),
        ("float32/tf32", (True, True)),
        ("bfloat16", (True, True)),
        (None, (True, True)),
    ],
)
@pytest.mark.usefixtures("tf32_on")
def test_a_precision_sets_where_tf32_is_allowed(precision: str | None, flags: tuple[bool, bool]) -> None:
    """A float32 precision allows TF32 exactly where it names it; another dtype, or none, leaves the process's flags."""
    with computing(precision):
        assert _flags() == flags
    assert _flags() == (True, True)


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_a_library_may_set_the_flags_after_a_block() -> None:
    """The flags set to off after a block, as pyannote does, leave torch settings it can read and a block can enter."""
    with computing(EXACT):
        pass
    _set(False, False)
    assert torch.get_float32_matmul_precision() == "highest"
    with computing("float32/tf32"):
        assert _flags() == (True, True)
    assert _flags() == (False, False)


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_a_block_says_what_its_flags_were_left_as() -> None:
    """A change of the flags inside a block is named on leaving it; none, or one put back, is not."""
    with computing(EXACT) as kept:
        with computing("float32/tf32"):
            pass
    with computing(EXACT) as changed:
        _set(True, False)
    with computing("float32/tf32") as off:
        _set(False, False)
    assert (kept, changed, off) == ({EXACT}, {"float32/tf32-conv"}, {EXACT})
    assert _flags() == (True, True)


@pytest.mark.logic
def test_a_forward_under_autocast_is_read_as_computing_in_another_dtype() -> None:
    """Autocast to the weights' dtype, or none, computes as named; to another dtype it does not."""
    model, given = torch.nn.Sequential(torch.nn.Linear(2, 2)), torch.zeros(1, 2)
    with forwards("float32") as plain:
        model(given)
    with forwards("float32") as cast, torch.autocast("cpu", dtype=torch.bfloat16):
        model(given)
    with forwards("bfloat16") as same, torch.autocast("cpu", dtype=torch.bfloat16):
        model(given.bfloat16())
    model(given)
    assert (plain, cast, same) == ({"float32"}, {"float32 under autocast to bfloat16"}, {"bfloat16"})
