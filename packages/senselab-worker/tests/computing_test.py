"""`computing`: torch work with TF32 where a precision allows it, whatever the process holds, then as it was."""

import pytest

torch = pytest.importorskip("torch")

from senselab_worker.precision import EXACT, computing, forwards  # noqa: E402 - after the torch skip


def _flags() -> tuple[bool, bool, str]:
    return (
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
        torch.get_float32_matmul_precision(),
    )


@pytest.fixture
def tf32_on() -> object:
    """Leave the process with TF32 on, as importing speechbrain does, and put it back."""
    saved = _flags()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved[0], saved[1]
    torch.set_float32_matmul_precision(saved[2])


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_inside_the_block_tf32_is_off_and_after_it_the_process_is_as_it_was() -> None:
    """Conv and matmul TF32 are off and the matmul precision is `highest` inside; all three are restored after."""
    before = _flags()
    assert before == (True, True, "high")
    with computing(EXACT):
        assert _flags() == (False, False, "highest")
    assert _flags() == before


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_the_process_is_restored_when_the_block_raises() -> None:
    """An error in the block does not leave TF32 off."""
    with pytest.raises(RuntimeError, match="boom"), computing(EXACT):
        raise RuntimeError("boom")
    assert _flags() == (True, True, "high")


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_blocks_nest() -> None:
    """A block inside a block restores to the outer block's state, not to the process's."""
    with computing(EXACT):
        with computing(EXACT):
            assert _flags() == (False, False, "highest")
        assert _flags() == (False, False, "highest")
    assert _flags() == (True, True, "high")


@pytest.mark.logic
@pytest.mark.parametrize(
    ("precision", "flags"),
    [
        ("float32", (False, False, "highest")),
        ("float32/tf32-conv", (True, False, "highest")),
        ("float32/tf32", (True, True, "high")),
        ("bfloat16", (True, True, "high")),
        (None, (True, True, "high")),
    ],
)
@pytest.mark.usefixtures("tf32_on")
def test_a_precision_sets_where_tf32_is_allowed(precision: str | None, flags: tuple[bool, bool, str]) -> None:
    """A float32 precision allows TF32 exactly where it names it; another dtype, or none, leaves the process's flags."""
    with computing(precision):
        assert _flags() == flags
    assert _flags() == (True, True, "high")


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
