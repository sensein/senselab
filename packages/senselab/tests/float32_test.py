"""`exact_float32`: torch work that runs without TF32 whatever the process holds, then leaves it as it was."""

import pytest

torch = pytest.importorskip("torch")

from senselab.float32 import exact_float32  # noqa: E402 - after the torch skip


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
    with exact_float32():
        assert _flags() == (False, False, "highest")
    assert _flags() == before


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_the_process_is_restored_when_the_block_raises() -> None:
    """An error in the block does not leave TF32 off."""
    with pytest.raises(RuntimeError, match="boom"), exact_float32():
        raise RuntimeError("boom")
    assert _flags() == (True, True, "high")


@pytest.mark.logic
@pytest.mark.usefixtures("tf32_on")
def test_blocks_nest() -> None:
    """A block inside a block restores to the outer block's state, not to the process's."""
    with exact_float32():
        with exact_float32():
            assert _flags() == (False, False, "highest")
        assert _flags() == (False, False, "highest")
    assert _flags() == (True, True, "high")
