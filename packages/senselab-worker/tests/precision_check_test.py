"""The check that a built model runs in the precision its backend declares."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from senselab_worker.precision import PrecisionMismatch, check_module, check_precision, computing, forwards
from senselab_worker.serve import Loaded

pytestmark = pytest.mark.logic


class _Tensor:
    def __init__(self, dtype: str, floating: bool = True) -> None:
        self.dtype, self._floating = f"torch.{dtype}", floating

    def is_floating_point(self) -> bool:
        return self._floating


def _module(*tensors: _Tensor, config: Any = None, **named: Any) -> Any:  # noqa: ANN401 - what a torch module is read by
    listed = [*((f"layer.{i}.weight", t) for i, t in enumerate(tensors)), *named.pop("parameters", {}).items()]
    return SimpleNamespace(
        parameters=lambda: iter([t for _, t in listed]), named_parameters=lambda: iter(listed), config=config, **named
    )


def test_the_declared_precision_passes_and_another_is_a_refusal_that_says_what_to_do() -> None:
    """Dtypes are compared by name, `torch.` or not; another, a second or no dtype is refused."""
    check_precision(["torch.float32", "float32"], "float32", "m")
    for found in (["float16"], ["float32", "float16"], []):
        with pytest.raises(PrecisionMismatch, match="m was built in .* use a model whose weights load in float32"):
            check_precision(found, "float32", "m")


def test_a_module_is_read_by_its_floating_point_parameters() -> None:
    """Integer tables have no precision; every floating-point parameter has the declared dtype."""
    check_module(_module(_Tensor("bfloat16"), _Tensor("int32", floating=False)), "bfloat16", "m")
    with pytest.raises(PrecisionMismatch, match="bfloat16, float32"):
        check_module(_module(_Tensor("bfloat16"), _Tensor("float32")), "bfloat16", "m")


CONFIG = {"quantization_config": {"bits": 4}}


@pytest.mark.parametrize(
    "packed",
    [
        _module(_Tensor("bfloat16"), config=SimpleNamespace(**CONFIG)),
        _module(_Tensor("bfloat16"), config=SimpleNamespace(to_dict=lambda: {"text_config": CONFIG})),
        _module(_Tensor("bfloat16"), _Tensor("int8", floating=False)),
    ],
    ids=["config", "nested config", "int8 weights"],
)
def test_a_quantized_module_passes_only_where_its_precision_is_recorded(packed: Any) -> None:  # noqa: ANN401 - as `_module`
    """A module quantized by its config, one within it or its weights is refused unless `quantized`."""
    check_module(packed, "bfloat16", "m", quantized=True)
    with pytest.raises(PrecisionMismatch, match="m is quantized .* use its unquantized checkpoint"):
        check_module(packed, "bfloat16", "m")


def test_a_plain_module_is_refused_where_a_quantized_one_is_recorded() -> None:
    """A catalogue entry with a precision names a quantized checkpoint; a config without one quantizes nothing."""
    plain = _module(_Tensor("bfloat16"), config=SimpleNamespace(quantization_config=None, text_config={"a": 1}))
    check_module(plain, "bfloat16", "m")
    with pytest.raises(PrecisionMismatch, match="is not quantized"):
        check_module(plain, "bfloat16", "m", quantized=True)


@pytest.mark.parametrize(
    ("dtype", "attribute", "passes"),
    [
        ("float16", "_keep_in_fp32_modules", True),
        ("bfloat16", "_keep_in_fp32_modules", False),
        ("float16", "_keep_in_fp32_modules_strict", True),
        ("bfloat16", "_keep_in_fp32_modules_strict", True),
    ],
)
def test_only_the_modules_the_library_keeps_in_float32_may_be(dtype: str, attribute: str, passes: bool) -> None:
    """Float32 is accepted in the modules transformers keeps in it for that dtype, and in no other."""
    kept = {attribute: {"layer_norm"}}
    model = _module(_Tensor(dtype), parameters={"block.layer_norm.weight": _Tensor("float32")}, **kept)
    if passes:
        check_module(model, dtype, "m")
    else:
        with pytest.raises(PrecisionMismatch, match="float32"):
            check_module(model, dtype, "m")
    for name in ("block.dense.weight", "block.layer_norms.weight"):
        with pytest.raises(PrecisionMismatch, match="float32"):
            check_module(_module(_Tensor(dtype), parameters={name: _Tensor("float32")}, **kept), dtype, "m")


@pytest.fixture
def cuda_torch(monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: ANN401 - a stand-in for torch
    """Torch as `computing` and `forwards` read it, with a CUDA tensor type and one registered forward hook."""

    class Tensor:
        device, dtype = SimpleNamespace(type="cuda"), "torch.float32"

        def is_floating_point(self) -> bool:
            return True

    hooks: list[Any] = []

    def register(hook: Any) -> Any:  # noqa: ANN401 - torch's signature
        hooks.append(hook)
        return SimpleNamespace(remove=lambda: hooks.remove(hook))

    torch = SimpleNamespace(
        Tensor=Tensor,
        backends=SimpleNamespace(
            cudnn=SimpleNamespace(allow_tf32=True), cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))
        ),
        nn=SimpleNamespace(modules=SimpleNamespace(module=SimpleNamespace(register_module_forward_pre_hook=register))),
        forward=lambda: [hook(SimpleNamespace(children=lambda: iter(())), (Tensor(),)) for hook in hooks],
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


@pytest.mark.parametrize("precision", ["float32", "float32/tf32-conv", "float32/tf32"])
def test_a_cuda_forward_is_read_by_where_tf32_is_allowed(cuda_torch: Any, precision: str) -> None:  # noqa: ANN401 - as above
    """A forward computes as named while the flags stand, and otherwise in what a library turned them to."""
    with computing(precision), forwards(precision) as found:
        cuda_torch.forward()
        cuda_torch.backends.cudnn.allow_tf32, cuda_torch.backends.cuda.matmul.allow_tf32 = False, True
        cuda_torch.forward()
    assert found == {precision, "float32/tf32-matmul"}
    assert cuda_torch.backends.cudnn.allow_tf32 and not cuda_torch.backends.cuda.matmul.allow_tf32


LIBRARY_TURNS_TF32_ON = (
    "the model computed in float32/tf32, but its backend declares float32: "
    "correct the backend's `precision` for this device, or undo in its worker what the library set"
)


def test_a_refused_model_answers_nothing_more(cuda_torch: Any) -> None:  # noqa: ANN401 - as above
    """A refusal, raised, given for one item or read at a forward, answers every item of that and each later request."""

    def raises(*_: object) -> list[dict[str, Any]]:
        raise PrecisionMismatch("no")

    def one(*_: object) -> list[dict[str, Any]]:
        return [{"outputs": {}}, {"error": PrecisionMismatch("no")}]

    def turns_on(*_: object) -> list[dict[str, Any]]:
        cuda_torch.backends.cudnn.allow_tf32 = cuda_torch.backends.cuda.matmul.allow_tf32 = True
        cuda_torch.forward()
        return [{"outputs": {}}] * 2

    for handle, message in ((raises, "no"), (one, "no"), (turns_on, LIBRARY_TURNS_TF32_ON)):
        calls: list[object] = []

        def counted(*args: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - a `Handle`
            calls.append(args)
            return handle(*args)  # noqa: B023 - called in this round

        held = Loaded(lambda init: init["dtype"], counted, {"dtype": "float32"})
        for _ in range(2):
            answers = [e["error"] for e in held.answer([{}, {}], {})]
            assert [str(a) for a in answers] == [message] * 2 and all(isinstance(a, PrecisionMismatch) for a in answers)
        assert len(calls) == 1 and held.state is None and held.refused is not None
        assert held.refused.__traceback__ is None


@pytest.mark.parametrize(("device", "refuses"), [("cuda", True), ("cuda:1", True), ("cpu", False), ("mps", False)])
def test_a_change_of_the_flags_is_refused_in_any_request_on_a_gpu(cuda_torch: Any, device: str, refuses: bool) -> None:  # noqa: ANN401 - as above
    """The flags are compared after every request, not only the one whose forwards were read, on CUDA alone."""

    def handle(_state: object, _items: object, params: dict[str, Any]) -> list[dict[str, Any]]:
        if device.startswith("cuda"):
            cuda_torch.forward()
        cuda_torch.backends.cudnn.allow_tf32 = cuda_torch.backends.cuda.matmul.allow_tf32 = params["on"]
        return [{"outputs": {}}]

    held = Loaded(lambda init: init["dtype"], handle, {"dtype": "float32", "device": device})
    assert "error" not in held.answer([{}], {"on": False})[0]
    assert ("error" in held.answer([{}], {"on": True})[0]) is refuses
    assert str(held.refused) == (LIBRARY_TURNS_TF32_ON if refuses else "None")
    assert cuda_torch.backends.cudnn.allow_tf32 and not cuda_torch.backends.cuda.matmul.allow_tf32


def test_a_state_is_loaded_and_run_in_its_precision_given_the_dtype_of_its_weights(cuda_torch: Any) -> None:  # noqa: ANN401 - as above
    """`load` is given the weights' dtype; the forwards of requests are read until one ran, then no more."""
    allowed = cuda_torch.backends.cuda.matmul

    def handle(_state: object, items: list[dict[str, Any]], _params: object) -> list[dict[str, Any]]:
        reads.append(sum(len(cuda_torch.forward()) for _ in items))
        assert allowed.allow_tf32
        return [{"outputs": {}} for _ in items]

    reads: list[int] = []
    held = Loaded(lambda init: (init["dtype"], allowed.allow_tf32), handle, {"dtype": "float32/tf32"})
    assert held.state == ("float32", True)
    given: list[list[dict[str, Any]]] = [[], [{}], [{}]]
    for items in given:
        assert "error" not in str(held.answer(items, {}))
    assert reads == [0, 1, 0] and not allowed.allow_tf32


def test_a_state_that_refuses_forward_hooks_gets_none_and_is_still_held_to_tf32(cuda_torch: Any) -> None:  # noqa: ANN401 - as above
    """A model's own code may refuse to run with a hook on its modules; the flags a request leaves are still read."""
    seen: list[int] = []
    register = cuda_torch.nn.modules.module.register_module_forward_pre_hook

    def counting(hook: Any) -> Any:  # noqa: ANN401 - torch's signature
        seen.append(1)
        return register(hook)

    cuda_torch.nn.modules.module.register_module_forward_pre_hook = counting
    state = SimpleNamespace(reads_forwards=False)

    def handle(*_: object) -> list[dict[str, Any]]:
        return [{"outputs": {}}]

    held = Loaded(lambda _init: state, handle, {"dtype": "float32", "device": "cuda"})
    assert held.answer([{}], {}) == [{"outputs": {}}] and not seen

    def turns_on(*_: object) -> list[dict[str, Any]]:
        cuda_torch.backends.cudnn.allow_tf32 = cuda_torch.backends.cuda.matmul.allow_tf32 = True
        return [{"outputs": {}}]

    held = Loaded(lambda _init: state, turns_on, {"dtype": "float32", "device": "cuda"})
    assert str(held.answer([{}], {})[0]["error"]) == LIBRARY_TURNS_TF32_ON
