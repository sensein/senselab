"""The `stanza` backend of `text.syntax`: its stub parser, its language check and its wire form."""

from typing import Any

import numpy
import pytest
from senselab.text.tasks.syntax import spacy_backend, stanza_backend  # noqa: F401 - declares the backends
from senselab.text.tasks.syntax import stanza as worker
from senselab.text.tasks.syntax.api import SyntaxParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")


def _run(text: str, **params: Any) -> dict[str, Any]:  # noqa: ANN401 - task params
    item = {"id": "a", "inputs": {"text": wire_form(PlainText(content=text))}}
    [result] = worker.handle(worker.load({"stub": True}), [item], {"language": "en", **params})
    if "error" in result:
        raise result["error"]
    return {port: from_wire_form(value) for port, value in result["outputs"].items()}


def _row(out: dict[str, Any]) -> dict[str, float]:
    measures = out["measures"]
    assert isinstance(measures, Intervals)
    assert measures.values is not None
    return dict(zip(measures.value_names, measures.values[0].tolist(), strict=True))


@pytest.mark.logic
def test_the_stub_measures_words_sentences_and_a_contraction() -> None:
    """`don't` is two words, punctuation is none, and one row comes back on the untimed clock."""
    row = _row(_run("I don't know. Really?"))
    assert row["words"] == 5 and row["sentences"] == 2 and row["pos_verb"] == 1 and row["pos_part"] == 1
    assert row["pos_punct"] == 2 and row["mean_words_per_sentence"] == pytest.approx(2.5)


@pytest.mark.logic
def test_a_short_text_has_no_mattr_but_says_so() -> None:
    """Fewer words than the window gives NaN for `mattr` and `mattr_too_short` 1, never a shorter window."""
    row = _row(_run("One two three.", mattr_window=10))
    assert numpy.isnan(row["mattr"]) and row["mattr_too_short"] == 1.0
    assert _row(_run("One two three four.", mattr_window=3))["mattr_too_short"] == 0.0


@pytest.mark.logic
def test_an_unsupported_language_is_refused_with_the_supported_ones() -> None:
    """No guess is made: `fr` is a content fault naming `en`, and a missing language is a value error."""
    item = {"id": "a", "inputs": {"text": wire_form(PlainText(content="Bonjour."))}}
    [result] = worker.handle(worker.load({"stub": True}), [item], {"language": "fr"})
    assert isinstance(result["error"], ContentFault) and "['en']" in str(result["error"])
    with pytest.raises(ValueError, match="language"):
        worker.handle(worker.load({"stub": True}), [item], {})


@pytest.mark.logic
def test_load_takes_a_stub_or_a_pinned_model() -> None:
    """A model named by a ref, unknown keys and an empty init are refused."""
    ref = {"model": {"source": "hf", "id": "o/m", "identity": "main"}, "dtype": "float32"}
    for init in (ref, {"stub": True, "bogus": 1}, {}):
        with pytest.raises(ValueError):
            worker.load(init)


@pytest.mark.logic
def test_the_params_declare_the_language_required_and_the_window() -> None:
    """`language` has no default; `mattr_window` is at least 2."""
    with pytest.raises(ValueError):
        SyntaxParams.model_validate({})
    assert SyntaxParams(language="en").mattr_window == 50
    with pytest.raises(ValueError, match="mattr_window"):
        SyntaxParams(language="en", mattr_window=1)


@pytest.mark.contract
def test_backend_declares_an_isolated_stanza_env() -> None:
    """One isolated backend `stanza`, with its worker and the measures module placed."""
    (backend,) = [b for b in REGISTRY.backends("text.syntax") if b.name == "stanza"]
    assert backend.env.kind == "isolated" and backend.env.name == "stanza"
    assert backend.worker in backend.worker_sources
    assert "senselab.text.tasks.syntax.measures" in backend.worker_sources


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.syntax::", "spacy::", "stanza::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
