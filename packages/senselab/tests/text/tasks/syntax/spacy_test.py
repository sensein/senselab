"""The `spacy` backend of `text.syntax`: its labels read as Universal Dependencies, and its length limit."""

from types import SimpleNamespace
from typing import Any

import pytest
from senselab.text.tasks.syntax import spacy as worker
from senselab.text.tasks.syntax import spacy_backend, stanza_backend  # noqa: F401 - declares the backends
from senselab.text.tasks.syntax.measures import measure
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import wire_form
from senselab_worker.faults import ContentFault


class _Document(list[Any]):
    """Tokens and sentences as spaCy's parse gives them."""

    @property
    def sents(self) -> list[list[Any]]:
        return [[t for t in self if t.sentence == index] for index in sorted({t.sentence for t in self})]


def _parsed(*tokens: tuple[str, str, str, int]) -> worker.SpacyParser:
    """Return a parser whose pipeline gives `tokens` of one sentence: text, tag, spaCy's label and head."""
    document = _Document(
        SimpleNamespace(
            i=i, text=text, pos_=pos, dep_=dep, sentence=0, is_space=pos == "SPACE", head=SimpleNamespace(i=head)
        )
        for i, (text, pos, dep, head) in enumerate(tokens)
    )
    parser = worker.SpacyParser.__new__(worker.SpacyParser)
    parser._nlp = lambda text: document
    return parser


@pytest.mark.logic
def test_spacy_labels_are_read_as_universal_dependencies() -> None:
    """A relative clause, a passive subject and a verbal `pcomp` take their names; others are kept."""
    assert worker.ud_label("relcl", "VERB") == "acl:relcl"
    assert worker.ud_label("nsubjpass", "NOUN") == "nsubj:pass"
    assert worker.ud_label("csubjpass", "VERB") == "csubj:pass"
    assert worker.ud_label("ROOT", "VERB") == "root"
    assert worker.ud_label("pcomp", "VERB") == "advcl" and worker.ud_label("pcomp", "NOUN") == "pcomp"
    assert worker.ud_label("advcl", "VERB") == "advcl"


@pytest.mark.logic
def test_whitespace_is_no_token_and_there_is_counts_as_having_a_subject() -> None:
    """`SPACE` tokens are dropped, and a conjoined `there is` is a clause through its expletive."""
    parser = _parsed(
        ("There", "PRON", "expl", 1),
        ("is", "VERB", "ROOT", 1),
        ("  ", "SPACE", "dep", 1),
        ("and", "CCONJ", "cc", 1),
        ("there", "PRON", "expl", 5),
        ("is", "AUX", "conj", 1),
    )
    tokens = parser.parse("There is  and there is")
    assert [t.text for t in tokens] == ["There", "is", "and", "there", "is"]
    assert tokens[-1].has_subject and measure(tokens)["clauses"] == 2


@pytest.mark.logic
def test_a_text_over_the_limit_is_a_fault_of_its_item_and_the_others_are_measured() -> None:
    """Nothing is cut: the long item fails, naming both lengths, and the next one has its row."""
    long = "a " * (worker.MAX_CHARACTERS // 2) + "a"
    items = [{"id": str(i), "inputs": {"text": wire_form(PlainText(content=c))}} for i, c in enumerate((long, "Yes."))]
    first, second = worker.handle(worker.load({"stub": True}), items, {"language": "en"})
    assert isinstance(first["error"], ContentFault)
    assert str(len(long)) in str(first["error"]) and str(worker.MAX_CHARACTERS) in str(first["error"])
    assert "outputs" in second


@pytest.mark.logic
def test_load_takes_a_stub_or_a_url_pinned_by_its_sha256() -> None:
    """A hub commit, unknown keys and an empty init are refused."""
    hub = {"model": {"source": "hf", "id": "o/m", "identity": "0" * 40}, "dtype": "float32"}
    for init in (hub, {"stub": True, "bogus": 1}, {}):
        with pytest.raises(ValueError):
            worker.load(init)


@pytest.mark.contract
def test_spacy_is_the_first_backend_in_an_isolated_cpu_env_without_torch() -> None:
    """It is declared before `stanza`, runs on the CPU only, and has its worker and the shared modules placed."""
    backend = REGISTRY.backends("text.syntax")[0]
    assert backend.name == "spacy" and backend.env.kind == "isolated" and backend.env.name == "spacy"
    assert backend.devices == ("cpu",) and backend.worker in backend.worker_sources
    assert "senselab.text.tasks.syntax.common" in backend.worker_sources
