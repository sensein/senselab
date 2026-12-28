"""`audio.word_consensus` as a declared task: a call of the public function, and the generated contract."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_cases

import senselab as sl

pytestmark = pytest.mark.contract


@pytest.fixture
def laptop(tmp_path: Path) -> Iterator[None]:
    """Run on the CPU of this host, with a results root of its own."""
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path):
        yield


def test_a_call_gives_the_transcript_and_the_agreement(laptop: None) -> None:
    """The public function takes a list of transcripts and runs on this host."""
    said = [
        Transcript(segments=tuple(TranscriptNode(text=t) for t in texts)) for texts in (["we go home"], ["we go"], [])
    ]
    outputs = sl.audio.word_consensus(said).outputs
    transcript, agreement = outputs["transcript"], outputs["agreement"]
    assert isinstance(transcript, Transcript) and transcript.content == "we go home"
    assert isinstance(agreement, WordAgreement) and agreement.agreement == pytest.approx([2 / 3, 2 / 3, 1 / 3])


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("audio.word_consensus::", "audio.word_consensus/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
