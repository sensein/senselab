"""The reference texts of the LibriSpeech utterances a 1.x golden uses, read from the archive's chapter transcripts."""

import importlib.util
import io
import tarfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

HELPER = Path(__file__).resolve().parents[4] / "benchmarks" / "golden_1x.py"


def _helper() -> Any:  # noqa: ANN401 - the helper as a module
    spec = importlib.util.spec_from_file_location("golden_1x", HELPER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(tmp_path: Path, files: dict[str, str]) -> Path:
    path = tmp_path / "test-clean.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.logic
def test_the_text_of_each_name_is_read_from_its_chapters_transcript_in_the_order_asked(tmp_path: Path) -> None:
    """Two chapters and an unrelated one: each name gets its own line's text, in the order of `names`."""
    archive = _archive(
        tmp_path,
        {
            "LibriSpeech/test-clean/1/2/1-2.trans.txt": "1-2-0000 ONE TWO\n1-2-0001 THREE FOUR FIVE\n",
            "LibriSpeech/test-clean/3/4/3-4.trans.txt": "3-4-0000 SIX\n",
            "LibriSpeech/test-clean/5/6/5-6.trans.txt": "5-6-0000 NOT ASKED\n",
            "LibriSpeech/test-clean/3/4/3-4-0000.flac": "audio",
        },
    )
    texts = _helper().utterance_texts(archive, ["3-4-0000", "1-2-0001", "1-2-0000"])
    assert list(texts) == ["3-4-0000", "1-2-0001", "1-2-0000"]
    assert texts == {"3-4-0000": "SIX", "1-2-0001": "THREE FOUR FIVE", "1-2-0000": "ONE TWO"}


@pytest.mark.logic
def test_a_name_with_no_transcript_in_the_archive_is_refused_naming_it(tmp_path: Path) -> None:
    """A name whose chapter is absent, or whose line is, fails rather than leaving a gap."""
    archive = _archive(tmp_path, {"LibriSpeech/test-clean/1/2/1-2.trans.txt": "1-2-0000 ONE\n"})
    with pytest.raises(ValueError, match="1-2-0009"):
        _helper().utterance_texts(archive, ["1-2-0000", "1-2-0009"])
    with pytest.raises(ValueError, match="7-8-0000"):
        _helper().utterance_texts(archive, ["7-8-0000"])
