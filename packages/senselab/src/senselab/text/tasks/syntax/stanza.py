"""Worker of backend `stanza` of `text.syntax`: Stanza's English parser, then the measures.

`stanza` is imported only where the model is built, in `StanzaParser`. The model is the files `FILES` of the pinned
commit of the catalogue's repository; Stanza downloads nothing. `load` takes `{"stub": True}` for the stub parser.
"""

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.text.tasks.syntax.common import State, StubParser, answer
from senselab.text.tasks.syntax.measures import ParsedToken

WORKER_MODULE = "senselab.text.tasks.syntax.stanza"
MODEL_ID: Final = "stanfordnlp/stanza-en"
PACKAGES: Final = {
    "tokenize": "combined",
    "mwt": "combined",
    "pos": "combined_charlm",
    "lemma": "combined_nocharlm",
    "depparse": "combined_charlm",
}
"""The model of each processor, as the default English package of Stanza 1.11 names them."""
_VECTORS = (("pretrain", "conll17"), ("forward_charlm", "1billion"), ("backward_charlm", "1billion"))
_USES_VECTORS = ("pos", "depparse")
"""The processors that also read the word vectors and the character language models."""
FILES: Final = tuple(f"{folder}/{package}.pt" for folder, package in (*PACKAGES.items(), *_VECTORS))
"""The files read, below `models/` of the repository."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def _resources() -> dict[str, Any]:
    """Return the part of Stanza's resource list that `FILES` needs: each model and what it reads besides."""
    uses = [{"model": folder, "package": package} for folder, package in _VECTORS]
    models = {
        folder: {package: {"dependencies": uses} if folder in _USES_VECTORS else {}}
        for folder, package in (*PACKAGES.items(), *_VECTORS)
    }
    return {"en": {"lang_name": "English", **models}}


class StanzaParser:
    """Stanza's English pipeline over the files of the pinned commit."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Fetch `FILES` at the commit `model["identity"]`, lay them out as Stanza reads them, and build it."""
        import stanza  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above

        self._directory = tempfile.TemporaryDirectory(prefix="senselab-stanza-")
        root = Path(self._directory.name)
        for name in FILES:
            found = hf_hub_download(str(model["id"]), f"models/{name}", revision=str(model["identity"]))
            link = root / "en" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(found)
        (root / "resources.json").write_text(json.dumps(_resources()), encoding="utf-8")
        self._pipeline = stanza.Pipeline(
            "en",
            dir=str(root),
            processors=dict(PACKAGES),
            package=None,
            download_method=None,
            device=device,
            verbose=False,
        )
        for processor in self._pipeline.processors.values():
            module = getattr(processor.trainer, "model", None)
            if module is not None:
                check_module(module, dtype, str(model["id"]))

    def parse(self, text: str) -> list[ParsedToken]:
        """Return the words of Stanza's parse of `text`, with their sentence; none for a blank text."""
        if not text.strip():
            return []
        found: list[ParsedToken] = []
        for index, sentence in enumerate(self._pipeline(text).sentences):
            subjects = {w.head for w in sentence.words if w.deprel.split(":")[0] in ("nsubj", "csubj")}
            found.extend(ParsedToken(w.text, w.upos, w.deprel, index, w.id in subjects) for w in sentence.words)
        return found


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True` for the stub parser; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "stanza")
    if model is None:
        return State(StubParser())
    return State(StanzaParser(model, str(init.get("device", "cpu")), str(init["dtype"])))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures"}}` per item, or its error; see `common.answer`."""
    return answer("stanza", state, items, params)
