"""A spaCy pipeline from its release wheel, a file at a URL pinned by its sha256; imports no spaCy until it loads one.

The pipeline folder of the wheel is unpacked and loaded; nothing is installed, and spaCy downloads nothing.
"""

import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from senselab_worker.precision import check_precision

from senselab.url_files import staged


def load_pipeline(
    model: Mapping[str, Any],
    folder: str,
    dtype: str,
    exclude: Sequence[str] = (),
) -> Any:  # noqa: ANN401 - a spacy.Language
    """Return the pipeline in `folder` of the wheel `model["id"]` of sha256 `model["identity"]`, without `exclude`.

    Raises:
        ValueError: the URL serves another content.
        PrecisionMismatch: a weight of the pipeline is not `dtype`.
    """
    import spacy  # noqa: PLC0415 - loads when the model is built

    wheel = staged(str(model["id"]), str(model["identity"]))
    with tempfile.TemporaryDirectory(prefix="senselab-spacy-") as directory:
        with zipfile.ZipFile(wheel) as archive:
            members = [name for name in archive.namelist() if name.startswith(f"{folder}/")]
            archive.extractall(directory, members)
        pipeline = spacy.load(Path(directory) / folder, exclude=list(exclude))
    kinds = {
        str(node.get_param(name).dtype)
        for _, component in pipeline.pipeline
        if hasattr(component, "model") and hasattr(component.model, "walk")
        for node in component.model.walk()
        for name in node.param_names
        if node.has_param(name)
    }
    check_precision(kinds, dtype, str(model["id"]))
    return pipeline
