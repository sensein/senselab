"""Which profile categories a backend of `text.pii_spans` does not look for; imports nothing."""

from collections.abc import Collection, Sequence

CATEGORIES = ("PERSON", "LOCATION", "DATE_TIME", "CONTACT", "ID", "ORGANIZATION", "CONDITION", "OTHER")
"""The categories of the packaged profile: those a backend with fixed categories can name."""
NOT_LOOKED_FOR = "_not_looked_for"
"""The end of the name of the count, in an item's note, of a category of the profile that was not looked for."""


def not_looked_for(names: Sequence[str], covered: Collection[str], backend: str) -> dict[str, int]:
    """Return the counts that note the categories of `names` which `backend`, finding `covered`, does not look for.

    Raises:
        ValueError: `names` holds a category outside `CATEGORIES`, or none that `backend` looks for.
    """
    unknown = [name for name in names if name not in CATEGORIES]
    if unknown:
        raise ValueError(
            f"{backend} cannot find the categories {unknown}: it finds only {sorted(covered)}. "
            "Use a backend that reads the profile, such as `transformers`, or a profile with these names."
        )
    if not set(names) & set(covered):
        raise ValueError(f"{backend} finds none of the categories {list(names)}: it finds only {sorted(covered)}.")
    return {f"{name}{NOT_LOOKED_FOR}": 1 for name in names if name not in covered}
