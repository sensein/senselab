"""The base of the refusals a user can act on."""


class Refused(Exception):  # noqa: N818 - a refusal, named for what it reports as `FormatRetired` is
    """A refusal whose message names the cause and the fix; the command line reports it as one error line."""
