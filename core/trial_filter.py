"""Shared predicate for deciding whether a trial counts in published denominators."""


def is_real_trial(m: dict) -> bool:
    """A trial that may enter a published denominator.

    Excluded, like engine errors: a trial whose context window filled
    (``context_full``). It ran and has tokens/steps, so without the flag it
    would pass every other check and the denominator would shrink silently
    as working contexts approach the server ceiling."""
    return (m.get("steps") or 0) > 2 and (m.get("total_tokens") or 0) > 0 \
        and not m.get("degenerated", False) and not (m.get("engine_errors") or 0) \
        and not m.get("context_full", False)
