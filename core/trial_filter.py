"""Shared predicate for deciding whether a trial counts in published denominators."""


def is_real_trial(m: dict) -> bool:
    """A trial that may enter a published denominator."""
    return (m.get("steps") or 0) > 2 and (m.get("total_tokens") or 0) > 0 \
        and not m.get("degenerated", False) and not (m.get("engine_errors") or 0)
