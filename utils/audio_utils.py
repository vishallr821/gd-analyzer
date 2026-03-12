"""Audio and text utility functions for transcript processing."""

from __future__ import annotations

from difflib import SequenceMatcher


def text_similarity(a: str, b: str) -> float:
    """Compute text similarity between two strings using SequenceMatcher.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Similarity ratio in ``[0.0, 1.0]``.  1.0 means identical.
    """
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()
