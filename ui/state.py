"""Streamlit session state manager — single source of truth for all UI state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from core.orchestrator import SessionOrchestrator


def init_session_state() -> None:
    """Initialize all session state keys if not already present.

    Must be called at the top of the Streamlit app before any component
    renders.
    """
    defaults: dict = {
        "orchestrator": None,
        "is_recording": False,
        "last_utterance_index": 0,
        "topic": "",
        "session_id": None,
        "utterances": [],
        "speaker_order": [],  # Ordered list of speaker_ids for color assignment
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_orchestrator() -> SessionOrchestrator | None:
    """Return the current orchestrator instance, or None if not started."""
    return st.session_state.get("orchestrator")


def set_orchestrator(o: SessionOrchestrator) -> None:
    """Store the orchestrator instance in session state."""
    st.session_state["orchestrator"] = o


def assign_speaker_color(speaker_id: str, palette: list[str]) -> str:
    """Get a consistent color for a speaker, assigning one if new.

    Args:
        speaker_id: The speaker identifier.
        palette: The fixed color palette list.

    Returns:
        Hex color string for this speaker.
    """
    order: list[str] = st.session_state.get("speaker_order", [])
    if speaker_id not in order:
        order.append(speaker_id)
        st.session_state["speaker_order"] = order
    idx = order.index(speaker_id)
    return palette[idx % len(palette)]


def get_speaker_colors(palette: list[str]) -> dict[str, str]:
    """Return a mapping of all known speaker_ids to their assigned colors.

    Args:
        palette: The fixed color palette list.

    Returns:
        Dict of ``{speaker_id: hex_color}``.
    """
    order: list[str] = st.session_state.get("speaker_order", [])
    return {sid: palette[i % len(palette)] for i, sid in enumerate(order)}
