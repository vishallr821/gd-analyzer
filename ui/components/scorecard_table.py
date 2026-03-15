"""Scorecard table component — dataframe + per-speaker expanders + summary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from models.schemas import ScorecardBatch, SpeakerStats


def _score_to_gradient(score: float) -> str:
    """Map a 1-10 score to a red→yellow→green hex color.

    Args:
        score: Value between 1.0 and 10.0.

    Returns:
        Hex color string.
    """
    # Normalize to 0-1
    t = max(0.0, min(1.0, (score - 1.0) / 9.0))
    if t < 0.5:
        # Red → Yellow
        r = 255
        g = int(255 * (t * 2))
    else:
        # Yellow → Green
        r = int(255 * (1 - (t - 0.5) * 2))
        g = 255
    return f"#{r:02x}{g:02x}30"


def _style_overall_column(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Apply gradient coloring to the Overall column.

    Args:
        df: The scorecard DataFrame.

    Returns:
        Styled DataFrame.
    """

    def color_overall(val: float) -> str:
        bg = _score_to_gradient(val)
        return f"background-color: {bg}; color: #fff; font-weight: 700;"

    return df.style.applymap(color_overall, subset=["Overall"])


def render_scorecard(
    scorecard: ScorecardBatch | None,
    colors: dict[str, str],
    speaker_stats: dict[str, SpeakerStats] = {},
) -> None:
    """Render the LLM evaluation scorecard.

    Displays:
    - A styled DataFrame with scores and behavioral tags
    - Per-speaker expanders with feedback and interruption counts
    - Session summary and topic coherence score

    Args:
        scorecard: The current merged scorecard, or None if not yet available.
        colors: Mapping of speaker_id → hex color.
    """
    st.markdown("#### 📋 Scorecard", unsafe_allow_html=True)

    if scorecard is None:
        st.info("⏳ Waiting for first LLM analysis…")
        return

    # -- Build DataFrame ---------------------------------------------------
    rows: list[dict] = []
    for spk in scorecard.speakers:
        tag_str = ", ".join(t.value for t in spk.behavioral_tags) or "—"
        
        # Use label from stats if available (e.g. Face_0), fallback to evaluate's display_name
        name = spk.display_name
        if spk.speaker_id in speaker_stats:
            stat = speaker_stats[spk.speaker_id]
            if getattr(stat, "label", None):
                name = stat.label

        rows.append({
            "Speaker": name,
            "Clarity": round(spk.scores.communication_clarity, 1),
            "Logic": round(spk.scores.logical_reasoning, 1),
            "Collab.": round(spk.scores.leadership_collaboration, 1),
            "Overall": round(spk.scores.overall, 1),
            "Role": tag_str,
        })

    if rows:
        df = pd.DataFrame(rows)
        styled = _style_overall_column(df)
        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
        )

    # -- Per-speaker feedback expanders ------------------------------------
    for spk in scorecard.speakers:
        color = colors.get(spk.speaker_id, "#888")
        
        # Use label here too
        name = spk.display_name
        if spk.speaker_id in speaker_stats:
            stat = speaker_stats[spk.speaker_id]
            if getattr(stat, "label", None):
                name = stat.label

        with st.expander(f"🗣️ {name} — Feedback"):
            st.markdown(
                f'<span style="color:{color}; font-weight:700;">'
                f"{name}</span>",
                unsafe_allow_html=True,
            )
            st.write(spk.feedback)
            col1, col2, col3 = st.columns(3)
            col1.metric("Words", spk.word_count)
            col2.metric("Interruptions", spk.interruption_count)
            col3.metric("Overall", f"{spk.scores.overall:.1f}/10")

    # -- Session summary ---------------------------------------------------
    st.markdown("---")
    st.markdown(
        f"**Session Summary:** {scorecard.session_summary}",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**Topic Coherence:** `{scorecard.topic_coherence_score:.1f}` / 10.0"
    )
    st.markdown(
        f"**Dominant Speaker:** `{scorecard.dominant_speaker_id}`"
    )
