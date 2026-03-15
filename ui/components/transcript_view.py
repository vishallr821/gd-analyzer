"""Transcript view component — renders colored, scrollable conversation transcript."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as stc

from models.schemas import Utterance, SpeakerStats


def _seconds_to_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


SPEAKER_BADGE_COLORS = {
    "Speaker_A": "#00c864",   # green
    "Speaker_B": "#ff8c00",   # orange
    "Speaker_C": "#c800c8",   # purple
    "Speaker_D": "#00b4ff",   # blue
}

def render_transcript(
    utterances: list[Utterance],
    speaker_stats: dict[str, SpeakerStats] = {},
    speaker_colors: dict[str, str] = SPEAKER_BADGE_COLORS,
) -> None:
    """Render the transcript as a scrollable, color-coded conversation.

    Each utterance is displayed as a row with:
    - A colored speaker pill
    - Timestamp
    - Text content
    - ⚡ icon + faint red background for interruptions

    Args:
        utterances: Ordered list of utterances to display.
        speaker_colors: Mapping of speaker_id → hex color.
    """
    if not utterances:
        st.caption("🎙️ Waiting for speech…")
        return

    # Build HTML for the transcript
    rows_html: list[str] = []
    for utt in utterances:
        color = speaker_colors.get(utt.speaker_id, "#888888")
        timestamp = _seconds_to_timestamp(utt.start_time)
        
        # Use label from stats if available (e.g. Face_0), fallback to speaker_id
        display_label = utt.speaker_id
        if utt.speaker_id in speaker_stats:
            stat = speaker_stats[utt.speaker_id]
            if getattr(stat, "label", None):
                display_label = stat.label

        badge_html = f"""
        <span style="
            display:inline-block;
            background:{color};
            color:white;
            font-size:11px;
            font-weight:600;
            padding:2px 10px;
            border-radius:12px;
            margin-right:8px;
            letter-spacing:0.5px;
        ">{display_label}</span>
        """

        row = f"""
        <div style="
            display:flex;
            align-items:flex-start;
            padding:8px 12px;
            margin-bottom:6px;
            background:rgba(0,0,0,0.03);
            border-radius:8px;
            border-left:3px solid {color};
        ">
            <div style="min-width:110px;">{badge_html}</div>
            <div style="flex:1;">
                <span style="font-size:13px;color:#e2e8f0;">{utt.text}</span>
                <span style="font-size:11px;color:#64748b;margin-left:8px;">
                    {utt.start_time:.1f}s
                </span>
            </div>
        </div>
        """
        rows_html.append(row)

    transcript_html = f"""
    <div id="transcript-container" style="
        max-height: 400px;
        overflow-y: auto;
        padding: 8px;
        background-color: rgba(13, 19, 24, 0.6);
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.06);
    ">
        {"".join(rows_html)}
    </div>
    <script>
        var container = document.getElementById('transcript-container');
        if (container) {{
            container.scrollTop = container.scrollHeight;
        }}
    </script>
    """

    st.markdown("#### 💬 Live Transcript", unsafe_allow_html=True)
    stc.html(transcript_html, height=450, scrolling=False)
