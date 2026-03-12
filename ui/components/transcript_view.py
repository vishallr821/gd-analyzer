"""Transcript view component — renders colored, scrollable conversation transcript."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as stc

from models.schemas import Utterance


def _seconds_to_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def render_transcript(
    utterances: list[Utterance],
    speaker_colors: dict[str, str],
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
        interrupt_bg = "background-color: rgba(255, 60, 60, 0.08);" if utt.is_interruption else ""
        interrupt_icon = " ⚡" if utt.is_interruption else ""

        row = f"""
        <div style="
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 8px 12px;
            margin-bottom: 2px;
            border-radius: 6px;
            {interrupt_bg}
            font-family: 'Inter', 'Segoe UI', sans-serif;
        ">
            <span style="
                background-color: {color};
                color: #000;
                padding: 2px 10px;
                border-radius: 12px;
                font-size: 0.75rem;
                font-weight: 700;
                white-space: nowrap;
                min-width: 90px;
                text-align: center;
            ">{utt.speaker_id}{interrupt_icon}</span>
            <span style="
                color: #6b7d8e;
                font-size: 0.75rem;
                white-space: nowrap;
                padding-top: 2px;
            ">{timestamp}</span>
            <span style="
                color: #d0dde8;
                font-size: 0.88rem;
                line-height: 1.5;
            ">{utt.text}</span>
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
