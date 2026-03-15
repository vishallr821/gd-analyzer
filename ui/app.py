"""GD Analyzer — Streamlit Dashboard.

Main entry point.  Run with:  ``streamlit run ui/app.py``
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
from datetime import datetime

import streamlit as st

from models.schemas import SessionState, Utterance

# Import UI helpers
from ui.components.camera_panel import render_camera_panel
from ui.components.combined_scorecard import render_combined_scorecard
from ui.components.scorecard_table import render_scorecard
from ui.components.talk_time_chart import render_talk_time_chart
from ui.components.transcript_view import render_transcript
from ui.state import (
    assign_speaker_color,
    get_orchestrator,
    get_speaker_colors,
    init_session_state,
    set_orchestrator,
)

# ── Constants ────────────────────────────────────────────────────────────────

SPEAKER_COLORS = [
    "#00e5ff", "#ff3c78", "#a8ff3c", "#ffb830",
    "#c77dff", "#ff6b35", "#4ecdc4",
]

# ── Page configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="GD Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Dark-theme CSS injection ────────────────────────────────────────────────

st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        background-color: #080c10;
        color: #d0dde8;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .stTextInput input {
        background-color: #0d1318;
        color: #d0dde8;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); }

    /* Status badge styling */
    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .live-badge.recording {
        background: rgba(255, 60, 120, 0.15);
        color: #ff3c78;
        border: 1px solid rgba(255, 60, 120, 0.3);
    }
    .live-badge.stopped {
        background: rgba(100, 116, 130, 0.15);
        color: #647482;
        border: 1px solid rgba(100, 116, 130, 0.2);
    }

    .pulse-dot {
        width: 8px; height: 8px;
        background-color: #ff3c78;
        border-radius: 50%;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%   { opacity: 1; transform: scale(1); }
        50%  { opacity: 0.4; transform: scale(0.8); }
        100% { opacity: 1; transform: scale(1); }
    }

    /* Speaker card */
    .speaker-card {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
        border-radius: 8px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
    }
    .speaker-dot {
        width: 10px; height: 10px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* Section headers */
    h4 { color: #8899aa !important; font-size: 0.95rem !important; letter-spacing: 0.5px; }

    /* Hide Streamlit footer and menu */
    #MainMenu, footer { visibility: hidden; }
</style>""", unsafe_allow_html=True)

# ── Initialize session state ─────────────────────────────────────────────────

init_session_state()

# ── Helper functions ─────────────────────────────────────────────────────────


def _format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as MM:SS."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m:02d}:{s:02d}"


def _render_speaker_sidebar(
    state: SessionState,
    colors: dict[str, str],
) -> None:
    """Render the left-column speaker list with talk indicators."""
    st.markdown("#### 👥 Speakers", unsafe_allow_html=True)

    if not state.speaker_stats:
        st.caption("No speakers detected yet.")
        return

    # Determine who spoke most recently
    latest_speaker = ""
    if state.utterances:
        latest_speaker = state.utterances[-1].speaker_id

    for sid, stats in state.speaker_stats.items():
        color = colors.get(sid, "#888")
        is_current = "★ " if sid == latest_speaker and state.status == "recording" else ""
        
        # Use label if available
        name = sid
        if getattr(stats, "label", None):
            name = stats.label

        words = stats.total_words
        turns = stats.turn_count
        dur = f"{stats.total_duration_seconds:.1f}s"

        st.markdown(
            f"""<div class="speaker-card">
                <div class="speaker-dot" style="background-color:{color};"></div>
                <div>
                    <div style="font-weight:600;color:{color};">{is_current}{name}</div>
                    <div style="font-size:0.75rem;color:#6b7d8e;">
                        {words} words · {turns} turns · {dur}
                    </div>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )


# ── Top bar ──────────────────────────────────────────────────────────────────

st.markdown(
    "<h2 style='margin-bottom:0;'>🎙️ GD Analyzer</h2>"
    "<p style='color:#6b7d8e;margin-top:0;'>Real-time Group Discussion Evaluation</p>",
    unsafe_allow_html=True,
)

top_col1, top_col2, top_col3, top_col4 = st.columns([4, 1.5, 1.5, 3])

with top_col1:
    topic = st.text_input(
        "Discussion Topic",
        value=st.session_state.get("topic", ""),
        placeholder="e.g. Should AI replace human teachers?",
        label_visibility="collapsed",
    )

with top_col2:
    if not st.session_state["is_recording"]:
        start_clicked = st.button("▶️ Start", type="primary", use_container_width=True)
    else:
        start_clicked = False

with top_col3:
    if st.session_state["is_recording"]:
        stop_clicked = st.button("⏹️ Stop", type="secondary", use_container_width=True)
    else:
        stop_clicked = False

with top_col4:
    if st.session_state["is_recording"]:
        orch = get_orchestrator()
        if orch is not None:
            current_state = orch.get_state()
            elapsed = 0.0
            if current_state.started_at is not None:
                elapsed = (datetime.now() - current_state.started_at).total_seconds()
            elapsed_str = _format_elapsed(elapsed)

            st.markdown(
                f"""<div class="live-badge recording">
                    <div class="pulse-dot"></div>
                    🔴 LIVE — {elapsed_str} — Batch #{current_state.batch_count}
                </div>""",
                unsafe_allow_html=True,
            )
    elif st.session_state.get("session_id"):
        st.markdown(
            '<div class="live-badge stopped">⏹ Session ended</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── Button logic ─────────────────────────────────────────────────────────────

if start_clicked:
    if not topic.strip():
        st.warning("Please enter a discussion topic before starting.")
        st.stop()

    st.session_state["topic"] = topic.strip()

    # Lazy import to avoid loading heavy deps at UI startup
    from core.orchestrator import SessionOrchestrator
    from models.schemas import Settings

    try:
        settings = Settings()
    except Exception as exc:
        st.error(
            f"⚠️ Settings error — make sure `.env` has `HF_TOKEN` and "
            f"`LLM_API_KEY` set.\n\n`{exc}`"
        )
        st.stop()

    orch = SessionOrchestrator(settings)
    session_id = orch.start(topic.strip())

    set_orchestrator(orch)
    st.session_state["session_id"] = session_id
    st.session_state["is_recording"] = True
    st.session_state["last_utterance_index"] = 0
    st.session_state["utterances"] = []
    st.session_state["speaker_order"] = []

    st.rerun()

if stop_clicked:
    orch = get_orchestrator()
    if orch is not None:
        final_state = orch.stop()
        st.session_state["is_recording"] = False

        # Store final state for download
        st.session_state["final_state"] = final_state

    st.rerun()

# ── Main 3-column layout ────────────────────────────────────────────────────

left_col, center_col, right_col = st.columns([2.5, 4.5, 3])

# Get current state
orch = get_orchestrator()
if orch is not None:
    current_state = orch.get_state()
else:
    current_state = SessionState(session_id="", status="idle")

# Collect any new utterances
if orch is not None and st.session_state["is_recording"]:
    new_utts = orch.get_latest_utterances(st.session_state["last_utterance_index"])
    if new_utts:
        st.session_state["utterances"].extend(new_utts)
        st.session_state["last_utterance_index"] += len(new_utts)

        # Assign colors to any new speakers
        for utt in new_utts:
            assign_speaker_color(utt.speaker_id, SPEAKER_COLORS)

# Also update from stopped state
if not st.session_state["is_recording"] and current_state.utterances:
    if not st.session_state["utterances"]:
        st.session_state["utterances"] = current_state.utterances
        for utt in current_state.utterances:
            assign_speaker_color(utt.speaker_id, SPEAKER_COLORS)

speaker_colors = get_speaker_colors(SPEAKER_COLORS)

# ── Left: Speaker list ──────────────────────────────────────────────────────

with left_col:
    _render_speaker_sidebar(current_state, speaker_colors)

# ── Center: Transcript ───────────────────────────────────────────────────────

with center_col:
    render_transcript(st.session_state["utterances"], current_state.speaker_stats, speaker_colors)

# ── Right: Chart + Combined Scorecard ────────────────────────────────────────

with right_col:
    # ── Camera panel (shown during active session only) ──────────────────────────
    if st.session_state["is_recording"] and current_state.camera_available:
        render_camera_panel(current_state)
        st.markdown("<br>", unsafe_allow_html=True)
        
    render_talk_time_chart(current_state.speaker_stats, speaker_colors)
    render_combined_scorecard(current_state.scorecard, speaker_colors, current_state.speaker_stats)



# ── Post-session: download report ────────────────────────────────────────────

if not st.session_state["is_recording"] and "final_state" in st.session_state:
    final: SessionState = st.session_state["final_state"]
    st.balloons()
    st.markdown("---")
    st.success("✅ Session complete! Download your report below.")
    st.download_button(
        label="📥 Download Report",
        data=final.model_dump_json(indent=2, exclude={"latest_annotated_frame"}),
        file_name=f"gd_report_{final.session_id}.json",
        mime="application/json",
    )
    # Clear final_state after showing once (so balloons don't repeat)
    del st.session_state["final_state"]

# ── Polling loop: auto-refresh while recording ──────────────────────────────

if st.session_state["is_recording"]:
    time.sleep(1.5)
    st.rerun()
