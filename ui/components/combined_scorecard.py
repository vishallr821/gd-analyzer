"""Combined scorecard — audio scores + vision scores side-by-side with merged badge.

Renders each speaker's audio and vision evaluations in a two-column layout
with a prominent combined overall score badge.  Falls back gracefully when
vision data is unavailable.
"""

from __future__ import annotations

import streamlit as st

from models.schemas import ScorecardBatch, SpeakerStats
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Tag color mapping ────────────────────────────────────────────────────────

_TAG_COLORS: dict[str, str] = {
    "INITIATOR": "#0ea5e9",       # blue
    "FACILITATOR": "#22c55e",     # green
    "CONCLUDER": "#a78bfa",       # purple
    "DEVIL_ADVOCATE": "#f97316",  # orange
    "PASSIVE": "#6b7280",         # gray
    "DOMINATOR": "#ef4444",       # red
    "IDEA_GENERATOR": "#eab308",  # yellow
}


def _score_color(score: float) -> str:
    """Return a color hex for the combined score badge.

    Args:
        score: The overall score (1–10 scale).

    Returns:
        Hex color string: red < 4, orange 4–6, green > 6.
    """
    if score < 4.0:
        return "#ef4444"
    if score <= 6.0:
        return "#f97316"
    return "#22c55e"


def _metric_bar(label: str, value: float, max_val: float = 10.0) -> str:
    """Build a small HTML metric bar.

    Args:
        label: Metric name.
        value: Numeric score.
        max_val: Scale maximum.

    Returns:
        HTML string.
    """
    pct = min(100.0, max(0.0, value / max_val * 100.0))
    t = max(0.0, min(1.0, (value - 1.0) / 9.0))
    if t < 0.5:
        r, g = 255, int(255 * t * 2)
    else:
        r, g = int(255 * (1 - (t - 0.5) * 2)), 255
    bar_color = f"#{r:02x}{g:02x}40"

    return f"""
    <div style="margin-bottom:6px;">
        <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#8899aa;">
            <span>{label}</span><span style="font-weight:600;color:#d0dde8;">{value:.1f}</span>
        </div>
        <div style="background:rgba(255,255,255,0.06);border-radius:4px;height:6px;overflow:hidden;">
            <div style="width:{pct:.0f}%;height:100%;background:{bar_color};border-radius:4px;"></div>
        </div>
    </div>"""


def render_combined_scorecard(
    scorecard: ScorecardBatch | None,
    colors: dict[str, str] | None = None,
    speaker_stats: dict[str, SpeakerStats] = {},
) -> None:
    """Render the combined audio + vision scorecard.

    Args:
        scorecard: The current merged scorecard, or ``None`` if unavailable.
        colors: Optional speaker_id → hex color mapping.
    """
    try:
        st.markdown("#### 📋 Combined Scorecard", unsafe_allow_html=True)

        if scorecard is None:
            st.info("⏳ Waiting for first LLM analysis…")
            return

        if not scorecard.speakers:
            st.info("No speakers evaluated yet.")
            return

        colors = colors or {}

        for spk in scorecard.speakers:
            spk_color = colors.get(spk.speaker_id, "#8899aa")

            # Use label from stats if available (e.g. Face_0)
            name = spk.display_name
            if spk.speaker_id in speaker_stats:
                stat = speaker_stats[spk.speaker_id]
                if getattr(stat, "label", None):
                    name = stat.label

            # ── Speaker header ────────────────────────────────────────────
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin:16px 0 8px 0;">'
                f'<span style="background:{spk_color};color:#000;padding:3px 12px;'
                f'border-radius:12px;font-size:0.8rem;font-weight:700;">'
                f'{name}</span></div>',
                unsafe_allow_html=True,
            )

            # ── Two-column layout: Audio | Vision ────────────────────────
            audio_col, vision_col = st.columns(2)

            with audio_col:
                st.markdown(
                    '<p style="color:#6b7d8e;font-size:0.8rem;font-weight:600;'
                    'margin-bottom:4px;">🎧 AUDIO SCORES</p>',
                    unsafe_allow_html=True,
                )
                audio_html = (
                    _metric_bar("Communication Clarity", spk.scores.communication_clarity)
                    + _metric_bar("Logical Reasoning", spk.scores.logical_reasoning)
                    + _metric_bar("Leadership & Collab.", spk.scores.leadership_collaboration)
                    + _metric_bar("Audio Overall", spk.scores.overall)
                )
                st.markdown(audio_html, unsafe_allow_html=True)

            with vision_col:
                st.markdown(
                    '<p style="color:#6b7d8e;font-size:0.8rem;font-weight:600;'
                    'margin-bottom:4px;">👁 VISION SCORES</p>',
                    unsafe_allow_html=True,
                )
                vs = spk.vision_scores
                if vs and isinstance(vs, dict):
                    vision_html = (
                        _metric_bar("Eye Contact", vs.get("eye_contact", 0))
                        + _metric_bar("Head Stability", vs.get("head_stability", 0))
                        + _metric_bar("Active Listening", vs.get("active_listening", 0))
                        + _metric_bar("Expressiveness", vs.get("expressiveness", 0))
                        + _metric_bar("Presence", vs.get("presence", 0))
                        + _metric_bar("Vision Overall", vs.get("overall_vision", 0))
                    )
                    st.markdown(vision_html, unsafe_allow_html=True)
                else:
                    st.caption("Vision N/A")

            # ── Combined score badge ──────────────────────────────────────
            combined = spk.combined_overall
            if combined is not None:
                badge_color = _score_color(combined)
                st.markdown(
                    f'<div style="text-align:center;margin:12px 0;">'
                    f'<span style="display:inline-block;background:{badge_color};'
                    f'color:#fff;font-size:1.6rem;font-weight:800;padding:10px 28px;'
                    f'border-radius:14px;box-shadow:0 4px 20px {badge_color}44;">'
                    f'{combined:.2f} / 10</span>'
                    f'<div style="color:#6b7d8e;font-size:0.75rem;margin-top:4px;">'
                    f'Combined (70% Audio + 30% Vision)</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                # Show audio-only badge
                badge_color = _score_color(spk.scores.overall)
                st.markdown(
                    f'<div style="text-align:center;margin:12px 0;">'
                    f'<span style="display:inline-block;background:{badge_color};'
                    f'color:#fff;font-size:1.4rem;font-weight:700;padding:8px 24px;'
                    f'border-radius:12px;">{spk.scores.overall:.1f} / 10</span>'
                    f'<div style="color:#6b7d8e;font-size:0.75rem;margin-top:4px;">'
                    f'Audio Only</div></div>',
                    unsafe_allow_html=True,
                )

            # ── Behavioral tags ───────────────────────────────────────────
            if spk.behavioral_tags:
                tags_html = '<div style="display:flex;gap:6px;flex-wrap:wrap;margin:8px 0;">'
                for tag in spk.behavioral_tags:
                    tag_name = tag.value if hasattr(tag, "value") else str(tag)
                    tag_bg = _TAG_COLORS.get(tag_name, "#6b7280")
                    tags_html += (
                        f'<span style="background:{tag_bg}22;color:{tag_bg};'
                        f'padding:3px 10px;border-radius:10px;font-size:0.72rem;'
                        f'font-weight:600;border:1px solid {tag_bg}44;">'
                        f'{tag_name}</span>'
                    )
                tags_html += "</div>"
                st.markdown(tags_html, unsafe_allow_html=True)

            # ── Feedback ──────────────────────────────────────────────────
            if spk.feedback:
                st.markdown(
                    f'<p style="color:#9ab;font-size:0.82rem;line-height:1.5;'
                    f'margin:4px 0 12px 0;padding:8px 12px;background:rgba(255,255,255,0.03);'
                    f'border-radius:6px;border-left:3px solid {spk_color};">'
                    f'{spk.feedback}</p>',
                    unsafe_allow_html=True,
                )

            st.markdown("---")

        # ── Session summary ───────────────────────────────────────────────
        if scorecard.session_summary:
            st.markdown(
                f"**Session Summary:** {scorecard.session_summary}",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"**Topic Coherence:** `{scorecard.topic_coherence_score:.1f}` / 10.0"
        )
        if scorecard.dominant_speaker_id:
            st.markdown(
                f"**Dominant Speaker:** `{scorecard.dominant_speaker_id}`"
            )

    except Exception as exc:
        logger.debug("Combined scorecard render error: %s", exc)
        st.error("⚠️ Scorecard rendering error — see logs for details.")
