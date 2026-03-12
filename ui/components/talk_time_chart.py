"""Talk time donut chart component — Plotly pie chart of speaker durations."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from models.schemas import SpeakerStats


def render_talk_time_chart(
    speaker_stats: dict[str, SpeakerStats],
    colors: dict[str, str],
) -> None:
    """Render a donut chart showing each speaker's share of talk time.

    Args:
        speaker_stats: Per-speaker statistics from the session state.
        colors: Mapping of speaker_id → hex color.
    """
    if not speaker_stats:
        st.caption("📊 Talk time chart appears after speech is detected.")
        return

    # Prepare data
    labels: list[str] = []
    values: list[float] = []
    chart_colors: list[str] = []

    for sid, stats in speaker_stats.items():
        labels.append(sid)
        values.append(stats.total_duration_seconds)
        chart_colors.append(colors.get(sid, "#888888"))

    total = sum(values) or 1.0  # Avoid division by zero

    fig = px.pie(
        names=labels,
        values=values,
        hole=0.5,
        color_discrete_sequence=chart_colors,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="label+percent",
        textfont=dict(size=12, color="#080c10"),
        hovertemplate="<b>%{label}</b><br>"
                      "Duration: %{value:.1f}s<br>"
                      "Share: %{percent}<extra></extra>",
    )

    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=280,
        font=dict(color="#d0dde8"),
    )

    st.markdown("#### 📊 Talk Time", unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
