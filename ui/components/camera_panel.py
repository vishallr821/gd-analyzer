"""Live camera panel — Google Meet style video tiles."""

from __future__ import annotations
from typing import Any
import streamlit as st
from models.schemas import SessionState
from utils.logger import get_logger

logger = get_logger(__name__)


def render_camera_panel(state: SessionState) -> None:
    try:
        if not state.camera_available:
            st.caption("📷 Camera not available")
            return

        if state.latest_annotated_frame is None:
            with st.container():
                st.markdown(
                    "<div style='background:#1a1a2e;border-radius:12px;padding:20px;"
                    "text-align:center;color:#888;font-size:13px;'>⏳ Waiting for video…</div>",
                    unsafe_allow_html=True,
                )
            return

        # Google Meet style — dark background tile with MJPEG video stream
        st.markdown(
            "<div style='background:#1a1a2e;border-radius:12px;padding:6px;"
            "border:1px solid #2d2d4e;'>"
            "<img src='http://localhost:8765/video' "
            "style='width:100%;border-radius:8px;' />"
            "</div>",
            unsafe_allow_html=True,
        )

        # Compact metrics below tile
        _render_compact_metrics(state)

    except Exception as exc:
        logger.debug("Camera panel error: %s", exc)


def _render_compact_metrics(state: SessionState) -> None:
    vision_metrics = state.vision_metrics
    if not vision_metrics:
        st.markdown(
            "<div style='font-size:11px;color:#555;padding:4px;'>No faces detected</div>",
            unsafe_allow_html=True,
        )
        return

    face_speaker_map = state.face_speaker_map
    # Set of face IDs that are already mapped to a speaker ID
    mapped_face_ids = {f"Face_{fid}" for fid in face_speaker_map.keys()}

    for speaker_id, vm in vision_metrics.items():
        # If this is a "Face_X" entry, but it's already mapped to a real Speaker_A,
        # we skip the Face_X card to avoid duplication.
        if speaker_id.startswith("Face_") and speaker_id in mapped_face_ids:
            # Check if the target speaker is ALSO in vision_metrics
            target_speaker = face_speaker_map.get(int(speaker_id.replace("Face_", "")))
            if target_speaker in vision_metrics:
                continue

        try:
            if hasattr(vm, "eye_contact_pct"):
                eye  = vm.eye_contact_pct
                stab = vm.head_stability_score
                attn = vm.attention_pct
                nods = vm.nod_count
                smile = vm.smile_pct
            elif isinstance(vm, dict):
                eye   = vm.get("eye_contact_pct", 0)
                stab  = vm.get("head_stability_score", 0)
                attn  = vm.get("attention_pct", 0)
                nods  = vm.get("nod_count", 0)
                smile = vm.get("smile_pct", 0)
            else:
                continue

            # Color badge: green if speaker mapped, gray if face only
            is_mapped = not speaker_id.startswith("Face_")
            badge_color = "#22c55e" if is_mapped else "#6b7280"
            
            # Use label (e.g. Face_0) if mapped, otherwise the ID
            label = speaker_id
            if speaker_id in state.speaker_stats:
                stat_label = getattr(state.speaker_stats[speaker_id], "label", None)
                if stat_label:
                    label = stat_label
            
            if not is_mapped:
                label = f"🔍 {speaker_id} (unmapped)"

            st.markdown(
                f"""
                <div style='background:#111827;border:1px solid #1f2937;
                border-radius:8px;padding:6px 10px;margin-top:4px;'>
                  <div style='display:flex;justify-content:space-between;
                  align-items:center;margin-bottom:4px;'>
                    <span style='background:{badge_color};color:white;
                    font-size:11px;font-weight:600;padding:2px 8px;
                    border-radius:10px;'>{label}</span>
                    <span style='font-size:10px;color:#6b7280;'>
                      {'🔒 Locked Lip-Sync' if is_mapped else '⏳ Awaiting lip-sync…'}
                    </span>
                  </div>
                  <div style='display:flex;gap:12px;font-size:11px;color:#9ca3af;'>
                    <span>👁 Eye {eye:.0f}%</span>
                    <span>🧠 Stab {stab:.1f}</span>
                    <span>🎯 Attn {attn:.0f}%</span>
                    <span>😊 Smile {smile:.0f}%</span>
                    <span>👋 Nods {nods}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception:
            pass

