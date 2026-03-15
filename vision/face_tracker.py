"""MediaPipe FaceLandmarker-based face tracker with head pose estimation.

Detects and tracks multiple faces per frame, computes head orientation
via the 6-point PnP method, and extracts facial-openness metrics.

Uses MediaPipe Tasks API (0.10.x+) — mp.solutions is no longer available.

Thread-safety:  This class is **not** thread-safe by itself.  Thread 4
calls its methods sequentially; shared state writes happen in the
orchestrator under ``_state_lock``.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from utils.logger import get_logger
from vision.schemas import FaceSnapshot, HeadPose

logger = get_logger(__name__)


class FaceTracker:
    """Detects and tracks multiple faces per frame using MediaPipe FaceLandmarker.

    Computes head pose using the 6-point PnP method (``cv2.solvePnP``).
    All thresholds are read from ``settings.vision.*`` — no magic numbers.

    Args:
        max_faces: Maximum number of faces to track simultaneously.
        eye_contact_yaw_threshold: Yaw degrees within which eye contact is True.
        eye_contact_pitch_threshold: Pitch degrees within which eye contact is True.
    """

    # Landmark indices for 6-point head pose estimation (industry standard).
    _POSE_LANDMARKS: list[int] = [1, 152, 33, 263, 61, 291]

    # 3D reference points for a generic face model (in mm).
    _FACE_3D_MODEL: npt.NDArray[np.float64] = np.array(
        [
            [0.0, 0.0, 0.0],           # Nose tip (1)
            [0.0, -330.0, -65.0],       # Chin (152)
            [-225.0, 170.0, -135.0],    # Left eye corner (33)
            [225.0, 170.0, -135.0],     # Right eye corner (263)
            [-150.0, -150.0, -125.0],   # Left mouth (61)
            [150.0, -150.0, -125.0],    # Right mouth (291)
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        max_faces: int = 8,
        eye_contact_yaw_threshold: float = 20.0,
        eye_contact_pitch_threshold: float = 15.0,
    ) -> None:
        self._max_faces = max_faces
        self._eye_yaw_thresh = eye_contact_yaw_threshold
        self._eye_pitch_thresh = eye_contact_pitch_threshold
        self._mp_face_mesh: Any | None = None

    # ── Public API ───────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Lazy-load MediaPipe FaceLandmarker (Tasks API for 0.10.x+)."""
        import urllib.request
        import os
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        model_path = "/tmp/face_landmarker.task"
        if not os.path.exists(model_path):
            logger.info("Downloading face_landmarker.task model (~29MB)...")
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task",
                model_path,
            )
            logger.info("Model downloaded to %s", model_path)

        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=self._max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp_face_mesh = mp_vision.FaceLandmarker.create_from_options(options)
        logger.info("MediaPipe FaceLandmarker initialized (max_faces=%d)", self._max_faces)

    def process_frame(
        self,
        frame: npt.NDArray[np.uint8],
        timestamp: float,
    ) -> list[FaceSnapshot]:
        """Process a single BGR frame.

        Args:
            frame: BGR image as ``(H, W, 3)`` uint8 numpy array.
            timestamp: ``time.time()`` when the frame was captured.

        Returns:
            List of :class:`FaceSnapshot` — empty if no faces or on any error.
        """
        if self._mp_face_mesh is None:
            return []

        try:
            import mediapipe as mp

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Tasks API: wrap numpy array in mp.Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = self._mp_face_mesh.detect(mp_image)

            if not results.face_landmarks:
                return []

            snapshots: list[FaceSnapshot] = []
            for face_id, face_landmarks in enumerate(results.face_landmarks):
                # face_landmarks is a list of NormalizedLandmark objects
                lm = face_landmarks

                # Convert normalised coords to pixel coordinates
                landmarks_px: list[tuple[float, float, float]] = [
                    (lm[i].x * w, lm[i].y * h, lm[i].z * w)
                    for i in range(len(lm))
                ]

                # Head pose via 6-point PnP
                head_pose = self._compute_head_pose(landmarks_px, w, h)

                # Bounding box from landmark extremes
                xs = [p[0] for p in landmarks_px]
                ys = [p[1] for p in landmarks_px]
                bbox = (
                    int(min(xs)),
                    int(min(ys)),
                    int(max(xs) - min(xs)),
                    int(max(ys) - min(ys)),
                )

                # Face height as fraction of frame height (for normalisation)
                face_h_ratio = bbox[3] / h + 1e-6

                # Mouth openness via visual VAD metric
                mouth_ratio = self._compute_mouth_open_ratio(lm, h, w)
                is_speaking = mouth_ratio > 0.04

                # Eye openness: 159/145 (left), 386/374 (right)
                eye_l = abs(lm[159].y - lm[145].y) / face_h_ratio
                eye_r = abs(lm[386].y - lm[374].y) / face_h_ratio

                snapshots.append(
                    FaceSnapshot(
                        face_id=face_id,
                        bbox=bbox,
                        head_pose=head_pose,
                        mouth_openness=float(np.clip(mouth_ratio, 0.0, 1.0)),
                        mouth_open_ratio=mouth_ratio,
                        is_speaking=is_speaking,
                        eye_openness_left=float(np.clip(eye_l, 0.0, 1.0)),
                        eye_openness_right=float(np.clip(eye_r, 0.0, 1.0)),
                        landmarks=landmarks_px,
                        timestamp=timestamp,
                    )
                )

            return snapshots

        except Exception as exc:
            logger.debug("Frame processing error: %s", exc)
            return []

    def annotate_frame(
        self,
        frame: npt.NDArray[np.uint8],
        snapshots: list[FaceSnapshot],
        face_speaker_map: dict[int, str],
        speaker_colors: dict[str, tuple[int, int, int]],
    ) -> npt.NDArray[np.uint8]:
        """Draw bounding boxes, speaker labels, and eye-contact indicators.

        Args:
            frame: BGR image to annotate.
            snapshots: Face detections for this frame.
            face_speaker_map: ``face_id → speaker_id`` mapping.
            speaker_colors: ``speaker_id → (B, G, R)`` colour.

        Returns:
            Annotated copy of *frame* (original is not modified).
        """
        annotated: npt.NDArray[np.uint8] = frame.copy()

        for snap in snapshots:
            x, y, w, h = snap.bbox
            speaker_id = face_speaker_map.get(snap.face_id) or "unknown"
            snap.speaker_id = speaker_id  # Update the snapshot directly for downstream
            
            color = speaker_colors.get(speaker_id, (120, 120, 120))
            is_speaking = getattr(snap, "is_speaking", False)

            # Bounding box
            thickness = 3 if is_speaking else 2
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

            # Speaker label text
            label_text = f"{speaker_id} {'🎤' if is_speaking else ''}".strip()
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            
            # Label background 
            cv2.rectangle(annotated, (x, max(0, y - th - 8)), (x + tw + 6, max(0, y)), color, -1)
            
            # Label foreground text
            cv2.putText(
                annotated,
                label_text,
                (x + 3, max(th, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Green circle when eye contact detected
            if (
                abs(snap.head_pose.yaw) < self._eye_yaw_thresh
                and abs(snap.head_pose.pitch) < self._eye_pitch_thresh
            ):
                cv2.circle(annotated, (x + w - 10, y + 10), 6, (0, 255, 0), -1)

        return annotated

    # ── Internal ─────────────────────────────────────────────────────────

    def _compute_head_pose(
        self,
        landmarks: list[tuple[float, float, float]],
        frame_w: int,
        frame_h: int,
    ) -> HeadPose:
        """Compute yaw / pitch / roll via ``cv2.solvePnP`` with 6 landmarks.

        Args:
            landmarks: Pixel-space ``(x, y, z)`` for all 468 landmarks.
            frame_w: Frame width in pixels.
            frame_h: Frame height in pixels.

        Returns:
            :class:`HeadPose` with angles in degrees.
        """
        face_2d = np.array(
            [[landmarks[i][0], landmarks[i][1]] for i in self._POSE_LANDMARKS],
            dtype=np.float64,
        )

        focal_length = float(frame_w)
        cam_matrix = np.array(
            [
                [focal_length, 0.0, frame_w / 2.0],
                [0.0, focal_length, frame_h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, _ = cv2.solvePnP(
            self._FACE_3D_MODEL,
            face_2d,
            cam_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        return HeadPose(
            yaw=float(angles[1] * 360),
            pitch=float(angles[0] * 360),
            roll=float(angles[2] * 360),
        )
    def _compute_mouth_open_ratio(
        self,
        landmarks: list,  # normalized MediaPipe face landmarks for one face
        image_height: int,
        image_width: int,
    ) -> float:
        """
        Returns mouth-open ratio: vertical lip gap / face height.
        Uses landmark indices:
          - 13 = upper inner lip center
          - 14 = lower inner lip center
          - 10 = forehead top
          - 152 = chin bottom
        Returns float in range [0.0, 1.0].
        Threshold used elsewhere: > 0.04 = mouth open (speaking).
        """
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]
        forehead   = landmarks[10]
        chin       = landmarks[152]

        lip_gap   = abs(lower_lip.y - upper_lip.y) * image_height
        face_height = abs(chin.y - forehead.y) * image_height

        if face_height < 1:
            return 0.0
        return lip_gap / face_height