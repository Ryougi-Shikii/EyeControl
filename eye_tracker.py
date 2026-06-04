"""
eye_tracker.py
--------------
Lightweight eye tracker using the MediaPipe Tasks API (mediapipe >= 0.10).

Responsibilities:
  - Open webcam at 640x480 @ 30 fps
  - Run FaceLandmarker (VIDEO mode) on each frame
  - Compute EAR (Eye Aspect Ratio) for both eyes
  - Compute normalised gaze coordinates from iris landmarks
  - Expose a single get_frame_data() call per frame

MediaPipe 0.10 requires a downloaded model file (face_landmarker.task).
Pass model_path= to __init__, or use model_downloader.get_model_path().
"""

import math
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---------------------------------------------------------------------------
# Landmark indices (same numbering as old FaceMesh, Tasks API keeps it)
# ---------------------------------------------------------------------------
# EAR: inner, outer, top, bottom  (4 points per eye)
_L_EAR = [362, 263, 386, 374]
_R_EAR = [33,  133, 159, 145]

# Iris centres — only present when output_face_blendshapes=False
# but refine_landmarks adds indices 468-477 (right iris 468-472, left 473-477)
# In Tasks API: face_landmarks list has 478 points when refine=True
_L_IRIS_CTR = 473
_R_IRIS_CTR = 468

# Nose tip (for optional offset correction)
_NOSE_TIP = 1


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class EyeTracker:
    """
    Usage:
        tracker = EyeTracker(model_path="face_landmarker.task")
        while True:
            data = tracker.get_frame_data()
            if data is None:
                break
            ...
        tracker.release()
    """

    def __init__(self,
                 model_path: str,
                 cam_id: int = 0,
                 width: int  = 640,
                 height: int = 480,
                 fps: int    = 30):

        # --- Camera -------------------------------------------------------
        self.cap = cv2.VideoCapture(cam_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS,          fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)    # reduce latency

        # --- MediaPipe Tasks FaceLandmarker (VIDEO mode) ------------------
        # VIDEO mode: we pass a monotonic timestamp_ms to detect_for_video().
        # It keeps tracking state between frames without needing async callbacks.
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.55,
            min_face_presence_confidence=0.55,
            min_tracking_confidence=0.55,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._start_ms   = time.time() * 1000.0   # for monotonic timestamp

        self.frame_w = width
        self.frame_h = height

    # ------------------------------------------------------------------
    # Main entry point — call once per frame
    # ------------------------------------------------------------------

    def get_frame_data(self) -> dict | None:
        """
        Reads one frame, runs FaceLandmarker, returns dict or None.

        Dict keys:
          frame       : BGR ndarray (raw, not flipped)
          left_ear    : float  — Eye Aspect Ratio for left eye  (0 = closed)
          right_ear   : float  — Eye Aspect Ratio for right eye (0 = closed)
          gaze_norm   : (x, y) in [0,1] or None if no face found
                        x: raw normalised iris x (NOT yet mirrored)
                        y: raw normalised iris y
          face_found  : bool
        """
        ok, frame = self.cap.read()
        if not ok:
            return None

        h, w = frame.shape[:2]
        ts_ms = int(time.time() * 1000.0 - self._start_ms)

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return {
                "frame":      frame,
                "left_ear":   0.0,
                "right_ear":  0.0,
                "gaze_norm":  None,
                "face_found": False,
            }

        lm = result.face_landmarks[0]   # list of NormalizedLandmark

        left_ear  = _calc_ear(lm, _L_EAR)
        right_ear = _calc_ear(lm, _R_EAR)
        gaze_norm = _calc_gaze(lm, _L_IRIS_CTR, _R_IRIS_CTR)

        return {
            "frame":      frame,
            "left_ear":   left_ear,
            "right_ear":  right_ear,
            "gaze_norm":  gaze_norm,
            "face_found": True,
        }

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def release(self):
        try:
            self._landmarker.close()
        except Exception:
            pass
        self.cap.release()


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _calc_ear(lm: list, indices: list) -> float:
    """
    EAR from 4 landmarks [inner, outer, top, bottom].
    Uses normalised coords directly (no pixel conversion needed for ratio).
    """
    inner = (lm[indices[0]].x, lm[indices[0]].y)
    outer = (lm[indices[1]].x, lm[indices[1]].y)
    top   = (lm[indices[2]].x, lm[indices[2]].y)
    bot   = (lm[indices[3]].x, lm[indices[3]].y)

    vert  = math.hypot(top[0] - bot[0],   top[1] - bot[1])
    horiz = math.hypot(inner[0] - outer[0], inner[1] - outer[1])

    return vert / horiz if horiz > 1e-6 else 0.0


def _calc_gaze(lm: list, l_idx: int, r_idx: int):
    """Average of left and right iris centre in normalised [0,1] coords."""
    gx = (lm[l_idx].x + lm[r_idx].x) / 2.0
    gy = (lm[l_idx].y + lm[r_idx].y) / 2.0
    return (float(np.clip(gx, 0, 1)), float(np.clip(gy, 0, 1)))
