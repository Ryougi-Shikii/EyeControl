"""
eye_tracker.py
--------------
Computes a GAZE VECTOR from two independent signals:

  1. HEAD POSE  — yaw / pitch extracted from the 4×4 facial transformation
                  matrix (output_facial_transformation_matrixes=True).
                  This is the PRIMARY cursor driver: turning your head left
                  moves the cursor left, looking up moves it up.

  2. IRIS OFFSET — how far each iris sits from the centre of its eye socket,
                   normalised by the eye width.  This is a FINE ADJUSTMENT
                   layered on top of head pose so you can aim precisely
                   without moving your whole head.

Both signals are blended into a single (gaze_x, gaze_y) in [0, 1] that
the mouse controller maps to the screen.

API unchanged — get_frame_data() returns the same dict as before.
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
# Landmark indices (FaceMesh 478-point set, same in Tasks API)
# ---------------------------------------------------------------------------

# EAR: [inner, outer, top, bottom]
_L_EAR = [362, 263, 386, 374]
_R_EAR = [33,  133, 159, 145]

# Eye corners (for iris-in-socket normalisation)
_L_INNER = 362;  _L_OUTER = 263   # left eye
_R_INNER = 33;   _R_OUTER = 133   # right eye

# Iris centres (refined landmarks, indices 468-477)
_L_IRIS = 473
_R_IRIS = 468

# Blending weight: 0 = pure head pose, 1 = pure iris
# 0.25 gives a natural feel — head steers, eyes fine-tune
IRIS_BLEND = 0.25


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class EyeTracker:
    """
    Usage:
        tracker = EyeTracker(model_path="face_landmarker.task")
        data    = tracker.get_frame_data()   # call every frame
        tracker.release()
    """

    def __init__(self,
                 model_path: str,
                 cam_id: int  = 0,
                 width:  int  = 640,
                 height: int  = 480,
                 fps:    int  = 30):

        # Camera
        self.cap = cv2.VideoCapture(cam_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS,          fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        # FaceLandmarker — VIDEO mode + transformation matrix enabled
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.55,
            min_face_presence_confidence=0.55,
            min_tracking_confidence=0.55,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,   # ← head pose
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._start_ms   = time.time() * 1000.0

        self.frame_w = width
        self.frame_h = height

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def get_frame_data(self) -> dict | None:
        """
        Returned dict keys:
          frame      : BGR ndarray (raw, not flipped)
          left_ear   : float  — EAR for left eye  (0 = closed)
          right_ear  : float  — EAR for right eye (0 = closed)
          gaze_norm  : (x, y) floats in [0,1] — blended head+iris gaze
                       x: 0=looking right, 1=looking left  (mirrored)
                       y: 0=looking up,    1=looking down
          face_found : bool
        """
        ok, frame = self.cap.read()
        if not ok:
            return None

        ts_ms  = int(time.time() * 1000.0 - self._start_ms)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, ts_ms)

        if not result.face_landmarks:
            return {"frame": frame, "left_ear": 0.0, "right_ear": 0.0,
                    "gaze_norm": None, "face_found": False}

        lm = result.face_landmarks[0]

        # --- EAR ---------------------------------------------------------
        left_ear  = _calc_ear(lm, _L_EAR)
        right_ear = _calc_ear(lm, _R_EAR)

        # --- Head pose (yaw / pitch from 4×4 matrix) ---------------------
        head_gaze = _head_pose_to_gaze(
            result.facial_transformation_matrixes[0]
            if result.facial_transformation_matrixes else None
        )

        # --- Iris-in-socket offset (fine adjustment) ---------------------
        iris_offset = _iris_offset(lm,
                                   _L_IRIS, _L_INNER, _L_OUTER,
                                   _R_IRIS, _R_INNER, _R_OUTER)

        # --- Blend -------------------------------------------------------
        gx = head_gaze[0] + IRIS_BLEND * iris_offset[0]
        gy = head_gaze[1] + IRIS_BLEND * iris_offset[1]
        gaze_norm = (float(np.clip(gx, 0, 1)),
                     float(np.clip(gy, 0, 1)))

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
    """EAR from 4 landmarks [inner, outer, top, bottom]."""
    inner = (lm[indices[0]].x, lm[indices[0]].y)
    outer = (lm[indices[1]].x, lm[indices[1]].y)
    top   = (lm[indices[2]].x, lm[indices[2]].y)
    bot   = (lm[indices[3]].x, lm[indices[3]].y)
    vert  = math.hypot(top[0] - bot[0],     top[1] - bot[1])
    horiz = math.hypot(inner[0] - outer[0], inner[1] - outer[1])
    return vert / horiz if horiz > 1e-6 else 0.0


def _head_pose_to_gaze(mat) -> tuple:
    """
    Convert the 4×4 facial transformation matrix to a normalised gaze
    coordinate (x, y) in [0, 1].

    The matrix maps canonical face space → camera image space.
    R = mat[:3,:3] encodes head rotation.

    yaw   (Y-axis rotation): positive = face turned RIGHT in camera
    pitch (X-axis rotation): positive = face tilted DOWN

    We map:
      yaw   [-MAX_YAW,   +MAX_YAW]   → x [1, 0]  (mirror: right turn → cursor left)
      pitch [-MAX_PITCH, +MAX_PITCH] → y [0, 1]
    """
    MAX_YAW   = math.radians(35)   # ±35° covers full screen width
    MAX_PITCH = math.radians(25)   # ±25° covers full screen height

    if mat is None:
        return (0.5, 0.5)

    R     = mat[:3, :3]
    yaw   = float(np.arctan2(-R[2, 0], R[0, 0]))
    pitch = float(np.arctan2(-R[1, 2], R[1, 1]))

    # Normalise to [0, 1] — mirror x so turning right moves cursor left
    x = 0.5 - (yaw   / MAX_YAW)   * 0.5    # right turn → x < 0.5
    y = 0.5 + (pitch / MAX_PITCH) * 0.5    # down tilt  → y > 0.5

    return (float(np.clip(x, 0, 1)),
            float(np.clip(y, 0, 1)))


def _iris_offset(lm: list,
                 l_iris: int, l_inner: int, l_outer: int,
                 r_iris: int, r_inner: int, r_outer: int) -> tuple:
    """
    Compute how far each iris deviates from the centre of its eye socket,
    then average both eyes.

    Returns (dx, dy) where each component is roughly in [-0.5, +0.5]:
      dx > 0 = both irises shifted toward the nose (looking right in mirrored view)
      dy > 0 = irises shifted downward
    """
    def eye_offset(iris_idx, inner_idx, outer_idx):
        ix = lm[iris_idx].x;  iy = lm[iris_idx].y
        # Eye centre = midpoint of inner and outer corners
        cx = (lm[inner_idx].x + lm[outer_idx].x) / 2.0
        cy = (lm[inner_idx].y + lm[outer_idx].y) / 2.0
        # Eye width for normalisation
        ew = abs(lm[outer_idx].x - lm[inner_idx].x)
        if ew < 1e-6:
            return (0.0, 0.0)
        return ((ix - cx) / ew, (iy - cy) / ew)

    lo = eye_offset(l_iris, l_inner, l_outer)
    ro = eye_offset(r_iris, r_inner, r_outer)

    # Average both eyes; negate x so iris-right → gaze-right in screen coords
    dx = -(lo[0] + ro[0]) / 2.0
    dy =  (lo[1] + ro[1]) / 2.0

    return (float(np.clip(dx, -0.5, 0.5)),
            float(np.clip(dy, -0.5, 0.5)))
