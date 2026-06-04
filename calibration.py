"""
calibration.py
--------------
Two-phase calibration:

Phase 1 — EAR baseline (automatic, ~2.5 s)
    Collects open-eye EAR to set per-eye wink thresholds.

Phase 2 — Gaze centre (manual)
    User looks straight at the screen and presses SPACE several times.
    Records the gaze_norm at those moments.
    This neutralises the user's natural resting head tilt/yaw so that
    "looking straight" → cursor at screen centre.
    Press ENTER to skip (uses (0.5, 0.5) default).
"""

import time
import numpy as np
import cv2

_EAR_CALIB_SECONDS = 2.5
_GAZE_SAMPLES      = 8


class Calibrator:

    def __init__(self):
        self._phase         = 1
        self._ear_start     = time.time()
        self._left_ears     = []
        self._right_ears    = []
        self.ear_thresholds = (0.22, 0.22)

        self._gaze_samples  = []
        self.gaze_offset    = (0.5, 0.5)   # subtracted from gaze each frame

        self.done           = False

    # ------------------------------------------------------------------

    def update(self, frame_data: dict, key: int) -> bool:
        if self.done:
            return True

        frame     = frame_data.get("frame")
        left_ear  = frame_data.get("left_ear",  0.0)
        right_ear = frame_data.get("right_ear", 0.0)
        gaze      = frame_data.get("gaze_norm")

        if frame is None:
            return False

        h, w = frame.shape[:2]
        disp = cv2.flip(frame.copy(), 1)

        if self._phase == 1:
            self._phase1(disp, w, h, left_ear, right_ear)
        else:
            self._phase2(disp, w, h, gaze, key)

        cv2.imshow("Eye Control — Calibration", disp)
        return self.done

    # ------------------------------------------------------------------

    def _phase1(self, disp, w, h, left_ear, right_ear):
        elapsed  = time.time() - self._ear_start
        progress = min(elapsed / _EAR_CALIB_SECONDS, 1.0)

        if left_ear > 0.15 and right_ear > 0.15:
            self._left_ears.append(left_ear)
            self._right_ears.append(right_ear)

        bar_w = int((w - 60) * progress)
        cv2.rectangle(disp, (30, h - 45), (w - 30, h - 25), (50, 50, 50), -1)
        cv2.rectangle(disp, (30, h - 45), (30 + bar_w, h - 25), (0, 210, 80), -1)

        cv2.putText(disp, "Phase 1 — Keep eyes open, look at screen",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)
        cv2.putText(disp, f"Measuring blink threshold...  {int(progress*100)}%",
                    (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        if progress >= 1.0 and len(self._left_ears) > 10:
            avg_l = float(np.mean(self._left_ears))
            avg_r = float(np.mean(self._right_ears))
            self.ear_thresholds = (avg_l * 0.70, avg_r * 0.70)
            print(f"[CAL] EAR thresholds — L:{self.ear_thresholds[0]:.3f}  R:{self.ear_thresholds[1]:.3f}")
            self._phase = 2

    # ------------------------------------------------------------------

    def _phase2(self, disp, w, h, gaze, key):
        n = len(self._gaze_samples)

        cx, cy = w // 2, h // 2
        cv2.circle(disp, (cx, cy), 22, (0, 210, 80), -1)
        cv2.circle(disp, (cx, cy), 26, (255, 255, 255), 2)
        cv2.line(disp, (cx - 38, cy), (cx + 38, cy), (255, 255, 255), 1)
        cv2.line(disp, (cx, cy - 38), (cx, cy + 38), (255, 255, 255), 1)

        cv2.putText(disp, "Phase 2 — Look straight at the screen",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)
        cv2.putText(disp, f"Press SPACE to sample ({n}/{_GAZE_SAMPLES})",
                    (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(disp, "Press ENTER to skip calibration",
                    (30, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1)

        if key == ord(' ') and gaze is not None:
            self._gaze_samples.append(gaze)
            print(f"[CAL] Sample {len(self._gaze_samples)}/{_GAZE_SAMPLES}: {gaze[0]:.3f}, {gaze[1]:.3f}")

        if len(self._gaze_samples) >= _GAZE_SAMPLES:
            xs = [g[0] for g in self._gaze_samples]
            ys = [g[1] for g in self._gaze_samples]
            self.gaze_offset = (float(np.mean(xs)), float(np.mean(ys)))
            print(f"[CAL] Gaze centre offset: {self.gaze_offset[0]:.3f}, {self.gaze_offset[1]:.3f}")
            self.done = True

        if key == 13:   # Enter — skip
            self.gaze_offset = (0.5, 0.5)
            self.done = True
            print("[CAL] Phase 2 skipped — using default centre.")
