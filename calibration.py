"""
calibration.py
--------------
Two-phase calibration:

Phase 1 — EAR baseline (automatic, runs for ~2 s at startup)
    Collects open-eye EAR samples while the user looks straight ahead.
    Sets per-eye close thresholds at 70 % of the mean open EAR.

Phase 2 — Gaze centre (manual, press SPACE when looking at screen centre)
    Records gaze_norm at the moment of the keypress.
    Used by MouseController to offset the mapping so centre-gaze → centre-screen.
    This is optional; if skipped, defaults are used.

Usage (called from main.py):
    cal = Calibrator()
    # In main loop:
    done = cal.update(data, key)
    if done:
        wink_detector.set_thresholds(*cal.ear_thresholds)
        # cal.gaze_offset available
"""

import time
import numpy as np
import cv2


_EAR_CALIB_SECONDS = 2.5   # seconds to collect open-eye EAR
_GAZE_SAMPLES      = 8     # SPACE-presses needed for gaze calibration


class Calibrator:

    def __init__(self):
        # Phase 1
        self._phase           = 1
        self._ear_start       = time.time()
        self._left_ears       = []
        self._right_ears      = []
        self.ear_thresholds   = (0.22, 0.22)   # (left, right)

        # Phase 2
        self._gaze_samples    = []
        self.gaze_offset      = (0.5, 0.5)     # default = raw centre

        # Done flag
        self.done             = False

    # ------------------------------------------------------------------

    def update(self, frame_data: dict, key: int) -> bool:
        """
        Call every frame.
        frame_data : dict from EyeTracker.get_frame_data()
        key        : cv2.waitKey result (& 0xFF)

        Returns True once calibration is complete.
        """
        if self.done:
            return True

        frame     = frame_data.get("frame")
        left_ear  = frame_data.get("left_ear",  0.0)
        right_ear = frame_data.get("right_ear", 0.0)
        gaze      = frame_data.get("gaze_norm")

        if frame is None:
            return False

        h, w = frame.shape[:2]
        disp  = cv2.flip(frame.copy(), 1)   # mirror for natural display

        if self._phase == 1:
            self._do_phase1(disp, w, h, left_ear, right_ear, key)

        elif self._phase == 2:
            self._do_phase2(disp, w, h, gaze, key)

        cv2.imshow("Eye Control — Calibration", disp)
        return self.done

    # ------------------------------------------------------------------
    # Phase 1: EAR baseline
    # ------------------------------------------------------------------

    def _do_phase1(self, disp, w, h, left_ear, right_ear, key):
        elapsed  = time.time() - self._ear_start
        progress = min(elapsed / _EAR_CALIB_SECONDS, 1.0)

        # Only collect while eyes are reasonably open (filter out blinks)
        if left_ear > 0.15 and right_ear > 0.15:
            self._left_ears.append(left_ear)
            self._right_ears.append(right_ear)

        # Progress bar
        bar_w = int((w - 60) * progress)
        cv2.rectangle(disp, (30, h - 45), (w - 30, h - 25), (60, 60, 60), -1)
        cv2.rectangle(disp, (30, h - 45), (30 + bar_w, h - 25), (0, 220, 80), -1)

        cv2.putText(disp, "Phase 1 — Keep eyes open & look at screen",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)
        cv2.putText(disp, f"Collecting EAR baseline...  {int(progress*100)}%",
                    (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        if progress >= 1.0 and len(self._left_ears) > 10:
            avg_l = float(np.mean(self._left_ears))
            avg_r = float(np.mean(self._right_ears))
            thr_l = avg_l * 0.70
            thr_r = avg_r * 0.70
            self.ear_thresholds = (thr_l, thr_r)
            print(f"[CAL] EAR thresholds — L: {thr_l:.3f}  R: {thr_r:.3f}")
            self._phase = 2

    # ------------------------------------------------------------------
    # Phase 2: Gaze centre
    # ------------------------------------------------------------------

    def _do_phase2(self, disp, w, h, gaze, key):
        n     = len(self._gaze_samples)
        total = _GAZE_SAMPLES

        # Draw centre target
        cx, cy = w // 2, h // 2
        cv2.circle(disp, (cx, cy), 22, (0, 220, 80),  -1)
        cv2.circle(disp, (cx, cy), 26, (255, 255, 255), 2)
        cv2.line(disp, (cx - 35, cy), (cx + 35, cy), (255, 255, 255), 1)
        cv2.line(disp, (cx, cy - 35), (cx, cy + 35), (255, 255, 255), 1)

        cv2.putText(disp, "Phase 2 — Look at the green circle",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)
        cv2.putText(disp, f"Press SPACE to sample  ({n}/{total})",
                    (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(disp, "Press ENTER to skip",
                    (30, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)

        if key == ord(' ') and gaze is not None:
            self._gaze_samples.append(gaze)
            print(f"[CAL] Gaze sample {len(self._gaze_samples)}/{total}: {gaze}")

        if len(self._gaze_samples) >= total:
            xs = [g[0] for g in self._gaze_samples]
            ys = [g[1] for g in self._gaze_samples]
            self.gaze_offset = (float(np.mean(xs)), float(np.mean(ys)))
            print(f"[CAL] Gaze offset: {self.gaze_offset}")
            self.done = True

        # Skip with ENTER
        if key == 13:   # Enter key
            self.gaze_offset = (0.5, 0.5)
            self.done = True
            print("[CAL] Gaze calibration skipped — using default centre.")
