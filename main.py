"""
main.py
-------
Eye-Control Mouse — main entry point.

Usage:
    python main.py           # full mouse control
    python main.py --test    # visualisation only, no mouse actions

Controls (runtime):
    Q / Esc  — quit
    D        — toggle debug overlay
    R        — recalibrate
"""

import argparse
import time
import cv2
import numpy as np

from model_downloader import get_model_path
from eye_tracker      import EyeTracker
from wink_detector    import WinkDetector, GestureEvent
from mouse_controller import MouseController
from calibration      import Calibrator


class _EMA:
    def __init__(self, alpha=0.35):
        self.alpha = alpha;  self.val = None

    def update(self, x):
        self.val = x if self.val is None else self.alpha * x + (1 - self.alpha) * self.val
        return self.val


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

def _draw_overlay(frame, left_ear, right_ear, gaze, state_text, debug, dragging):
    h, w = frame.shape[:2]
    disp = cv2.flip(frame, 1)

    if dragging:
        cv2.putText(disp, "DRAGGING", (w - 145, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    if state_text and state_text not in ("Active", ""):
        col = (0, 80, 255) if "CLICK" in state_text else (0, 200, 200)
        cv2.putText(disp, state_text, (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)

    if debug:
        cv2.putText(disp, f"L:{left_ear:.3f}  R:{right_ear:.3f}",
                    (12, h - 58), cv2.FONT_HERSHEY_PLAIN, 1.1, (255, 255, 255), 1)
        if gaze:
            # gaze_x=0 is looking left, so mirror for display
            gx = int(gaze[0] * w)
            gy = int(gaze[1] * h)
            cv2.circle(disp, (w - gx, gy), 8,  (255, 0, 220), -1)
            cv2.circle(disp, (w - gx, gy), 12, (255, 255, 255), 1)
            cv2.putText(disp, f"gaze ({gaze[0]:.2f},{gaze[1]:.2f})",
                        (12, h - 38), cv2.FONT_HERSHEY_PLAIN, 1.0, (200, 200, 200), 1)

    cv2.putText(disp, "Q=Quit  D=Debug  R=Recalibrate",
                (12, h - 10), cv2.FONT_HERSHEY_PLAIN, 0.95, (110, 110, 110), 1)

    cv2.imshow("Eye Control Mouse", disp)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(test_mode: bool):
    model_path = get_model_path()

    tracker = EyeTracker(model_path=model_path, cam_id=0, width=640, height=480, fps=30)
    mouse   = MouseController()
    wink    = WinkDetector()
    cal     = Calibrator()
    ema_l   = _EMA(0.30);  ema_r = _EMA(0.30)

    debug      = False
    state_text = ""
    calib_done = False

    print("[INFO] Starting — auto-calibrating EAR baseline (~2.5 s) ...")
    if test_mode:
        print("[TEST] Mouse actions disabled.")

    while tracker.is_opened():
        data = tracker.get_frame_data()
        if data is None:
            break

        left_ear  = ema_l.update(data["left_ear"])
        right_ear = ema_r.update(data["right_ear"])
        gaze      = data["gaze_norm"]

        # ---- Calibration phase -----------------------------------------
        if not calib_done:
            key  = cv2.waitKey(1) & 0xFF
            done = cal.update(data, key)
            if done:
                wink.set_thresholds(*cal.ear_thresholds)
                calib_done = True
                state_text = "Active"
                print("[INFO] Ready.")
            if key in (ord('q'), 27):
                break
            continue

        # ---- Active phase ----------------------------------------------
        ts = time.time()

        if gaze and not test_mode:
            # Shift gaze so the calibrated centre maps to screen centre.
            # cal.gaze_offset is where the user's "straight ahead" landed.
            ox, oy = cal.gaze_offset
            adj_x  = 0.5 + (gaze[0] - ox)
            adj_y  = 0.5 + (gaze[1] - oy)
            mouse.move(
                float(np.clip(adj_x, 0, 1)),
                float(np.clip(adj_y, 0, 1))
            )

        events     = wink.update(left_ear, right_ear, ts)
        state_text = "Active"

        for ev in events:
            if   ev == GestureEvent.LEFT_CLICK:
                state_text = "LEFT CLICK"
                if not test_mode: mouse.left_click()
            elif ev == GestureEvent.RIGHT_CLICK:
                state_text = "RIGHT CLICK"
                if not test_mode: mouse.right_click()
            elif ev == GestureEvent.DRAG_START:
                state_text = "DRAG START"
                if not test_mode: mouse.drag_start()
            elif ev == GestureEvent.DRAG_END:
                state_text = "DRAG END"
                if not test_mode: mouse.drag_end()
            elif ev == GestureEvent.BLINK_IGNORED:
                state_text = "BLINK"

        if mouse.is_dragging:
            state_text = "DRAGGING"

        _draw_overlay(data["frame"], left_ear, right_ear, gaze,
                      state_text, debug, mouse.is_dragging)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('d'):
            debug = not debug
            print(f"[INFO] Debug {'ON' if debug else 'OFF'}")
        elif key == ord('r'):
            cal = Calibrator();  calib_done = False
            ema_l = _EMA(0.30);  ema_r = _EMA(0.30)
            state_text = "";  print("[INFO] Recalibrating ...")

    mouse.cleanup()
    tracker.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eye-Control Mouse")
    parser.add_argument("--test", action="store_true", help="No mouse actions")
    args = parser.parse_args()
    run(test_mode=args.test)
