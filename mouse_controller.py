"""
mouse_controller.py
-------------------
Maps normalised gaze (0–1) from eye_tracker to screen pixels.

The gaze signal is already head-pose-based (produced by eye_tracker.py),
so no mirroring or active-zone remapping is needed here — it's a straight
[0,1] → [0, screen_size] mapping with a 1-Euro filter for smoothness.

  gaze_x: 0 = looking far left,  1 = looking far right  → cursor x
  gaze_y: 0 = looking up,        1 = looking down        → cursor y
"""

import math
import time
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0


# ---------------------------------------------------------------------------
# 1-Euro filter (scalar)
# ---------------------------------------------------------------------------

class _Euro1D:
    """Adaptive low-pass filter — smooth when still, responsive when moving."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.8, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x         = None
        self._dx        = 0.0
        self._t         = None

    def __call__(self, x: float, ts: float = None) -> float:
        if ts is None:
            ts = time.time()
        if self._x is None:
            self._x = x;  self._t = ts;  return x

        dt = ts - self._t
        if dt <= 0:
            return self._x

        a_d  = self._alpha(dt, self.d_cutoff)
        dx   = (x - self._x) / dt
        dx_h = a_d * dx + (1 - a_d) * self._dx

        a    = self._alpha(dt, self.min_cutoff + self.beta * abs(dx_h))
        x_h  = a * x + (1 - a) * self._x

        self._x  = x_h;  self._dx = dx_h;  self._t = ts
        return x_h

    @staticmethod
    def _alpha(dt, cutoff):
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class MouseController:
    """
    mc = MouseController()
    mc.move(gaze_x, gaze_y)   # call every frame
    mc.left_click()
    mc.right_click()
    mc.drag_start() / mc.drag_end()
    mc.cleanup()
    """

    # Small dead zone around screen centre — suppresses micro-tremor
    # when holding head still.  In normalised gaze units (0–1).
    DEAD_ZONE = 0.012

    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()
        self._fx       = _Euro1D(min_cutoff=1.0, beta=1.5, d_cutoff=1.0)
        self._fy       = _Euro1D(min_cutoff=1.0, beta=1.5, d_cutoff=1.0)
        self._dragging = False

    # ------------------------------------------------------------------

    def move(self, gaze_x: float, gaze_y: float):
        """
        gaze_x, gaze_y already in [0,1] head-pose space.
        No mirroring needed — eye_tracker handles the sign conventions.
        """
        ts = time.time()

        # Dead zone: if both axes are very close to centre, ignore tiny drift
        if (abs(gaze_x - 0.5) < self.DEAD_ZONE and
                abs(gaze_y - 0.5) < self.DEAD_ZONE):
            return

        sx = self._fx(gaze_x * self.screen_w,  ts)
        sy = self._fy(gaze_y * self.screen_h, ts)

        sx = int(max(0, min(self.screen_w  - 1, sx)))
        sy = int(max(0, min(self.screen_h - 1, sy)))

        try:
            pyautogui.moveTo(sx, sy)
        except Exception:
            pass

    # ------------------------------------------------------------------

    def left_click(self):
        try: pyautogui.click(button="left")
        except Exception: pass

    def right_click(self):
        try: pyautogui.click(button="right")
        except Exception: pass

    def drag_start(self):
        if not self._dragging:
            try: pyautogui.mouseDown(button="left"); self._dragging = True
            except Exception: pass

    def drag_end(self):
        if self._dragging:
            try: pyautogui.mouseUp(button="left"); self._dragging = False
            except Exception: pass

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def cleanup(self):
        if self._dragging:
            self.drag_end()
