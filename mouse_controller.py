"""
mouse_controller.py
-------------------
Translates normalised gaze coordinates (0–1) to screen pixels and
moves / clicks the OS mouse cursor.

Features:
  - 1-Euro filter for adaptive smoothing (responsive when moving fast,
    smooth when holding still)
  - Dead-zone to suppress tremor at centre
  - pyautogui with FAILSAFE=False and PAUSE=0 for lowest latency
  - Drag support (mouseDown / mouseUp)
"""

import math
import time
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0          # remove the 0.1 s default delay


# ---------------------------------------------------------------------------
# 1-Euro filter (scalar)
# ---------------------------------------------------------------------------

class _Euro1D:
    """One-dimensional 1-Euro filter."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.8, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x_prev    = None
        self._dx_prev   = 0.0
        self._t_prev    = None

    def __call__(self, x: float, ts: float = None) -> float:
        if ts is None:
            ts = time.time()

        if self._x_prev is None:
            self._x_prev = x
            self._t_prev = ts
            return x

        t_e = ts - self._t_prev
        if t_e <= 0.0:
            return self._x_prev

        # Derivative estimate
        a_d  = self._alpha(t_e, self.d_cutoff)
        dx   = (x - self._x_prev) / t_e
        dx_h = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adaptive cutoff
        cutoff = self.min_cutoff + self.beta * abs(dx_h)
        a      = self._alpha(t_e, cutoff)
        x_h    = a * x + (1.0 - a) * self._x_prev

        self._x_prev  = x_h
        self._dx_prev = dx_h
        self._t_prev  = ts
        return x_h

    @staticmethod
    def _alpha(t_e: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class MouseController:
    """
    Usage:
        mc = MouseController()
        mc.move(gaze_x, gaze_y)          # normalised 0-1
        mc.left_click()
        mc.right_click()
        mc.drag_start()
        mc.drag_end()
        mc.cleanup()
    """

    # How much of the gaze range [0,1] maps to the full screen.
    # < 1.0 means the edges of the screen are reachable with less head movement.
    GAZE_RANGE_X = 0.60   # only the centre 60 % of the gaze range is "active"
    GAZE_RANGE_Y = 0.60

    # Dead zone (in normalised units) around gaze centre to suppress tremor
    DEAD_ZONE = 0.008

    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()

        # Separate X / Y filters — tune independently
        self._fx = _Euro1D(min_cutoff=0.8, beta=1.2, d_cutoff=1.0)
        self._fy = _Euro1D(min_cutoff=0.8, beta=1.2, d_cutoff=1.0)

        self._last_sx  = self.screen_w  // 2
        self._last_sy  = self.screen_h  // 2
        self._dragging = False

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move(self, gaze_x: float, gaze_y: float):
        """
        gaze_x, gaze_y: normalised iris position [0, 1].
        Mirrors x so leftward gaze → cursor moves left on screen.
        """
        ts = time.time()

        # Map gaze centre [0.5] → screen centre; expand/compress via GAZE_RANGE
        # Mirror X (camera shows mirrored image)
        raw_x = 0.5 + (0.5 - gaze_x) / self.GAZE_RANGE_X
        raw_y = 0.5 + (gaze_y - 0.5) / self.GAZE_RANGE_Y

        # Dead zone around centre (prevents drift when holding still)
        if abs(raw_x - 0.5) < self.DEAD_ZONE and abs(raw_y - 0.5) < self.DEAD_ZONE:
            return

        # Clamp to [0, 1]
        raw_x = max(0.0, min(1.0, raw_x))
        raw_y = max(0.0, min(1.0, raw_y))

        # Filter
        sx = self._fx(raw_x * self.screen_w,  ts)
        sy = self._fy(raw_y * self.screen_h, ts)

        sx = int(max(0, min(self.screen_w  - 1, sx)))
        sy = int(max(0, min(self.screen_h - 1, sy)))

        try:
            pyautogui.moveTo(sx, sy)
        except Exception:
            pass

        self._last_sx, self._last_sy = sx, sy

    # ------------------------------------------------------------------
    # Click actions
    # ------------------------------------------------------------------

    def left_click(self):
        try:
            pyautogui.click(button="left")
        except Exception:
            pass

    def right_click(self):
        try:
            pyautogui.click(button="right")
        except Exception:
            pass

    def drag_start(self):
        if not self._dragging:
            try:
                pyautogui.mouseDown(button="left")
                self._dragging = True
            except Exception:
                pass

    def drag_end(self):
        if self._dragging:
            try:
                pyautogui.mouseUp(button="left")
                self._dragging = False
            except Exception:
                pass

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def cleanup(self):
        """Release drag if app exits while dragging."""
        if self._dragging:
            self.drag_end()
