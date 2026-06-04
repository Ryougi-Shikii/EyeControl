"""
wink_detector.py
----------------
Finite-State Machine for detecting eye gestures:
  - Short wink  (left)  → left click
  - Short wink  (right) → right click
  - Long  wink  (left)  → drag start / drag end
  - Both eyes  closed   → blink (ignored)

Design principles:
  - One class, zero global state
  - EAR hysteresis prevents rapid flicker at the threshold
  - All timings in seconds (float), never in frame counts
  - Caller supplies raw EAR + timestamp; this class emits events
"""

import time
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

# How long an eye must stay below threshold to count as a wink start
WINK_HOLD_MIN   = 0.10   # s  — ignore micro-blinks shorter than this
# Window in which a release triggers a click
WINK_CLICK_MAX  = 0.45   # s  — beyond this = drag
# Eye must stay closed this long to start dragging
DRAG_TRIGGER    = 0.55   # s
# Dead-time after any action (prevents double-fire)
COOLDOWN        = 0.40   # s
# How far EAR must stay BELOW threshold to remain "closed"
# and ABOVE (threshold + hysteresis) to be considered "open"
EAR_HYSTERESIS  = 0.018


# ---------------------------------------------------------------------------
# Event tokens
# ---------------------------------------------------------------------------

class GestureEvent(Enum):
    LEFT_CLICK   = auto()
    RIGHT_CLICK  = auto()
    DRAG_START   = auto()
    DRAG_END     = auto()
    BLINK_IGNORED = auto()


# ---------------------------------------------------------------------------
# FSM states
# ---------------------------------------------------------------------------

class _State(Enum):
    IDLE         = auto()
    L_CLOSING    = auto()   # left eye going down, watching duration
    R_CLOSING    = auto()   # right eye going down
    BOTH_CLOSING = auto()   # blink — will be ignored
    DRAGGING     = auto()   # drag in progress
    COOLDOWN     = auto()


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class WinkDetector:
    """
    Call `update(left_ear, right_ear, timestamp)` every frame.
    Returns a (possibly empty) list of GestureEvent.

    Calibration:
        After you observe the user's resting open-eye EAR, call
        `set_thresholds(left_thresh, right_thresh)`.
        Default fallback = 0.22 for both eyes.
    """

    def __init__(self,
                 left_thresh:  float = 0.22,
                 right_thresh: float = 0.22):
        self.left_thresh  = left_thresh
        self.right_thresh = right_thresh

        self._state         = _State.IDLE
        self._l_close_time  = 0.0    # when left eye closed
        self._r_close_time  = 0.0    # when right eye closed
        self._cooldown_end  = 0.0    # absolute time cooldown expires

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_thresholds(self, left: float, right: float):
        """Set per-eye EAR thresholds (typically 0.70 × mean open-eye EAR)."""
        self.left_thresh  = left
        self.right_thresh = right

    # ------------------------------------------------------------------
    # Main update — call once per frame
    # ------------------------------------------------------------------

    def update(self,
               left_ear:  float,
               right_ear: float,
               ts:        float = None) -> List[GestureEvent]:
        """
        Args:
            left_ear  : smoothed EAR for left eye
            right_ear : smoothed EAR for right eye
            ts        : current time (seconds). Defaults to time.time()

        Returns:
            List of GestureEvent fired this frame (usually empty).
        """
        if ts is None:
            ts = time.time()

        events: List[GestureEvent] = []

        # Hysteresis: eye is "closed" below threshold,
        # "open" above threshold + hysteresis
        l_closed = left_ear  < self.left_thresh
        r_closed = right_ear < self.right_thresh
        l_open   = left_ear  > self.left_thresh  + EAR_HYSTERESIS
        r_open   = right_ear > self.right_thresh + EAR_HYSTERESIS

        # If in cooldown, absorb events silently
        if self._state == _State.COOLDOWN:
            if ts >= self._cooldown_end:
                self._state = _State.IDLE
            return events

        # ------ IDLE ---------------------------------------------------
        if self._state == _State.IDLE:
            if l_closed and r_closed:
                self._state = _State.BOTH_CLOSING
            elif l_closed:
                self._state = _State.L_CLOSING
                self._l_close_time = ts
            elif r_closed:
                self._state = _State.R_CLOSING
                self._r_close_time = ts

        # ------ BOTH CLOSING (blink) ------------------------------------
        elif self._state == _State.BOTH_CLOSING:
            if l_open and r_open:
                events.append(GestureEvent.BLINK_IGNORED)
                self._state = _State.IDLE

        # ------ LEFT EYE CLOSING ----------------------------------------
        elif self._state == _State.L_CLOSING:
            # If right also closes → blink
            if r_closed:
                self._state = _State.BOTH_CLOSING
                return events

            duration = ts - self._l_close_time

            if l_open:
                # Left eye just reopened
                if WINK_HOLD_MIN <= duration <= WINK_CLICK_MAX:
                    events.append(GestureEvent.LEFT_CLICK)
                    self._enter_cooldown(ts)
                # else: too short (micro-blink) or too long (missed drag) → ignore
                if self._state != _State.COOLDOWN:
                    self._state = _State.IDLE
            elif duration >= DRAG_TRIGGER:
                events.append(GestureEvent.DRAG_START)
                self._state = _State.DRAGGING

        # ------ RIGHT EYE CLOSING ---------------------------------------
        elif self._state == _State.R_CLOSING:
            # If left also closes → blink
            if l_closed:
                self._state = _State.BOTH_CLOSING
                return events

            duration = ts - self._r_close_time

            if r_open:
                if WINK_HOLD_MIN <= duration <= WINK_CLICK_MAX:
                    events.append(GestureEvent.RIGHT_CLICK)
                    self._enter_cooldown(ts)
                if self._state != _State.COOLDOWN:
                    self._state = _State.IDLE

        # ------ DRAGGING -----------------------------------------------
        elif self._state == _State.DRAGGING:
            if l_open:
                events.append(GestureEvent.DRAG_END)
                self._enter_cooldown(ts)

        return events

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _enter_cooldown(self, ts: float):
        self._state       = _State.COOLDOWN
        self._cooldown_end = ts + COOLDOWN

    @property
    def is_dragging(self) -> bool:
        return self._state == _State.DRAGGING
