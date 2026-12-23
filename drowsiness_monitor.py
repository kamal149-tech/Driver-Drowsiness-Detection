"""Pure detection and simulation logic for the drowsiness dashboard."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence


class Landmark(Protocol):
    x: float
    y: float


LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
EYE_CLOSED_THRESHOLD = 0.21
YAWN_RATIO_THRESHOLD = 0.60


@dataclass(frozen=True)
class LandmarkMetrics:
    left_ear: float
    right_ear: float
    ear: float
    mouth_ratio: float


@dataclass(frozen=True)
class DriverSnapshot:
    face_detected: bool
    left_ear: float | None
    right_ear: float | None
    ear: float | None
    mouth_ratio: float | None
    eye_status: str
    driver_status: str
    attention_status: str
    warning_level: str
    yawning: bool
    alarm_on: bool
    drowsy_seconds: float
    drowsy_events: int
    closed_seconds: float
    face_absent_seconds: float


@dataclass(frozen=True)
class VehicleSnapshot:
    speed_kph: float
    hazards_active: bool
    hazard_lights_on: bool


def _distance(first: Landmark, second: Landmark) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)


def calculate_ear(landmarks: Sequence[Landmark], eye_indices: Sequence[int]) -> float:
    """Calculate eye aspect ratio from six MediaPipe eye landmarks."""
    if len(eye_indices) != 6:
        raise ValueError("An eye requires exactly six landmark indices.")
    if max(eye_indices) >= len(landmarks):
        raise ValueError("Not enough face landmarks to calculate eye aspect ratio.")

    p1, p2, p3, p4, p5, p6 = (landmarks[index] for index in eye_indices)
    eye_width = _distance(p1, p4)
    if eye_width <= 1e-9:
        raise ValueError("Eye width is zero; eye aspect ratio cannot be calculated.")
    return (_distance(p2, p6) + _distance(p3, p5)) / (2.0 * eye_width)


def measure_landmarks(landmarks: Sequence[Landmark]) -> LandmarkMetrics:
    """Extract both eye aspect ratios and the normalized mouth-opening ratio."""
    required_index = max(*LEFT_EYE, *RIGHT_EYE, MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT)
    if len(landmarks) <= required_index:
        raise ValueError(
            f"Expected at least {required_index + 1} face landmarks, got {len(landmarks)}."
        )

    left_ear = calculate_ear(landmarks, LEFT_EYE)
    right_ear = calculate_ear(landmarks, RIGHT_EYE)
    mouth_width = _distance(landmarks[MOUTH_LEFT], landmarks[MOUTH_RIGHT])
    if mouth_width <= 1e-9:
        raise ValueError("Mouth width is zero; yawning ratio cannot be calculated.")

    return LandmarkMetrics(
        left_ear=left_ear,
        right_ear=right_ear,
        ear=(left_ear + right_ear) / 2.0,
        mouth_ratio=_distance(landmarks[MOUTH_TOP], landmarks[MOUTH_BOTTOM]) / mouth_width,
    )


class DriverMonitor:
    """Convert per-frame measurements into stable driver-safety states."""

    def __init__(
        self,
        eye_threshold: float = EYE_CLOSED_THRESHOLD,
        yawn_threshold: float = YAWN_RATIO_THRESHOLD,
        drowsy_closure_seconds: float = 1.2,
        face_absence_seconds: float = 2.0,
    ) -> None:
        if eye_threshold <= 0 or yawn_threshold <= 0:
            raise ValueError("Detection thresholds must be positive.")
        if drowsy_closure_seconds <= 0 or face_absence_seconds <= 0:
            raise ValueError("Drowsiness and face-absence durations must be positive.")
        self.eye_threshold = eye_threshold
        self.yawn_threshold = yawn_threshold
        self.drowsy_closure_threshold = drowsy_closure_seconds
        self.face_absence_threshold = face_absence_seconds
        self.reset()

    def reset(self) -> None:
        self.closed_seconds = 0.0
        self.face_absent_seconds = 0.0
        self.drowsy_seconds = 0.0
        self.drowsy_events = 0
        self._was_drowsy = False

    def update(
        self,
        *,
        face_detected: bool,
        left_ear: float | None,
        right_ear: float | None,
        mouth_ratio: float | None,
        elapsed_seconds: float,
    ) -> DriverSnapshot:
        elapsed = min(max(elapsed_seconds, 0.0), 1.0)
        ear = (
            (left_ear + right_ear) / 2.0
            if left_ear is not None and right_ear is not None
            else None
        )

        if face_detected:
            self.face_absent_seconds = 0.0
        else:
            self.face_absent_seconds += elapsed
            self.closed_seconds = 0.0
            left_ear = None
            right_ear = None
            ear = None
            mouth_ratio = None

        eyes_closed = face_detected and ear is not None and ear < self.eye_threshold
        if eyes_closed:
            self.closed_seconds += elapsed
        else:
            self.closed_seconds = 0.0

        yawning = (
            face_detected
            and mouth_ratio is not None
            and mouth_ratio >= self.yawn_threshold
        )
        drowsy = (
            self.closed_seconds >= self.drowsy_closure_threshold
            or self.face_absent_seconds >= self.face_absence_threshold
        )
        if drowsy and not self._was_drowsy:
            self.drowsy_events += 1
        if drowsy:
            self.drowsy_seconds += elapsed
        self._was_drowsy = drowsy

        if not face_detected:
            eye_status = "NO FACE"
            attention_status = "FACE ABSENT"
        elif ear is None:
            eye_status = "NO EYES"
            attention_status = "EYES NOT DETECTED"
        elif not eyes_closed:
            eye_status = "OPEN"
            attention_status = "ATTENTIVE"
        elif self.closed_seconds >= self.drowsy_closure_threshold:
            eye_status = "PROLONGED CLOSURE"
            attention_status = "DROWSY"
        elif self.closed_seconds >= 0.4:
            eye_status = "CLOSED"
            attention_status = "EYES CLOSING"
        else:
            eye_status = "BLINKING"
            attention_status = "EYES CLOSING"

        driver_status = "DROWSY" if drowsy else "ALERT"
        if drowsy:
            warning_level = "DANGER"
        elif yawning or eyes_closed or not face_detected:
            warning_level = "CAUTION"
        else:
            warning_level = "NORMAL"

        if face_detected and yawning and not drowsy:
            attention_status = "YAWNING"

        return DriverSnapshot(
            face_detected=face_detected,
            left_ear=left_ear,
            right_ear=right_ear,
            ear=ear,
            mouth_ratio=mouth_ratio,
            eye_status=eye_status,
            driver_status=driver_status,
            attention_status=attention_status,
            warning_level=warning_level,
            yawning=yawning,
            alarm_on=drowsy,
            drowsy_seconds=self.drowsy_seconds,
            drowsy_events=self.drowsy_events,
            closed_seconds=self.closed_seconds,
            face_absent_seconds=self.face_absent_seconds,
        )


class VehicleSimulator:
    """Local-only speed and hazard-light simulation; never controls a vehicle."""

    def __init__(
        self,
        initial_speed_kph: float = 80.0,
        maximum_speed_kph: float = 80.0,
        deceleration_kph_per_second: float = 18.0,
        recovery_kph_per_second: float = 8.0,
    ) -> None:
        if initial_speed_kph < 0 or maximum_speed_kph <= 0:
            raise ValueError("Vehicle speeds must be non-negative and maximum speed positive.")
        self.maximum_speed_kph = maximum_speed_kph
        self.deceleration = deceleration_kph_per_second
        self.recovery = recovery_kph_per_second
        self.speed_kph = min(initial_speed_kph, maximum_speed_kph)
        self._risk_seconds = 0.0

    def update(self, *, risk_detected: bool, elapsed_seconds: float) -> VehicleSnapshot:
        elapsed = min(max(elapsed_seconds, 0.0), 1.0)
        if risk_detected:
            self._risk_seconds += elapsed
            self.speed_kph = max(0.0, self.speed_kph - self.deceleration * elapsed)
        else:
            self._risk_seconds = 0.0
            self.speed_kph = min(
                self.maximum_speed_kph,
                self.speed_kph + self.recovery * elapsed,
            )
        return VehicleSnapshot(
            speed_kph=self.speed_kph,
            hazards_active=risk_detected,
            hazard_lights_on=risk_detected and int(self._risk_seconds / 0.5) % 2 == 0,
        )
