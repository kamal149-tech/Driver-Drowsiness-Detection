from __future__ import annotations

from types import SimpleNamespace
import unittest

from drowsiness_monitor import (
    LEFT_EYE,
    MOUTH_BOTTOM,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    RIGHT_EYE,
    DriverMonitor,
    VehicleSimulator,
    calculate_ear,
    measure_landmarks,
)


def make_landmarks(left_height: float = 0.20, right_height: float = 0.20, mouth_open: float = 0.10):
    landmarks = [SimpleNamespace(x=0.0, y=0.0) for _ in range(478)]

    def set_eye(indices: tuple[int, ...], offset: float, height: float) -> None:
        points = (
            (offset, 0.0),
            (offset + 0.25, height),
            (offset + 0.75, height),
            (offset + 1.0, 0.0),
            (offset + 0.75, -height),
            (offset + 0.25, -height),
        )
        for index, (x, y) in zip(indices, points):
            landmarks[index] = SimpleNamespace(x=x, y=y)

    set_eye(LEFT_EYE, 0.0, left_height)
    set_eye(RIGHT_EYE, 2.0, right_height)
    landmarks[MOUTH_LEFT] = SimpleNamespace(x=4.0, y=0.0)
    landmarks[MOUTH_RIGHT] = SimpleNamespace(x=5.0, y=0.0)
    landmarks[MOUTH_TOP] = SimpleNamespace(x=4.5, y=0.0)
    landmarks[MOUTH_BOTTOM] = SimpleNamespace(x=4.5, y=mouth_open)
    return landmarks


class LandmarkTests(unittest.TestCase):
    def test_eye_aspect_ratio_uses_eye_height_and_width(self) -> None:
        landmarks = make_landmarks(left_height=0.20)
        self.assertAlmostEqual(calculate_ear(landmarks, LEFT_EYE), 0.40)

    def test_measure_landmarks_returns_both_eyes_and_mouth_ratio(self) -> None:
        metrics = measure_landmarks(make_landmarks(0.20, 0.15, 0.75))
        self.assertAlmostEqual(metrics.left_ear, 0.40)
        self.assertAlmostEqual(metrics.right_ear, 0.30)
        self.assertAlmostEqual(metrics.ear, 0.35)
        self.assertAlmostEqual(metrics.mouth_ratio, 0.75)

    def test_rejects_zero_width_eye(self) -> None:
        landmarks = make_landmarks()
        landmarks[LEFT_EYE[3]] = SimpleNamespace(
            x=landmarks[LEFT_EYE[0]].x,
            y=landmarks[LEFT_EYE[0]].y,
        )
        with self.assertRaisesRegex(ValueError, "Eye width is zero"):
            calculate_ear(landmarks, LEFT_EYE)

    def test_rejects_incomplete_landmarks(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected at least"):
            measure_landmarks(make_landmarks()[:300])

    def test_rejects_eye_index_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly six"):
            calculate_ear(make_landmarks(), RIGHT_EYE[:5])


class DriverMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.monitor = DriverMonitor()

    def update(self, *, ear: float = 0.30, mouth: float = 0.10, elapsed: float = 0.1, face: bool = True):
        return self.monitor.update(
            face_detected=face,
            left_ear=ear if face else None,
            right_ear=ear if face else None,
            mouth_ratio=mouth if face else None,
            elapsed_seconds=elapsed,
        )

    def test_open_eyes_are_alert(self) -> None:
        snapshot = self.update()
        self.assertEqual(snapshot.driver_status, "ALERT")
        self.assertEqual(snapshot.eye_status, "OPEN")
        self.assertEqual(snapshot.warning_level, "NORMAL")
        self.assertFalse(snapshot.alarm_on)

    def test_short_eye_closure_is_a_blink_not_drowsiness(self) -> None:
        snapshot = self.update(ear=0.12, elapsed=0.15)
        self.assertEqual(snapshot.eye_status, "BLINKING")
        self.assertEqual(snapshot.driver_status, "ALERT")
        self.assertFalse(snapshot.alarm_on)
        self.assertEqual(snapshot.drowsy_events, 0)
        self.assertEqual(self.update(ear=0.30).closed_seconds, 0.0)

    def test_prolonged_eye_closure_activates_alarm_once(self) -> None:
        for _ in range(5):
            snapshot = self.update(ear=0.12, elapsed=0.25)
        self.assertEqual(snapshot.driver_status, "DROWSY")
        self.assertEqual(snapshot.eye_status, "PROLONGED CLOSURE")
        self.assertTrue(snapshot.alarm_on)
        self.assertEqual(snapshot.drowsy_events, 1)
        self.assertGreaterEqual(snapshot.drowsy_seconds, 0.25)
        self.update(ear=0.12, elapsed=0.25)
        self.assertEqual(self.update(ear=0.12).drowsy_events, 1)

    def test_recovery_rearms_drowsy_event_counter(self) -> None:
        for _ in range(5):
            snapshot = self.update(ear=0.10, elapsed=0.25)
        self.assertEqual(snapshot.drowsy_events, 1)
        self.update(ear=0.30)
        for _ in range(5):
            snapshot = self.update(ear=0.10, elapsed=0.25)
        self.assertEqual(snapshot.drowsy_events, 2)

    def test_yawn_is_caution_without_drowsiness_alarm(self) -> None:
        snapshot = self.update(mouth=0.75)
        self.assertTrue(snapshot.yawning)
        self.assertEqual(snapshot.attention_status, "YAWNING")
        self.assertEqual(snapshot.warning_level, "CAUTION")
        self.assertFalse(snapshot.alarm_on)

    def test_face_absence_escalates_to_alarm_then_recovers(self) -> None:
        initial_absence = self.update(face=False, elapsed=1.0)
        self.assertEqual(initial_absence.driver_status, "ALERT")
        self.assertEqual(initial_absence.warning_level, "CAUTION")
        snapshot = self.update(face=False, elapsed=1.0)
        self.assertEqual(snapshot.driver_status, "DROWSY")
        self.assertEqual(snapshot.attention_status, "FACE ABSENT")
        self.assertTrue(snapshot.alarm_on)
        self.assertEqual(snapshot.drowsy_events, 1)
        self.assertFalse(self.update(face=True).alarm_on)

    def test_negative_elapsed_time_does_not_reduce_counters(self) -> None:
        snapshot = self.update(ear=0.10, elapsed=-1.0)
        self.assertEqual(snapshot.closed_seconds, 0.0)


class VehicleSimulatorTests(unittest.TestCase):
    def test_risk_reduces_speed_and_flashes_hazards(self) -> None:
        simulator = VehicleSimulator()
        first = simulator.update(risk_detected=True, elapsed_seconds=0.5)
        second = simulator.update(risk_detected=True, elapsed_seconds=0.5)
        self.assertEqual(first.speed_kph, 71.0)
        self.assertTrue(first.hazards_active)
        self.assertFalse(first.hazard_lights_on)
        self.assertEqual(second.speed_kph, 62.0)
        self.assertTrue(second.hazard_lights_on)

    def test_alert_recovers_simulated_speed_and_turns_hazards_off(self) -> None:
        simulator = VehicleSimulator()
        simulator.update(risk_detected=True, elapsed_seconds=1.0)
        recovered = simulator.update(risk_detected=False, elapsed_seconds=0.5)
        self.assertEqual(recovered.speed_kph, 66.0)
        self.assertFalse(recovered.hazards_active)
        self.assertFalse(recovered.hazard_lights_on)

    def test_speed_is_bounded(self) -> None:
        simulator = VehicleSimulator(initial_speed_kph=1.0)
        self.assertEqual(
            simulator.update(risk_detected=True, elapsed_seconds=1.0).speed_kph,
            0.0,
        )
        self.assertEqual(
            simulator.update(risk_detected=False, elapsed_seconds=1.0).speed_kph,
            8.0,
        )


if __name__ == "__main__":
    unittest.main()
