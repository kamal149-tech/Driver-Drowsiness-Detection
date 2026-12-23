"""Tkinter dashboard and camera worker for the driver drowsiness application."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageGrab, ImageTk

from drowsiness_monitor import (
    LEFT_EYE,
    RIGHT_EYE,
    DriverMonitor,
    DriverSnapshot,
    VehicleSimulator,
    measure_landmarks,
)


LOGGER = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent
ALARM_PATH = PROJECT_DIR / "alarm.wav"

BACKGROUND = "#0b1220"
PANEL = "#121c2d"
PANEL_RAISED = "#18253a"
TEXT = "#eef4fb"
MUTED = "#91a0b7"
GREEN = "#3dd598"
YELLOW = "#f4c95d"
RED = "#ff5d6c"
BLUE = "#68a7ff"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

SCENARIOS = {
    "Normal / alert": "normal",
    "Prolonged eye closure": "drowsy",
    "Yawning": "yawning",
    "Face absent": "face_absent",
}


@dataclass(frozen=True)
class FrameOutput:
    frame: Any | None
    snapshot: DriverSnapshot | None
    error: str | None = None


class AlarmController:
    """Manage a looping Pygame alarm and retain audio-device errors for display."""

    def __init__(self) -> None:
        self.error: str | None = None
        self._active = False
        self._owns_mixer = False
        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init()
                self._owns_mixer = True
            pygame.mixer.music.load(str(ALARM_PATH))
        except pygame.error as exc:
            self.error = str(exc)
            LOGGER.exception("Unable to initialize the alarm audio.")

    @property
    def available(self) -> bool:
        return self.error is None

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        if not self.available or active == self._active:
            return
        try:
            if active:
                pygame.mixer.music.play(loops=-1)
            else:
                pygame.mixer.music.stop()
            self._active = active
        except pygame.error as exc:
            self.error = str(exc)
            self._active = False
            LOGGER.exception("Unable to update alarm playback.")

    def close(self) -> None:
        if self.available:
            self.set_active(False)
        if self._owns_mixer and pygame.mixer.get_init() is not None:
            pygame.mixer.quit()


class CameraWorker(threading.Thread):
    """Own one webcam and FaceMesh instance; deliver only the latest frame."""

    def __init__(
        self,
        output: queue.Queue[FrameOutput],
        camera_index: int = 0,
    ) -> None:
        super().__init__(name="drowsiness-camera", daemon=True)
        self.output = output
        self.camera_index = camera_index
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def _publish(self, message: FrameOutput) -> None:
        try:
            self.output.put_nowait(message)
        except queue.Full:
            try:
                self.output.get_nowait()
            except queue.Empty:
                pass
            try:
                self.output.put_nowait(message)
            except queue.Full:
                LOGGER.debug("Dropping a camera update because the UI queue is full.")

    @staticmethod
    def _draw_overlay(frame: Any, landmarks: Any, snapshot: DriverSnapshot) -> None:
        height, width = frame.shape[:2]
        for indices, eye_ear in (
            (LEFT_EYE, snapshot.left_ear),
            (RIGHT_EYE, snapshot.right_ear),
        ):
            color = GREEN if eye_ear is not None and eye_ear >= 0.21 else YELLOW
            points = [
                (int(landmarks[index].x * width), int(landmarks[index].y * height))
                for index in indices
            ]
            cv2.polylines(
                frame,
                [np.asarray(points, dtype=np.int32)],
                True,
                tuple(int(color[index : index + 2], 16) for index in (5, 3, 1)),
                2,
                cv2.LINE_AA,
            )

        cv2.rectangle(frame, (12, 12), (282, 85), (12, 18, 32), -1)
        ear_text = "--" if snapshot.ear is None else f"{snapshot.ear:.3f}"
        status_color = (70, 213, 149) if snapshot.driver_status == "ALERT" else (108, 93, 255)
        cv2.putText(frame, f"EAR: {ear_text}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (238, 244, 251), 2)
        cv2.putText(
            frame,
            f"{snapshot.driver_status}  |  {snapshot.eye_status}",
            (25, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2,
        )

    def run(self) -> None:
        capture = None
        try:
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not capture.isOpened():
                raise RuntimeError(
                    f"Could not open camera {self.camera_index}. Check camera access and close other apps using it."
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

            monitor = DriverMonitor()
            last_frame_time = time.perf_counter()
            with mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            ) as face_mesh:
                while not self._stop_event.is_set():
                    success, frame = capture.read()
                    if not success or frame is None:
                        raise RuntimeError("The camera stopped returning frames.")

                    frame = cv2.flip(frame, 1)
                    now = time.perf_counter()
                    elapsed = now - last_frame_time
                    last_frame_time = now
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = face_mesh.process(rgb_frame)
                    face_landmarks = (
                        result.multi_face_landmarks[0].landmark
                        if result.multi_face_landmarks
                        else None
                    )

                    if face_landmarks is None:
                        snapshot = monitor.update(
                            face_detected=False,
                            left_ear=None,
                            right_ear=None,
                            mouth_ratio=None,
                            elapsed_seconds=elapsed,
                        )
                    else:
                        measured = measure_landmarks(face_landmarks)
                        snapshot = monitor.update(
                            face_detected=True,
                            left_ear=measured.left_ear,
                            right_ear=measured.right_ear,
                            mouth_ratio=measured.mouth_ratio,
                            elapsed_seconds=elapsed,
                        )
                        self._draw_overlay(frame, face_landmarks, snapshot)

                    self._publish(FrameOutput(frame=frame, snapshot=snapshot))
        except Exception as exc:
            LOGGER.exception("Camera detection stopped unexpectedly.")
            self._publish(FrameOutput(frame=None, snapshot=None, error=str(exc)))
        finally:
            if capture is not None:
                capture.release()


class DriverDashboard:
    def __init__(
        self,
        root: tk.Tk,
        *,
        demo_mode: bool = False,
        capture_screenshots: bool = False,
    ) -> None:
        self.root = root
        self.demo_mode = demo_mode
        self.capture_screenshots = capture_screenshots
        self.worker: CameraWorker | None = None
        self.messages: queue.Queue[FrameOutput] = queue.Queue(maxsize=1)
        self.latest_snapshot: DriverSnapshot | None = None
        self.latest_photo: ImageTk.PhotoImage | None = None
        self.current_image: Image.Image | None = None
        self.indicator_values: dict[str, tk.Label] = {}
        self.demo_running = False
        self.demo_scenario = "normal"
        self._detection_stopping = False
        self._last_ui_time = time.perf_counter()
        self._last_scenario_change = 0.0
        self.vehicle = VehicleSimulator()
        self.alarm = AlarmController()

        root.title("Driver Guard | Drowsiness Monitoring")
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        window_width = min(1380, max(1120, screen_width - 80))
        window_height = min(860, max(740, screen_height - 100))
        root.geometry(f"{window_width}x{window_height}+20+20")
        root.minsize(min(1120, window_width), min(740, window_height))
        root.configure(bg=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.exit_application)
        self._build_ui()
        self._show_placeholder()
        self._set_running(False)
        self.root.after(50, self._poll)
        if self.capture_screenshots:
            self.root.after(700, self._capture_demo_screenshots)

    def _build_ui(self) -> None:
        shell = tk.Frame(self.root, bg=BACKGROUND, padx=24, pady=18)
        shell.pack(fill="both", expand=True)
        shell.grid_columnconfigure(0, weight=7, minsize=640)
        shell.grid_columnconfigure(1, weight=3, minsize=320)
        shell.grid_rowconfigure(1, weight=1)

        header = tk.Frame(shell, bg=BACKGROUND)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        tk.Label(
            header,
            text="DRIVER GUARD",
            font=("Segoe UI", 22, "bold"),
            fg=TEXT,
            bg=BACKGROUND,
        ).pack(side="left")
        tk.Label(
            header,
            text="REAL-TIME ATTENTION MONITOR",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg=BACKGROUND,
        ).pack(side="left", padx=(14, 0), pady=(8, 0))
        mode_text = "SIMULATION MODE · NO CAMERA / NO VEHICLE CONTROL" if self.demo_mode else "LOCAL CAMERA · VEHICLE RESPONSE IS SIMULATED"
        self.mode_label = tk.Label(
            header,
            text=mode_text,
            font=("Segoe UI", 9, "bold"),
            fg=YELLOW if self.demo_mode else GREEN,
            bg=PANEL,
            padx=12,
            pady=8,
        )
        self.mode_label.pack(side="right")

        left = tk.Frame(shell, bg=BACKGROUND)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        camera_header = tk.Frame(left, bg=PANEL, padx=16, pady=11)
        camera_header.grid(row=0, column=0, sticky="ew")
        tk.Label(
            camera_header,
            text="LIVE CAMERA FEED" if not self.demo_mode else "SIMULATED CAMERA PREVIEW",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT,
            bg=PANEL,
        ).pack(side="left")
        self.camera_state_label = tk.Label(
            camera_header,
            text="●  STOPPED",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg=PANEL,
        )
        self.camera_state_label.pack(side="right")

        video_shell = tk.Frame(left, bg=PANEL, padx=8, pady=8)
        video_shell.grid(row=1, column=0, sticky="nsew")
        video_shell.grid_rowconfigure(0, weight=1)
        video_shell.grid_columnconfigure(0, weight=1)
        self.video_label = tk.Label(video_shell, bg="#080d16", bd=0)
        self.video_label.grid(row=0, column=0, sticky="nsew")
        self.video_label.bind("<Configure>", self._resize_current_frame)

        lower = tk.Frame(left, bg=BACKGROUND)
        lower.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        lower.grid_columnconfigure(0, weight=1)
        for column, (title, key) in enumerate(
            (
                ("FACE", "face"),
                ("LEFT EYE", "left_eye"),
                ("RIGHT EYE", "right_eye"),
                ("EYE STATUS", "eye_status"),
            )
        ):
            lower.grid_columnconfigure(column, weight=1)
            card = self._card(lower, title, column)
            self.indicator_values[key] = tk.Label(
                card,
                text="—",
                font=("Segoe UI", 12, "bold"),
                fg=MUTED,
                bg=PANEL,
            )
            self.indicator_values[key].pack(anchor="w", padx=12, pady=(0, 10))

        controls = tk.Frame(left, bg=BACKGROUND)
        controls.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        self.start_button = self._button(controls, "▶  START DETECTION", GREEN, self.start_detection)
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = self._button(controls, "■  STOP", PANEL_RAISED, self.stop_detection)
        self.stop_button.pack(side="left", padx=8)
        self.exit_button = self._button(controls, "EXIT", "#4b2734", self.exit_application)
        self.exit_button.pack(side="right")

        if self.demo_mode:
            self.demo_choice = tk.StringVar(value="Normal / alert")
            scenario_picker = tk.Frame(left, bg=BACKGROUND)
            scenario_picker.grid(row=4, column=0, sticky="w", pady=(11, 0))
            tk.Label(
                scenario_picker,
                text="Demo scenario:",
                font=("Segoe UI", 9),
                fg=MUTED,
                bg=BACKGROUND,
            ).pack(side="left", padx=(0, 8))
            selector = ttk.Combobox(
                scenario_picker,
                textvariable=self.demo_choice,
                values=tuple(SCENARIOS),
                state="readonly",
                width=27,
            )
            selector.pack(side="left")
            selector.bind("<<ComboboxSelected>>", self._demo_selection_changed)

        self._build_sidebar(shell)

    def _build_sidebar(self, shell: tk.Frame) -> None:
        sidebar = tk.Frame(shell, bg=BACKGROUND)
        sidebar.grid(row=1, column=1, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        status_card = tk.Frame(sidebar, bg=PANEL, padx=17, pady=16)
        status_card.grid(row=0, column=0, sticky="ew", pady=(0, 11))
        tk.Label(status_card, text="DRIVER STATUS", font=("Segoe UI", 9, "bold"), fg=MUTED, bg=PANEL).pack(anchor="w")
        self.driver_status_label = tk.Label(
            status_card,
            text="WAITING",
            font=("Segoe UI", 27, "bold"),
            fg=MUTED,
            bg=PANEL,
        )
        self.driver_status_label.pack(anchor="w", pady=(6, 2))
        self.attention_label = tk.Label(
            status_card,
            text="Start detection to begin",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=PANEL,
        )
        self.attention_label.pack(anchor="w")

        metrics = tk.Frame(sidebar, bg=BACKGROUND)
        metrics.grid(row=1, column=0, sticky="ew", pady=(0, 11))
        metrics.grid_columnconfigure(0, weight=1)
        metrics.grid_columnconfigure(1, weight=1)
        self.metric_values: dict[str, tk.Label] = {}
        self._metric_card(metrics, "AVERAGE EAR", "ear", 0, 0, "—")
        self._metric_card(metrics, "DROWSY EVENTS", "events", 0, 1, "0")
        self._metric_card(metrics, "DROWSY TIME", "drowsy_time", 1, 0, "0.0 s")
        self._metric_card(metrics, "MOUTH RATIO", "mouth", 1, 1, "—")

        alerts = tk.Frame(sidebar, bg=PANEL, padx=16, pady=14)
        alerts.grid(row=2, column=0, sticky="ew", pady=(0, 11))
        tk.Label(alerts, text="ALERTS & ATTENTION", font=("Segoe UI", 9, "bold"), fg=MUTED, bg=PANEL).pack(anchor="w")
        alert_rows = tk.Frame(alerts, bg=PANEL)
        alert_rows.pack(fill="x", pady=(12, 0))
        self.alarm_value = self._alert_row(alert_rows, "Alarm", "alarm", "OFF")
        self.yawn_value = self._alert_row(alert_rows, "Yawning", "yawning", "NO")
        self.face_absence_value = self._alert_row(alert_rows, "Face presence", "face_absence", "WAITING")

        vehicle = tk.Frame(sidebar, bg=PANEL, padx=16, pady=14)
        vehicle.grid(row=3, column=0, sticky="ew", pady=(0, 11))
        tk.Label(vehicle, text="SAFE-RESPONSE SIMULATOR", font=("Segoe UI", 9, "bold"), fg=MUTED, bg=PANEL).pack(anchor="w")
        tk.Label(vehicle, text="SIMULATION ONLY · NOT CONNECTED TO A VEHICLE", font=("Segoe UI", 8, "bold"), fg=YELLOW, bg=PANEL).pack(anchor="w", pady=(4, 10))
        speed_row = tk.Frame(vehicle, bg=PANEL)
        speed_row.pack(fill="x")
        tk.Label(speed_row, text="Simulated speed", font=("Segoe UI", 10), fg=TEXT, bg=PANEL).pack(side="left")
        self.speed_value = tk.Label(speed_row, text="80 km/h", font=("Segoe UI", 13, "bold"), fg=GREEN, bg=PANEL)
        self.speed_value.pack(side="right")
        hazard_row = tk.Frame(vehicle, bg=PANEL)
        hazard_row.pack(fill="x", pady=(10, 0))
        tk.Label(hazard_row, text="Hazard lights", font=("Segoe UI", 10), fg=TEXT, bg=PANEL).pack(side="left")
        self.hazard_value = tk.Label(hazard_row, text="OFF", font=("Segoe UI", 10, "bold"), fg=MUTED, bg=PANEL)
        self.hazard_value.pack(side="right")
        self.simulation_caption = tk.Label(
            vehicle,
            text="Speed reduction and hazards are visual-only simulation.",
            font=("Segoe UI", 8),
            fg=MUTED,
            bg=PANEL,
            wraplength=300,
            justify="left",
        )
        self.simulation_caption.pack(anchor="w", pady=(10, 0))

        self.notice_label = tk.Label(
            sidebar,
            text="Ready. Position your face in the camera view.",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BACKGROUND,
            wraplength=330,
            justify="left",
            anchor="w",
        )
        self.notice_label.grid(row=4, column=0, sticky="ew", pady=(2, 0))

    def _card(self, parent: tk.Frame, title: str, column: int) -> tk.Frame:
        card = tk.Frame(parent, bg=PANEL, padx=2, pady=0)
        card.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 5, 5))
        tk.Label(card, text=title, font=("Segoe UI", 8, "bold"), fg=MUTED, bg=PANEL).pack(anchor="w", padx=12, pady=(9, 3))
        return card

    def _metric_card(
        self,
        parent: tk.Frame,
        title: str,
        key: str,
        row: int,
        column: int,
        initial_value: str,
    ) -> None:
        card = tk.Frame(parent, bg=PANEL, padx=12, pady=11)
        card.grid(row=row, column=column, sticky="ew", padx=(0, 6), pady=(0, 6))
        tk.Label(card, text=title, font=("Segoe UI", 8, "bold"), fg=MUTED, bg=PANEL).pack(anchor="w")
        self.metric_values[key] = tk.Label(
            card,
            text=initial_value,
            font=("Segoe UI", 18, "bold"),
            fg=TEXT,
            bg=PANEL,
        )
        self.metric_values[key].pack(anchor="w", pady=(5, 0))

    @staticmethod
    def _alert_row(parent: tk.Frame, title: str, key: str, initial_value: str) -> tk.Label:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=4)
        tk.Label(row, text=title, font=("Segoe UI", 10), fg=TEXT, bg=PANEL).pack(side="left")
        value = tk.Label(row, text=initial_value, font=("Segoe UI", 9, "bold"), fg=MUTED, bg=PANEL)
        value.pack(side="right")
        return value

    def _button(
        self,
        parent: tk.Frame,
        text: str,
        color: str,
        command: Any,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg=TEXT,
            activebackground=color,
            activeforeground=TEXT,
            disabledforeground="#607087",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            bd=0,
            padx=16,
            pady=11,
            cursor="hand2",
        )

    def _set_running(self, running: bool) -> None:
        if running:
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.camera_state_label.configure(text="●  RUNNING", fg=GREEN)
        else:
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.camera_state_label.configure(text="●  STOPPED", fg=MUTED)

    def start_detection(self) -> None:
        if self.demo_mode:
            self.demo_running = True
            self._set_running(True)
            self._apply_demo_scenario(self.demo_choice.get(), force=True)
            self.notice_label.configure(text="Demo feed active. Scenario data is simulated; no camera is opened.")
            return

        if self.worker is not None:
            if self.worker.is_alive():
                self.notice_label.configure(text="Detection is already running or the camera is still closing.")
                return
            self.worker = None
        while not self.messages.empty():
            try:
                self.messages.get_nowait()
            except queue.Empty:
                break
        self._detection_stopping = False
        self._reset_dashboard_state("Starting webcam and face mesh…", status="WAITING")
        self.worker = CameraWorker(self.messages)
        self.worker.start()
        self._set_running(True)
        self.notice_label.configure(text="Starting webcam and face mesh…")

    def stop_detection(self) -> None:
        if self.demo_mode:
            self.demo_running = False
            self._reset_dashboard_state("Demo stopped.", status="STOPPED")
            self._set_running(False)
            return
        if self.worker is not None:
            self._detection_stopping = True
            self.worker.stop()
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            self._reset_dashboard_state("Stopping camera…", status="STOPPED")
        else:
            self._set_running(False)
            self._reset_dashboard_state("Detection stopped.", status="STOPPED")

    def _demo_selection_changed(self, _event: Any = None) -> None:
        if self.demo_running:
            self._apply_demo_scenario(self.demo_choice.get(), force=True)

    def _apply_demo_scenario(self, label: str, *, force: bool = False) -> None:
        scenario = SCENARIOS[label]
        if not force and scenario == self.demo_scenario:
            return
        self.demo_scenario = scenario
        monitor = DriverMonitor()
        elapsed = 0.1
        if scenario == "normal":
            snapshot = monitor.update(
                face_detected=True,
                left_ear=0.31,
                right_ear=0.30,
                mouth_ratio=0.12,
                elapsed_seconds=elapsed,
            )
        elif scenario == "drowsy":
            for _ in range(5):
                snapshot = monitor.update(
                    face_detected=True,
                    left_ear=0.10,
                    right_ear=0.11,
                    mouth_ratio=0.12,
                    elapsed_seconds=0.25,
                )
        elif scenario == "yawning":
            snapshot = monitor.update(
                face_detected=True,
                left_ear=0.30,
                right_ear=0.29,
                mouth_ratio=0.82,
                elapsed_seconds=elapsed,
            )
        else:
            snapshot = monitor.update(
                face_detected=False,
                left_ear=None,
                right_ear=None,
                mouth_ratio=None,
                elapsed_seconds=elapsed,
            )
        self._accept_output(FrameOutput(self._demo_frame(scenario), snapshot))

    def _demo_frame(self, scenario: str) -> Any:
        frame = np.zeros((480, 640, 3), dtype="uint8")
        frame[:] = (17, 28, 44)
        cv2.ellipse(frame, (320, 246), (126, 160), 0, 0, 360, (188, 157, 125), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (320, 247), (120, 154), 0, 0, 360, (207, 177, 144), -1, cv2.LINE_AA)
        if scenario == "face_absent":
            cv2.rectangle(frame, (0, 0), (640, 480), (18, 28, 44), -1)
            cv2.putText(frame, "NO DRIVER FACE DETECTED", (122, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (108, 180, 255), 2)
        else:
            eye_y = 213
            if scenario == "drowsy":
                cv2.line(frame, (254, eye_y), (292, eye_y), (48, 48, 50), 7, cv2.LINE_AA)
                cv2.line(frame, (349, eye_y), (387, eye_y), (48, 48, 50), 7, cv2.LINE_AA)
            else:
                cv2.ellipse(frame, (273, eye_y), (19, 9), 0, 0, 360, (245, 245, 245), -1, cv2.LINE_AA)
                cv2.ellipse(frame, (368, eye_y), (19, 9), 0, 0, 360, (245, 245, 245), -1, cv2.LINE_AA)
                cv2.circle(frame, (273, eye_y), 6, (46, 61, 81), -1, cv2.LINE_AA)
                cv2.circle(frame, (368, eye_y), 6, (46, 61, 81), -1, cv2.LINE_AA)
            cv2.line(frame, (320, 223), (308, 278), (143, 111, 86), 5, cv2.LINE_AA)
            if scenario == "yawning":
                cv2.ellipse(frame, (320, 321), (25, 35), 0, 0, 360, (70, 44, 51), -1, cv2.LINE_AA)
            else:
                cv2.ellipse(frame, (320, 320), (31, 8), 0, 0, 180, (112, 64, 69), 4, cv2.LINE_AA)
        cv2.rectangle(frame, (14, 14), (233, 48), (9, 14, 24), -1)
        cv2.putText(frame, "SIMULATED FEED - DEMO ONLY", (23, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (244, 201, 93), 1, cv2.LINE_AA)
        return frame

    def _accept_output(self, output: FrameOutput) -> None:
        if self._detection_stopping:
            return
        if output.error:
            self._reset_dashboard_state(f"Detection error: {output.error}", status="ERROR")
            self.notice_label.configure(fg=RED)
            if not self.demo_mode:
                self._set_running(False)
            return
        if output.snapshot is None:
            return
        self.latest_snapshot = output.snapshot
        if output.frame is not None:
            self._show_frame(output.frame)
        self._render_snapshot(output.snapshot)

    def _poll(self) -> None:
        try:
            while True:
                self._accept_output(self.messages.get_nowait())
        except queue.Empty:
            pass

        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            self._detection_stopping = False
            if not self.demo_mode:
                self._set_running(False)

        now = time.perf_counter()
        elapsed = min(max(now - self._last_ui_time, 0.0), 1.0)
        self._last_ui_time = now
        risk = self.latest_snapshot is not None and self.latest_snapshot.alarm_on
        vehicle_state = self.vehicle.update(risk_detected=risk, elapsed_seconds=elapsed)
        self.speed_value.configure(
            text=f"{vehicle_state.speed_kph:0.0f} km/h",
            fg=RED if risk else GREEN,
        )
        if vehicle_state.hazards_active:
            self.hazard_value.configure(
                text="⚠ ON" if vehicle_state.hazard_lights_on else "● ON",
                fg=YELLOW,
            )
        else:
            self.hazard_value.configure(text="OFF", fg=MUTED)
        self.root.after(50, self._poll)

    def _render_snapshot(self, snapshot: DriverSnapshot) -> None:
        risk_color = RED if snapshot.warning_level == "DANGER" else YELLOW if snapshot.warning_level == "CAUTION" else GREEN
        self.driver_status_label.configure(text=snapshot.driver_status, fg=risk_color)
        self.attention_label.configure(
            text=f"{snapshot.warning_level}  ·  {snapshot.attention_status}",
            fg=risk_color,
        )
        self.indicator_values["face"].configure(
            text="DETECTED" if snapshot.face_detected else "ABSENT",
            fg=GREEN if snapshot.face_detected else RED,
        )
        for key, value in (("left_eye", snapshot.left_ear), ("right_eye", snapshot.right_ear)):
            eye_open = value is not None and value >= 0.21
            status = "OPEN" if eye_open else "CLOSED" if value is not None else "—"
            color = GREEN if eye_open else YELLOW if value is not None else MUTED
            self.indicator_values[key].configure(text=status, fg=color)
        self.indicator_values["eye_status"].configure(text=snapshot.eye_status, fg=risk_color)
        self.metric_values["ear"].configure(text="—" if snapshot.ear is None else f"{snapshot.ear:.3f}")
        self.metric_values["events"].configure(text=str(snapshot.drowsy_events))
        self.metric_values["drowsy_time"].configure(text=f"{snapshot.drowsy_seconds:.1f} s")
        self.metric_values["mouth"].configure(text="—" if snapshot.mouth_ratio is None else f"{snapshot.mouth_ratio:.2f}")

        if self.alarm.available:
            if not self.capture_screenshots:
                self.alarm.set_active(snapshot.alarm_on)
            if snapshot.alarm_on:
                alarm_text = "ACTIVE · DEMO" if self.demo_mode else "ACTIVE"
                alarm_color = RED
            else:
                alarm_text = "OFF"
                alarm_color = GREEN
        else:
            alarm_text = "UNAVAILABLE"
            alarm_color = RED
        self.alarm_value.configure(text=alarm_text, fg=alarm_color)
        self.yawn_value.configure(
            text="DETECTED" if snapshot.yawning else "NO",
            fg=YELLOW if snapshot.yawning else GREEN,
        )
        face_text = "DETECTED" if snapshot.face_detected else "NOT DETECTED"
        self.face_absence_value.configure(
            text=face_text,
            fg=GREEN if snapshot.face_detected else YELLOW if not snapshot.alarm_on else RED,
        )
        if snapshot.alarm_on:
            self.notice_label.configure(
                text="Drowsiness / prolonged face absence detected. Alarm and simulated safety response are active.",
                fg=RED,
            )
        elif snapshot.yawning:
            self.notice_label.configure(text="Yawning detected. Take a break if you feel tired.", fg=YELLOW)
        elif snapshot.warning_level == "CAUTION":
            self.notice_label.configure(text="Eyes are closing. Keep your attention on the road.", fg=YELLOW)
        elif snapshot.face_detected:
            self.notice_label.configure(text="Face and eyes detected. Monitoring attention.", fg=GREEN)

    def _reset_dashboard_state(self, notice: str, *, status: str) -> None:
        self.latest_snapshot = None
        self.vehicle = VehicleSimulator()
        self.alarm.set_active(False)
        self.driver_status_label.configure(text=status, fg=MUTED)
        self.attention_label.configure(text="Detection is not running", fg=MUTED)
        for key in ("face", "left_eye", "right_eye", "eye_status"):
            self.indicator_values[key].configure(text="—", fg=MUTED)
        for key, value in (
            ("ear", "—"),
            ("events", "0"),
            ("drowsy_time", "0.0 s"),
            ("mouth", "—"),
        ):
            self.metric_values[key].configure(text=value)
        self.alarm_value.configure(
            text="OFF" if self.alarm.available else "UNAVAILABLE",
            fg=GREEN if self.alarm.available else RED,
        )
        self.yawn_value.configure(text="NO", fg=GREEN)
        self.face_absence_value.configure(text="WAITING", fg=MUTED)
        self.speed_value.configure(text="80 km/h", fg=GREEN)
        self.hazard_value.configure(text="OFF", fg=MUTED)
        self.notice_label.configure(text=notice, fg=MUTED)

    def _show_placeholder(self) -> None:
        width, height = 640, 480
        image = Image.new("RGB", (width, height), "#101a29")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((width // 2 - 43, height // 2 - 72, width // 2 + 43, height // 2 + 1), radius=35, outline="#607087", width=4)
        draw.arc((width // 2 - 69, height // 2 - 7, width // 2 + 69, height // 2 + 95), 185, 355, fill="#607087", width=4)
        draw.text((width // 2 - 145, height // 2 + 118), "Camera preview will appear here", fill="#c0cad8")
        self._show_pil_image(image)

    def _show_frame(self, frame: Any) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        self._show_pil_image(image)

    def _show_pil_image(self, image: Image.Image) -> None:
        self.current_image = image
        target_width = max(self.video_label.winfo_width(), 320)
        target_height = max(self.video_label.winfo_height(), 240)
        ratio = min(target_width / image.width, target_height / image.height)
        size = (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
        resized = image.resize(size, Image.Resampling.LANCZOS)
        self.latest_photo = ImageTk.PhotoImage(resized)
        self.video_label.configure(image=self.latest_photo)

    def _resize_current_frame(self, _event: Any = None) -> None:
        if self.current_image is None:
            self._show_placeholder()
        else:
            self._show_pil_image(self.current_image)

    def _capture_demo_screenshots(self) -> None:
        if not self.demo_mode:
            return
        self.start_detection()
        sequence = (
            ("normal-driver-detection.png", "Normal / alert"),
            ("drowsiness-detected.png", "Prolonged eye closure"),
            ("alarm-activated.png", "Prolonged eye closure"),
            ("yawning-detected.png", "Yawning"),
            ("professional-dashboard.png", "Normal / alert"),
        )
        destination = PROJECT_DIR / "screenshots"
        destination.mkdir(exist_ok=True)

        def capture_at(index: int) -> None:
            if index >= len(sequence):
                self.stop_detection()
                self.root.after(250, self.exit_application)
                return
            filename, scenario_label = sequence[index]
            self.demo_choice.set(scenario_label)
            self._apply_demo_scenario(scenario_label, force=True)
            self.root.update_idletasks()
            self.root.update()
            try:
                screen = ImageGrab.grab()
                scale_x = screen.width / self.root.winfo_screenwidth()
                scale_y = screen.height / self.root.winfo_screenheight()
                bounds = (
                    round(self.root.winfo_rootx() * scale_x),
                    round(self.root.winfo_rooty() * scale_y),
                    round((self.root.winfo_rootx() + self.root.winfo_width()) * scale_x),
                    round((self.root.winfo_rooty() + self.root.winfo_height()) * scale_y),
                )
                screen.crop(bounds).save(destination / filename)
                LOGGER.info("Saved screenshot: %s", destination / filename)
            except OSError as exc:
                LOGGER.exception("Unable to capture application screenshot.")
                self.notice_label.configure(text=f"Screenshot capture failed: {exc}", fg=RED)
            self.root.after(900, lambda: capture_at(index + 1))

        self.root.after(500, lambda: capture_at(0))

    def exit_application(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=1.0)
        self.demo_running = False
        self.alarm.close()
        self.root.destroy()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def run_camera_smoke_test(camera_index: int = 0, frame_limit: int = 45) -> int:
    """Check webcam access and run real FaceMesh inference for a bounded sample."""
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        print(f"ERROR: camera {camera_index} could not be opened.")
        capture.release()
        return 1

    detected = 0
    processed = 0
    try:
        with mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        ) as face_mesh:
            for _ in range(frame_limit):
                success, frame = capture.read()
                if not success or frame is None:
                    print("ERROR: webcam stopped returning frames.")
                    return 1
                result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                processed += 1
                if result.multi_face_landmarks:
                    try:
                        measure_landmarks(result.multi_face_landmarks[0].landmark)
                        detected += 1
                    except ValueError as exc:
                        print(f"ERROR: invalid face landmarks: {exc}")
                        return 1
    except Exception:
        LOGGER.exception("Webcam / FaceMesh smoke test failed.")
        return 1
    finally:
        capture.release()

    print(f"Camera opened and processed {processed} frames.")
    print(f"Face + eye/mouth landmarks detected: {detected}/{processed} frames.")
    if detected == 0:
        print("No face was visible during the check; present your face to verify live landmark detection.")
    return 0


def run_application(*, demo_mode: bool = False, capture_screenshots: bool = False) -> None:
    _configure_logging()
    root = tk.Tk()
    DriverDashboard(
        root,
        demo_mode=demo_mode,
        capture_screenshots=capture_screenshots,
    )
    root.mainloop()
