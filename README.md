# Driver Guard — Driver Drowsiness Detection

A local Python desktop application that monitors eye closure, yawning, and face presence using OpenCV and MediaPipe Face Mesh. The Tkinter dashboard shows the camera preview, live detection values, warning state, alarm status, and a **visual-only** simulated vehicle response.

> **Safety notice:** This is a demonstration aid, not a medical or safety-certified device. It is not a substitute for rest, safe driving, or a certified driver-monitoring system. Simulated speed and hazard indicators are local UI values only; this project has no vehicle connection or control capability.

## Project structure

```text
driver drowsiness/
├── driver drowsiness.py       # Application entry point
├── dashboard.py               # Tkinter UI, webcam worker, and Pygame alarm
├── drowsiness_monitor.py      # EAR, yawn, attention, and vehicle simulation logic
├── alarm.wav                  # 1-second, 16-bit PCM alarm loop
├── requirements.txt
├── README.md
├── tests/
│   └── test_drowsiness_monitor.py
└── screenshots/               # Generated demo screenshots (see below)
```

## Requirements

- Windows 10/11 and Python 3.10–3.12 (tested with Python 3.12.5)
- A webcam for live detection
- A working audio output device for the alarm

## Install and run

Open PowerShell in this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python ".\driver drowsiness.py"
```

Allow webcam access when Windows asks. Select **Start Detection** to open the webcam. Center your face in the preview; the GUI displays eye aspect ratio (EAR), eye and face indicators, yawning status, drowsiness events and duration, alarm state, and the simulated safety response. Select **Stop** to release the webcam; **Exit** closes the app.

The alarm starts on prolonged eye closure (1.2 seconds) or face absence (2 seconds), and stops when the risk condition clears. A short eye closure is treated as a blink. Yawning is shown as a caution. The EAR and mouth-ratio thresholds are configurable in `drowsiness_monitor.py`.

The simulated speed starts at 80 km/h, decreases during an alarm, and recovers after the risk clears. Hazard lights flash during the simulated risk response. These values do not read from or send commands to a real vehicle.

## Camera / MediaPipe check

Run a short, bounded camera and landmark test without opening the GUI:

```powershell
python ".\driver drowsiness.py" --camera-smoke-test
```

This reports how many frames had a face with valid eye and mouth landmarks. A count of zero can mean no face was visible during the check; it is not proof that the camera is broken.

## Demo mode and screenshots

Demo mode opens the same dashboard with clearly labelled synthetic face and metric data. Use its scenario selector to exercise normal, prolonged eye closure, yawning, and face-absence states without opening the camera:

```powershell
python ".\driver drowsiness.py" --demo
```

To capture five screenshots of the rendered demo application window and exit:

```powershell
python ".\driver drowsiness.py" --capture-demo-screenshots
```

Screenshots are saved under `screenshots/`. They show the **demo UI and simulated detection values**, not genuine camera detections. In screenshot-capture mode audio playback is muted; live and interactive demo modes use the Pygame alarm when it is available.

### Screenshot gallery

These are captures of the actual dashboard window with its explicit demo-only synthetic feed:

![Normal driver detection demo](screenshots/normal-driver-detection.png)
![Drowsiness detected demo](screenshots/drowsiness-detected.png)
![Alarm active demo](screenshots/alarm-activated.png)
![Yawning detected demo](screenshots/yawning-detected.png)
![Professional dashboard demo](screenshots/professional-dashboard.png)

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover EAR and mouth-ratio measurement, invalid landmark data, blink versus prolonged closure, drowsiness event counting, face-absence alarms, yawning cautions, and the simulated speed/hazard behavior.

## Troubleshooting

- **Camera cannot open:** Close other apps using the camera and check Windows camera privacy permissions. The app allows only one detection worker at a time.
- **Face not detected:** Improve lighting, face the camera, and keep the full face in view. Detection is performed on live frames; screenshots in demo mode do not verify camera accuracy.
- **Alarm unavailable:** Check that Windows has an audio output device enabled. The dashboard reports audio initialization errors rather than claiming the alarm is active.
- **MediaPipe graph parse errors:** Reinstall the pinned compatible dependencies with `python -m pip install -r requirements.txt`.
