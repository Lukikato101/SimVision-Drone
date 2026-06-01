# Pymverse Drone Computer Vision Missions

Computer vision drone-control missions built with **PySimverse**, **OpenCV**, and **MediaPipe**. The project demonstrates real-time perception pipelines for simulated drone control: keyboard flight, image capture, hand tracking, pose-based jump detection, color detection, and autonomous line following.

## Highlights

- **Real-time drone control** through PySimverse RC commands.
- **MediaPipe Tasks integration** for hand and body pose landmark detection.
- **OpenCV perception pipelines** for green-object detection and dark-line following.
- **Safety-first control loops** with hover/landing cleanup in `finally` blocks.
- **Production-oriented mission scripts** with smoothing, fail-safe behavior, and clear debug overlays.

## Project Structure

```text
.
├── models/
│   ├── hand_landmarker.task
│   └── pose_landmarker.task
├── templates/
│   ├── body_follower_mediapipe.py
│   ├── color_detection.py
│   ├── drone_video_stream.py
│   ├── first_flight.py
│   ├── hand_gesture_mediapipe.py
│   ├── keyboard_control.py
│   └── rc_control.py
├── mision1_garage.py
├── mision2_image_capture.py
├── mission3_hand_gesture.py
├── mision4_body_follower.py
├── mission5_line_follower.py
├── requirements.txt
└── README.md
```

## Missions

| File | Description |
| --- | --- |
| `mision1_garage.py` | Basic scripted drone movement mission. |
| `mision2_image_capture.py` | Keyboard drone control with screenshot capture. |
| `mission3_hand_gesture.py` | Hand-position based left/right drone control using MediaPipe. |
| `mision4_body_follower.py` | Pose-based jump detection using ankle-to-hip height analysis. |
| `mission5_line_follower.py` | Autonomous line follower using drone camera, ROI masking, contour filtering, PID steering, and lost-line recovery. |
| `templates/color_detection.py` | Green-color detection from the PySimverse drone camera. |
| `templates/body_follower_mediapipe.py` | Body follower template using MediaPipe Pose Landmarker. |
| `templates/hand_gesture_mediapipe.py` | Drone camera stream with hand landmark overlay. |

## Requirements

- Python 3.10+ recommended.
- PySimverse simulator running before mission scripts are started.
- A working OpenCV display environment.
- MediaPipe task models inside `models/`.

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If `python` is not available on PATH, use the full interpreter path from your Python installation.

## MediaPipe Models

This repository expects these model files:

```text
models/hand_landmarker.task
models/pose_landmarker.task
```

They are used by the MediaPipe hand and pose missions. If a model is missing, the related script exits with a clear error message.

## How To Run

Start the PySimverse drone simulator first. Then run one mission at a time:

```powershell
.\.venv\Scripts\python.exe mission5_line_follower.py
```

Useful examples:

```powershell
.\.venv\Scripts\python.exe templates\keyboard_control.py
.\.venv\Scripts\python.exe templates\color_detection.py
.\.venv\Scripts\python.exe mission3_hand_gesture.py
.\.venv\Scripts\python.exe mision4_body_follower.py
```

Only run one drone-control script at a time. PySimverse uses ZMQ ports, so running multiple scripts can cause an `Address in use` error.

## Controls

Common controls in interactive missions:

| Key | Action |
| --- | --- |
| `W` / `S` | Move forward / backward |
| `A` / `D` | Move left / right |
| `R` / `F` | Move up / down |
| `Q` / `E` | Yaw left / right |
| `Space` | Hover |
| `Z` | Capture screenshot, where supported |
| `Esc` or `X` | Land and exit |

## Technical Notes

### Line follower

`mission5_line_follower.py` is designed for a dark line on a lighter floor. The pipeline:

1. Crops the lower half of the drone camera frame as the region of interest.
2. Converts ROI to grayscale and applies fixed plus adaptive thresholding.
3. Uses morphology to remove noise and close gaps.
4. Selects the strongest line-like contour by area and aspect ratio.
5. Uses PID control for lateral correction and yaw alignment.
6. Hovers briefly when the line is lost, then searches in the last known direction.

Tune these constants if the environment changes:

```python
FORWARD_SPEED
ROI_TOP_RATIO
MIN_LINE_AREA
LINE_THRESHOLD
CENTER_KP
ANGLE_KP
```

### Jump detection

`mision4_body_follower.py` detects a jump by comparing ankle height against hip height, normalized by body height. This is more robust than checking only one landmark because it tracks the relative body pose instead of raw pixel position.

## Quality Checks

Compile all project scripts without touching `.venv`:

```powershell
Get-ChildItem -Path . -Recurse -Filter *.py |
  Where-Object { $_.FullName -notlike '*\.venv\*' } |
  ForEach-Object { .\.venv\Scripts\python.exe -m py_compile $_.FullName }
```

## Recruiter-Focused Summary

This project shows practical robotics software skills:

- Computer vision pipelines built from raw camera frames.
- Real-time drone command loops with safety cleanup.
- PID-style control for autonomous behavior.
- Integration of ML landmark detection into control decisions.
- Debug overlays and tunable constants for field testing.

## Safety

These scripts are intended for a simulator environment. If adapted to real drones, add hardware-specific safety limits, emergency stop handling, geofencing, battery checks, and manual override validation before flight.

