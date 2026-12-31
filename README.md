# GuardWatch

**Computer Vision-Based Drowsiness and Inactivity Monitoring**

GuardWatch is a Python-based computer vision prototype designed to monitor detected individuals through a live camera feed and identify visual indicators associated with drowsiness and prolonged inactivity.

The system combines object detection, facial landmark analysis, eye-state estimation, head-pose estimation, and temporal signal processing to classify monitoring states and trigger alerts.

## Overview

Drowsiness and prolonged inactivity can be difficult to identify through a single visual observation. GuardWatch approaches this problem by combining multiple visual signals and analyzing how they evolve over time.

Rather than relying on a single detection, the system evaluates eye closure, head orientation, and movement patterns to distinguish between normal activity, inactivity, prolonged eye closure, and potential sleeping states.

## Key Features

- **Person Detection:** Uses YOLO to detect people in incoming camera frames.
- **Person Tracking:** Maintains individual tracking IDs across consecutive frames using center-point distance matching.
- **Facial Landmark Detection:** Uses MediaPipe Face Landmarker to extract facial landmarks.
- **Eye Aspect Ratio (EAR):** Estimates eye openness from facial landmarks.
- **Adaptive Calibration:** Learns an initial EAR baseline and derives a personalized eye-closure threshold.
- **PERCLOS Estimation:** Tracks the proportion of eye-closed observations within a rolling time window.
- **Head-Pose Estimation:** Uses facial landmarks and OpenCV's `solvePnP` to estimate head orientation.
- **Inactivity Detection:** Monitors changes in tracked person positions over time.
- **State-Based Monitoring:** Combines visual indicators into monitoring states.
- **Alert System:** Plays an audio alert when the system identifies a potential sleeping state.
- **Event Logging:** Records state transitions and monitoring events.
- **Evidence Capture:** Saves image frames associated with detected events.

## Monitoring Logic

GuardWatch combines several signals to evaluate the observed state.

| Signal | Purpose |
|---|---|
| YOLO Detection | Identifies people in the camera frame |
| Center-Point Tracking | Maintains tracking IDs between frames |
| EAR | Estimates whether the eyes are closed |
| PERCLOS | Measures the proportion of closed-eye observations over a rolling window |
| Head Pose | Estimates head orientation, including downward head movement |
| Inactivity Duration | Measures how long a tracked person remains nearly stationary |

### Monitoring States

The current implementation uses four monitoring states:

- **NORMAL:** No monitored condition has been identified.
- **HAREKETSIZ:** Prolonged inactivity has been detected.
- **GOZ_KAPALI:** Eye closure or downward head orientation has exceeded the configured duration.
- **UYUYOR:** A combined condition involving prolonged eye closure and inactivity has been detected.

These states represent visual heuristics, not a medical diagnosis.

## Technology Stack

| Technology | Role |
|---|---|
| Python | Main application logic |
| YOLO (Ultralytics) | Person detection |
| MediaPipe | Facial landmark detection |
| OpenCV | Image processing, camera handling, and head-pose estimation |
| NumPy | Numerical calculations |
| Pygame | Audio alerts |
| Threading | Background camera reading and event-frame saving |
| Pytest | Testing framework |

## Project Structure

```text
guardwatch_f/
│
├── guardwatch.py       # Main monitoring application
├── my_guardwatch.py    # Earlier implementation
├── signals.py          # Signal-processing and estimation utilities
├── config.json         # Runtime configuration
├── requirements.txt    # Python dependencies
│
├── tests/              # Test suite
│
├── yolo26n.pt          # YOLO model weights
├── yolov8n.pt          # Additional YOLO model weights
├── sound.mp3           # Audio alert
└── app.log             # Application logs
```

The MediaPipe Face Landmarker model asset must also be available locally and its path configured before running the application.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/riadosman/guardwatch_f.git
cd guardwatch_f
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Application

Update `config.json` with your local settings:

- YOLO model path
- Camera source (webcam index or RTSP stream)
- MediaPipe Face Landmarker model path
- Audio file path
- Detection confidence and monitoring thresholds
- Calibration and PERCLOS window settings

Do not commit real camera credentials or private connection details.

### 5. Run GuardWatch

```bash
python guardwatch.py
```

Press `q` to close the monitoring window.

## Configuration

The monitoring behavior is configurable through `config.json`.

Important parameters include:

| Parameter | Description |
|---|---|
| `yolo_confidence` | Minimum detection confidence |
| `ear_threshold` | Fallback eye-closure threshold |
| `goz_kapali_limit_sn` | Duration required for prolonged eye-closure classification |
| `hareketsizlik_limit_sn` | Duration required for inactivity classification |
| `perclos_window_sec` | Rolling PERCLOS observation window |
| `calibration_duration_sec` | Initial EAR calibration duration |
| `ear_closed_ratio` | Ratio used to derive the calibrated eye-closure threshold |
| `head_pitch_drowsy` | Head-pitch threshold for downward-head classification |

## Current Limitations

GuardWatch is an experimental prototype. Its current implementation has limitations:

- Person tracking uses center-point distance matching rather than a dedicated multi-object tracking algorithm.
- Detection accuracy depends on camera positioning, lighting, image quality, and face visibility.
- EAR and head-pose thresholds require calibration and may vary across individuals and camera setups.
- PERCLOS is estimated from sampled observations and is not a medically validated measurement.
- The current monitoring logic uses configurable visual heuristics rather than a trained drowsiness-classification model.
- Performance depends on the hardware, camera resolution, and selected detection model.
- The system has not been certified or validated as a safety-critical monitoring solution.

GuardWatch should not replace professional driver-safety systems or human supervision.

## Project Purpose

This project explores the application of computer vision and temporal signal analysis to visual monitoring problems.

It combines object detection, facial landmark processing, geometric measurements, state management, and real-time video processing into one integrated Python application.

The project reflects my interest in applied artificial intelligence, computer vision, and building systems that connect machine-learning models with practical software workflows.

## Author

**Riad Osman**

Software Engineering Student | Applied AI | Computer Vision

- Portfolio: https://riadosman.vercel.app
- GitHub: https://github.com/riadosman

---

*GuardWatch is an experimental project developed for learning and research purposes.*
