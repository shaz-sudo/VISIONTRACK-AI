# VISIONTRACK AI – Intelligent Object Detection & Tracking System

> **CodeAlpha Internship – Task 4: Object Detection and Tracking**

**VISIONTRACK AI** is a complete, modular, professionally styled computer vision web application built with **Python**, **YOLOv8n (Ultralytics)**, **OpenCV**, **SORT (Kalman Filter + Hungarian Algorithm)**, **Streamlit**, and **Plotly**.

## 🚀 Live Demo

**Try VISIONTRACK AI:** [Open Live Demo](https://visiontrack-ai-qkyj4z4a6aedwxp2voauab.streamlit.app/)

It performs real-time multi-object detection and persistent tracking across **live webcam streams** and **uploaded video files (MP4, AVI, MOV)**, with movement trails, live vs. cumulative object counting, configurable restricted zone (ROI) alerts, bi-directional virtual line crossing counting, interactive analytics, screenshot capture, and processed video export.

---

## Project Overview & Objectives

- Detect multiple objects simultaneously in real time using a pre-trained **YOLOv8n** model (80 COCO classes).
- Track detected objects across consecutive frames using a real **SORT** implementation with unique IDs and consistent color assignment.
- Distinguish live visible object counts from cumulative ID-deduplicated tracking totals.
- Visualize object movement with tapering color-coded trails.
- Monitor a configurable polygon **Restricted Zone (ROI)** for entry/exit intrusion alerts.
- Count objects crossing a configurable **Virtual Line** in both directions (A→B and B→A) without double-counting.
- Provide real-time **FPS telemetry**, frame counts, and resolution reporting.
- Offer an interactive **Analytics Dashboard** powered by Plotly, with CSV export.
- Capture annotated **PNG screenshots** and export **processed videos** locally.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **Real-Time Webcam Detection** | Live laptop webcam capture via OpenCV (`CAP_DSHOW` with fallback on Windows). |
| **Video File Processing** | Upload MP4/AVI/MOV videos with Start, Pause, Resume, Stop, and progress tracking. |
| **Real SORT Tracking** | Custom 7-state constant-velocity Kalman Filter + `scipy.optimize.linear_sum_assignment` Hungarian Algorithm. |
| **Unique ID & Color Tracking** | Deterministic palette + golden-angle HSV colors keep each ID visually distinct. |
| **Confidence & Class Filters** | Adjustable confidence threshold, NMS IoU, and optional COCO category filter. |
| **Live vs. Cumulative Counters** | Clearly separates currently visible objects from total unique tracked IDs. |
| **Movement Trails** | Tapering center-point trails with configurable maximum length. |
| **FPS & Telemetry HUD** | Real `time.perf_counter()` FPS measurement overlaid on frames and plotted over time. |
| **Restricted Zone (ROI)** | Configurable polygon presets or custom 4-point vertices with ENTER/EXIT alerts and log. |
| **Virtual Line Crossing** | Horizontal, vertical, or custom line with exact segment-intersection geometry and cooldown debouncing. |
| **Analytics Dashboard** | Interactive Plotly bar, donut, timeline, FPS, and event charts + CSV export. |
| **Screenshots & Video Export** | Saves annotated PNGs in `output/screenshots/` and videos in `output/processed_videos/`. |


| **Six-Page Dashboard** | Includes Home Dashboard, Live Detection, Video Analysis, Analytics Dashboard, Processing History, and Settings. |

## Dashboard Pages

VISIONTRACK AI provides six main pages:

1. **Home Dashboard** – Overview of the application and detection system.
2. **Live Detection** – Real-time webcam object detection and tracking.
3. **Video Analysis** – Upload and process recorded video files.
4. **Analytics Dashboard** – Visualize object counts, tracking statistics, FPS, and events.
5. **Processing History** – Review previous processing sessions and access saved results. Includes storage management if enabled.
6. **Settings** – Configure detection, tracking, restricted zones, virtual lines, and display options.

---

## Technologies Used

- **Language:** Python 3
- **Object Detection:** Ultralytics YOLOv8n (`yolov8n.pt`, CPU default with optional CUDA GPU)
- **Computer Vision:** OpenCV (`opencv-python`)
- **Object Tracking:** SORT (`sort.py`) using NumPy + SciPy (`linear_sum_assignment`)
- **UI & Styling:** Streamlit + custom dark-theme CSS (`assets/styles.css`)
- **Visualization:** Plotly, Pandas
- **Image Handling:** Pillow
- **Testing:** Pytest

---

## Project Architecture

```text
Object-Detection-Tracking/
│
├── app.py                   # Multi-page Streamlit UI (VISIONTRACK AI)
├── config.py                # Paths, defaults, COCO classes, presets
├── detector.py              # YOLOv8n wrapper & detection parser
├── sort.py                  # Pure NumPy/SciPy SORT tracker (Kalman + Hungarian)
├── tracker.py               # High-level ObjectTracker (trails, colors, metadata)
├── zone_monitor.py          # Polygon ROI entry/exit intrusion monitor
├── line_counter.py          # Bi-directional virtual line crossing counter
├── analytics.py             # Real-time stats engine & Plotly chart builders
├── video_processor.py       # Frame pipeline, webcam/video I/O, VideoWriter export
├── utils.py                 # Drawing helpers, color map, screenshots, device check
│
├── models/
│   └── yolov8n.pt           # Pre-trained YOLOv8n weights
│
├── assets/
│   └── styles.css           # Modern dark dashboard stylesheet
│
├── videos/                  # Uploaded source videos
├── output/
│   ├── screenshots/         # Captured annotated PNG screenshots
│   └── processed_videos/    # Exported annotated MP4/AVI videos
│
├── tests/
│   ├── test_detector.py     # Detection parsing, filtering, error handling tests
│   ├── test_tracker.py      # SORT Kalman, IoU, ID persistence, occlusion tests
│   └── test_analytics.py    # Zone, line crossing, analytics & chart tests
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How Detection & SORT Tracking Work

1. **Object Detection (YOLOv8n):** Each video frame is passed through the pre-trained YOLOv8n neural network. The detector outputs bounding boxes `[x1, y1, x2, y2]`, class IDs (from 80 COCO categories), and confidence scores filtered by your configured threshold.
2. **State Prediction (Kalman Filter):** Each active track maintains a 7-state vector `[u, v, s, r, u', v', s']` representing box center `(u, v)`, area `s`, aspect ratio `r`, and their velocities. On every frame, the Kalman filter predicts where each object should move next.
3. **Data Association (Hungarian Algorithm):** A pairwise Intersection-over-Union (IoU) matrix compares current detections with predicted track boxes. `scipy.optimize.linear_sum_assignment` computes the optimal one-to-one assignment, rejecting pairs below `iou_threshold`.
4. **Track Lifecycle:** Unmatched detections spawn new tracks with unique integer IDs. Tracks are confirmed after `min_hits` consecutive hits and kept alive through short occlusions up to `max_age` frames before expiring.

> **Important Note:** This project uses genuine **pre-trained YOLOv8n weights** and a real **SORT tracking algorithm**. No mock detections, simulated tracks, or hardcoded analytics are used.

---

## Installation (Windows PowerShell)

### 1. Navigate to the project folder
```powershell
cd path\to\Object-Detection-Tracking
```

### 2. Create and activate a virtual environment (recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download YOLOv8n model weights (if not already in `models/`)
```powershell
python -c "from ultralytics import YOLO; import shutil, pathlib; pathlib.Path('models').mkdir(exist_ok=True); m = YOLO('yolov8n.pt'); shutil.move('yolov8n.pt', 'models/yolov8n.pt')"
```

Or download `yolov8n.pt` directly from the official Ultralytics releases and place it inside `models/yolov8n.pt`.

---

## Running the Application

```powershell
streamlit run app.py
```

The dashboard opens automatically in your browser (typically `http://localhost:8501`).

### Using Live Detection
1. Open **Live Detection** in the sidebar.
2. Adjust the **Confidence Threshold** and **Show Movement Trails** toggle as needed.
3. Click **Start Webcam** (close Zoom/Teams/Camera if the webcam is busy).
4. Use **Capture Screenshot** to save & download an annotated PNG frame.
5. Click **Stop Webcam** when finished to release the camera device cleanly.

### Using Video Analysis
1. Open **Video Analysis** in the sidebar.
2. Upload an `.mp4`, `.avi`, or `.mov` file.
3. Click **Start Processing** to analyze frame by frame (optional export saves to `output/processed_videos/`).
4. Use **Pause**, **Resume**, or **Stop** at any time.
5. Capture screenshots or download the finalized processed video when done.

### Configuring Zones, Lines & Tracking Parameters
Open **Settings** in the sidebar to configure:
- YOLO model (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) and device (`auto`, `cpu`, `cuda`)
- Confidence threshold, NMS IoU, and class filter
- SORT parameters (`max_age`, `min_hits`, `iou_threshold`)
- Overlay toggles (boxes, labels, IDs, confidence %, trails, trail length, HUD)
- **Restricted Zone (ROI)** presets or custom 4-point polygon
- **Virtual Line Crossing** orientation (Horizontal, Vertical, or Custom)

---

## Running Tests

```powershell
python -m pytest tests -v

```

Synthetic test inputs are used in the unit tests solely to verify algorithmic correctness (IoU math, Kalman state transitions, ID persistence, occlusion recovery, ROI geometry, line crossing deduplication, and analytics aggregation).

---

## Screenshots

### Home Dashboard
Overview of VISIONTRACK AI, model readiness, system status, metrics, and quick navigation.

![Home Dashboard](docs/screenshots/home_dashboard.png)

### Live Detection
Real-time webcam detection and SORT tracking workspace with confidence slider, overlay toggles, live telemetry, and screenshot capture.

![Live Detection](docs/screenshots/live_detection.png)

### Video Analysis
Upload MP4, AVI, or MOV videos for frame-by-frame processing with opt-in video export, original upload cleanup controls, and playback actions.

![Video Analysis](docs/screenshots/video_analysis.png)

### Analytics Dashboard
Interactive analytics view with a clean empty state prior to processing and green-themed Plotly charts once frames are analyzed.

![Analytics Dashboard](docs/screenshots/analytics_dashboard.png)

### Processing History
Persistent SQLite session history and safe storage manager for reviewing runs, exporting linked media, and managing disk usage.

![Processing History](docs/screenshots/processing_history.png)

### Settings
Grouped configuration tabs for detection thresholds, SORT tracking parameters, display overlays, restricted zone (ROI), and virtual line crossing.

![Settings](docs/screenshots/settings.png)

---

## Future Enhancements

- DeepSORT / ByteTrack option with appearance re-identification embeddings
- Multi-zone polygon support with custom alert labels and sound/email notifications
- Heatmaps of cumulative object dwell time and movement density
- RTSP / IP camera stream support for CCTV feeds
- ONNX / TensorRT export for higher FPS on edge hardware

---

## Internship Information

- **Program:** CodeAlpha Artificial Intelligence Internship
- **Task:** Task 4 – Object Detection and Tracking
- **Application Name:** VISIONTRACK AI
