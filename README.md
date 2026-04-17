# Real-Time Object Detection & Tracking

[![Open in HF Spaces](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-yellow)](https://huggingface.co/spaces/Reethika30/yolo-detect-track) ![Python](https://img.shields.io/badge/Python-3.11+-blue) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red) ![License](https://img.shields.io/badge/License-MIT-green)

🚀 **Live Demo:** https://huggingface.co/spaces/Reethika30/yolo-detect-track

Streamlit application for real-time object detection and multi-object tracking using **YOLOv8** and **ByteTrack**. Supports image uploads, video processing, and webcam snapshots, with per-class analytics and downloadable detection logs.

---

## Features

| Capability | Description |
|------------|-------------|
| **Image Detection** | Upload any image → annotated output + per-class counts + CSV |
| **Video Tracking** | Upload a video → frame-by-frame tracking with persistent object IDs (ByteTrack) |
| **Webcam Snapshot** | Capture a live snapshot from the browser → run detection |
| **Model Selection** | Choose YOLOv8n / YOLOv8s / YOLOv8m from the sidebar |
| **Tunable Thresholds** | Adjust confidence and IoU sliders live |
| **Detection Logs** | Download full per-frame detection log as CSV |
| **Per-Class Analytics** | Live counts of each detected COCO class |

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  User       │───▶│  Streamlit   │───▶│  YOLOv8      │───▶│  ByteTrack   │
│  Upload     │    │  UI          │    │  Inference   │    │  Tracker     │
└─────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                                                │
                                                ▼
                                      ┌──────────────────┐
                                      │  Annotated Frame │
                                      │  + Detection Log │
                                      │  + CSV Export    │
                                      └──────────────────┘
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Reethika30/yolo-detect-track.git
cd yolo-detect-track

# 2. Install
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

The app downloads pretrained YOLOv8 weights (~6MB for `yolov8n.pt`) on first run.

## Tech Stack

- **Detection:** Ultralytics YOLOv8 (pretrained on COCO, 80 classes)
- **Tracking:** ByteTrack (multi-object tracking with persistent IDs)
- **UI:** Streamlit (image/video upload, webcam capture, live charts)
- **Image Ops:** OpenCV, Pillow, NumPy

## Use Cases

- **Retail analytics** — foot-traffic counting, queue analysis
- **Vehicle counting** — traffic flow studies, parking occupancy
- **Warehouse safety** — PPE compliance, restricted-area monitoring
- **Content moderation** — automated tagging pipelines
- **Live streaming** — overlay detections on broadcasts

## Sliders & Settings

| Setting | Default | Effect |
|---------|---------|--------|
| Confidence Threshold | 0.40 | Minimum detection probability |
| IoU Threshold (NMS) | 0.45 | Overlap threshold for non-max suppression |
| Frame Sampling | 3 | Process every Nth frame (higher = faster, less smooth) |
| Tracking | On | Enables ByteTrack persistent IDs across frames |

## Output Schema

The downloaded CSV contains one row per detection with columns:

| Column | Type | Description |
|--------|------|-------------|
| `frame` | int | Frame index in the video |
| `class` | str | COCO class name (e.g. "person", "car") |
| `confidence` | float | Detection confidence [0-1] |
| `x1, y1, x2, y2` | int | Bounding box pixel coordinates |
| `track_id` | int | Persistent object ID (video tracking only) |

## Project Structure

```
yolo-detect-track/
├── app.py              # Streamlit application (single-file)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── HF_SPACE_README.md  # HuggingFace Space metadata
```

## License

MIT License — free to use, modify, and distribute.

---

**Author:** [Sree Reethika Kasanagottu](https://github.com/Reethika30) | [LinkedIn](https://www.linkedin.com/in/sree-reethika/)
