"""
Real-Time Object Detection & Tracking
=====================================
Streamlit application using YOLOv8 + ByteTrack for live detection,
tracking, and per-class analytics on images, videos, or webcam streams.

Features:
- Image, video, or live webcam input
- Adjustable confidence and IoU thresholds
- Object tracking with persistent IDs (ByteTrack)
- Real-time per-class object counts + FPS counter
- Downloadable annotated CSV with detection log
"""

import os
import time
import io
import tempfile
from collections import Counter, defaultdict

import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from ultralytics import YOLO


# ============================================================================
# CONFIG
# ============================================================================
st.set_page_config(
    page_title="YOLOv8 Detection & Tracking",
    page_icon="🎯",
    layout="wide",
)

MODEL_OPTIONS = {
    "YOLOv8n (fastest)": "yolov8n.pt",
    "YOLOv8s (balanced)": "yolov8s.pt",
    "YOLOv8m (accurate)": "yolov8m.pt",
}


@st.cache_resource
def load_model(weights: str) -> YOLO:
    """Load and cache the YOLO model."""
    return YOLO(weights)


# ============================================================================
# DETECTION HELPERS
# ============================================================================
def run_detection(model, frame: np.ndarray, conf: float, iou: float,
                   track: bool = False):
    """Run inference on a single frame and return annotated frame + detections list."""
    if track:
        results = model.track(frame, conf=conf, iou=iou, persist=True,
                               tracker="bytetrack.yaml", verbose=False)
    else:
        results = model.predict(frame, conf=conf, iou=iou, verbose=False)

    annotated = results[0].plot()
    detections = []
    if results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            cls_name = model.names[cls_id]
            confidence = float(boxes.conf[i])
            xyxy = boxes.xyxy[i].cpu().numpy().tolist()
            track_id = int(boxes.id[i]) if (track and boxes.id is not None) else None
            detections.append({
                "class": cls_name,
                "confidence": round(confidence, 3),
                "x1": int(xyxy[0]), "y1": int(xyxy[1]),
                "x2": int(xyxy[2]), "y2": int(xyxy[3]),
                "track_id": track_id,
            })
    return annotated, detections


def detections_to_df(all_detections: list) -> pd.DataFrame:
    """Convert nested detection logs to a flat DataFrame."""
    rows = []
    for frame_idx, dets in enumerate(all_detections):
        for d in dets:
            rows.append({"frame": frame_idx, **d})
    return pd.DataFrame(rows)


# ============================================================================
# UI
# ============================================================================
def sidebar_controls():
    st.sidebar.title("Settings")
    model_name = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()))
    conf = st.sidebar.slider("Confidence Threshold", 0.10, 0.95, 0.40, 0.05)
    iou = st.sidebar.slider("IoU Threshold (NMS)", 0.10, 0.95, 0.45, 0.05)
    enable_tracking = st.sidebar.checkbox(
        "Enable Object Tracking (ByteTrack)", value=True
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Built with [Ultralytics YOLOv8](https://docs.ultralytics.com) "
        "and [Streamlit](https://streamlit.io)."
    )
    return model_name, conf, iou, enable_tracking


def render_image_tab(model, conf, iou, tracking):
    st.subheader("Image Detection")
    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )
    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    img = np.array(Image.open(uploaded).convert("RGB"))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    with st.spinner("Running inference..."):
        annotated, detections = run_detection(model, img_bgr, conf, iou, track=False)

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Original", use_container_width=True)
    with col2:
        st.image(annotated_rgb, caption=f"Detected: {len(detections)} object(s)",
                 use_container_width=True)

    st.markdown("### Detection Log")
    if detections:
        counts = Counter(d["class"] for d in detections)
        st.markdown("**Per-class counts:** " +
                    " | ".join(f"`{k}`: {v}" for k, v in counts.most_common()))
        df = pd.DataFrame(detections)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="detections.csv",
            mime="text/csv",
        )
    else:
        st.warning("No objects detected. Try lowering the confidence threshold.")


def render_video_tab(model, conf, iou, tracking):
    st.subheader("Video Detection & Tracking")
    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi", "mkv"]
    )
    if uploaded is None:
        st.info("Upload a video to begin. Tracking persists object IDs across frames.")
        return

    # Save upload to temp file (cv2 needs a path)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(uploaded.read())
    tmp.close()

    cap = cv2.VideoCapture(tmp.name)
    if not cap.isOpened():
        st.error("Could not open video file.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_orig = cap.get(cv2.CAP_PROP_FPS) or 30
    sample_every = st.slider(
        "Process every Nth frame (higher = faster)", 1, 10, 3
    )
    max_frames = st.number_input(
        "Max frames to process (0 = all)",
        min_value=0, value=min(150, total_frames), step=10
    )

    if st.button("Run Detection", type="primary"):
        placeholder = st.empty()
        progress = st.progress(0)
        info_box = st.empty()

        all_detections = []
        seen_track_ids = defaultdict(set)  # class -> set of track_ids
        frame_idx = 0
        processed = 0
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if max_frames and processed >= max_frames:
                break

            if frame_idx % sample_every == 0:
                annotated, detections = run_detection(
                    model, frame, conf, iou, track=tracking
                )
                all_detections.append(detections)

                # Update unique track id sets
                if tracking:
                    for d in detections:
                        if d["track_id"] is not None:
                            seen_track_ids[d["class"]].add(d["track_id"])

                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                placeholder.image(annotated_rgb, channels="RGB",
                                   use_container_width=True)

                processed += 1
                elapsed = time.time() - start_time
                fps = processed / elapsed if elapsed > 0 else 0

                if tracking:
                    unique_summary = " | ".join(
                        f"`{k}`: {len(v)}" for k, v in sorted(seen_track_ids.items())
                    ) or "_no objects yet_"
                    info_box.markdown(
                        f"**Processed:** {processed} frames @ {fps:.1f} fps | "
                        f"**Unique objects tracked:** {unique_summary}"
                    )
                else:
                    info_box.markdown(
                        f"**Processed:** {processed} frames @ {fps:.1f} fps"
                    )

                if max_frames:
                    progress.progress(min(processed / max_frames, 1.0))
                else:
                    progress.progress(min(frame_idx / total_frames, 1.0))

            frame_idx += 1

        cap.release()
        os.unlink(tmp.name)
        progress.empty()
        st.success(f"Done. Processed {processed} frames in {time.time() - start_time:.1f}s.")

        # Detection log
        df = detections_to_df(all_detections)
        if not df.empty:
            st.markdown("### Detection Summary")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Total detections per class:**")
                st.dataframe(
                    df["class"].value_counts().rename_axis("class").reset_index(name="count"),
                    use_container_width=True
                )
            with col2:
                if tracking:
                    st.markdown("**Unique objects tracked:**")
                    unique_df = pd.DataFrame([
                        {"class": k, "unique_ids": len(v)}
                        for k, v in sorted(seen_track_ids.items())
                    ])
                    st.dataframe(unique_df, use_container_width=True)

            st.download_button(
                "Download Full Detection Log (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                file_name="video_detections.csv",
                mime="text/csv",
            )


def render_webcam_tab(model, conf, iou, tracking):
    st.subheader("Webcam Snapshot Detection")
    st.caption(
        "Browser captures a snapshot, then YOLO processes it server-side. "
        "(Continuous webcam streaming is disabled on HuggingFace Spaces.)"
    )
    img_file = st.camera_input("Take a snapshot")
    if img_file is None:
        return

    img = np.array(Image.open(img_file).convert("RGB"))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    annotated, detections = run_detection(model, img_bgr, conf, iou, track=False)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    st.image(annotated_rgb, caption=f"Detected: {len(detections)} object(s)",
              use_container_width=True)
    if detections:
        counts = Counter(d["class"] for d in detections)
        st.markdown("**Per-class counts:** " +
                    " | ".join(f"`{k}`: {v}" for k, v in counts.most_common()))
        st.dataframe(pd.DataFrame(detections), use_container_width=True)


# ============================================================================
# MAIN
# ============================================================================
def main():
    st.title("Real-Time Object Detection & Tracking")
    st.markdown(
        "**YOLOv8 + ByteTrack** — upload images, videos, or take a snapshot. "
        "Adjust thresholds in the sidebar."
    )

    model_name, conf, iou, tracking = sidebar_controls()
    weights = MODEL_OPTIONS[model_name]
    model = load_model(weights)

    tab_img, tab_vid, tab_cam, tab_about = st.tabs(
        ["📷 Image", "🎬 Video", "📸 Webcam", "ℹ️ About"]
    )
    with tab_img:
        render_image_tab(model, conf, iou, tracking)
    with tab_vid:
        render_video_tab(model, conf, iou, tracking)
    with tab_cam:
        render_webcam_tab(model, conf, iou, tracking)
    with tab_about:
        st.markdown(
            "### About\n"
            "This app uses [Ultralytics YOLOv8](https://docs.ultralytics.com) "
            "for real-time object detection and "
            "[ByteTrack](https://github.com/ifzhang/ByteTrack) for multi-object tracking.\n\n"
            "**Capabilities:**\n"
            "- 80-class COCO detection (people, vehicles, animals, common objects)\n"
            "- Three model sizes (n / s / m) trading speed for accuracy\n"
            "- Tracking with persistent IDs across video frames\n"
            "- Per-class counts + downloadable detection logs (CSV)\n\n"
            "**Use cases:** retail foot-traffic analytics, vehicle counting, "
            "warehouse safety monitoring, content moderation pipelines.\n\n"
            "Source: [github.com/Reethika30/yolo-detect-track]"
            "(https://github.com/Reethika30/yolo-detect-track)"
        )


if __name__ == "__main__":
    main()
