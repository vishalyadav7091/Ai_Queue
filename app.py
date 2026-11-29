
import streamlit as st
import cv2
import tempfile
import os
import time
from datetime import datetime

from queue_detector import QueueDetector
from wait_time_estimator import WaitTimeEstimator
from analytics import QueueAnalytics
from config import Config

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Queue Management System",
    page_icon="👥",
    layout="wide"
)

st.title("AI Queue Management System")
st.caption("Real-Time Queue Detection and Waiting Time Analytics")

# ---------------- INITIALIZE ----------------

@st.cache_resource
def load_models():
    return (
        QueueDetector(),
        WaitTimeEstimator(),
        QueueAnalytics()
    )

tracker, estimator, analytics = load_models()

# ---------------- SESSION STATE ----------------

if "running" not in st.session_state:
    st.session_state.running = False

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------

st.sidebar.header("Control Panel")

uploaded_file = st.sidebar.file_uploader(
    "Upload CCTV / Video",
    type=["mp4", "avi", "mov", "mkv"]
)

max_frames = st.sidebar.slider(
    "Frames to Process",
    min_value=30,
    max_value=1000,
    value=300,
    step=30
)

# ---------------- DASHBOARD ----------------

col1, col2, col3 = st.columns(3)

people_metric = col1.empty()
queue_metric = col2.empty()
wait_metric = col3.empty()

video_display = st.empty()

# ---------------- PROCESS VIDEO ----------------

if uploaded_file is not None:

    st.video(uploaded_file)

    if st.button("Start Queue Detection", type="primary"):

        suffix = os.path.splitext(uploaded_file.name)[1]

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():
                st.error("Unable to open uploaded video.")

            else:
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                fps = cap.get(cv2.CAP_PROP_FPS)

                if not fps or fps <= 0:
                    fps = 25

                total_to_process = min(
                    total_frames if total_frames > 0 else max_frames,
                    max_frames
                )

                progress = st.progress(0)

                for frame_number in range(total_to_process):

                    ret, frame = cap.read()

                    if not ret:
                        break

                    # AI Queue Detection
                    queue_data = tracker.process_frame(frame)

                    timestamp = datetime.now()

                    # Waiting Time Estimation
                    metrics = estimator.get_queue_metrics(
                        queue_data,
                        timestamp
                    )

                    # Analytics
                    analytics.record_metrics(
                        metrics,
                        timestamp
                    )

                    people_count = queue_data.get(
                        "people_count", 0
                    )

                    queue_count = queue_data.get(
                        "queue_count", 0
                    )

                    queues = queue_data.get(
                        "queue_lines", []
                    )

                    # Draw detected points
                    for queue_line in queues:
                        for point in queue_line:

                            x, y = point

                            cv2.circle(
                                frame,
                                (int(x), int(y)),
                                5,
                                Config.COLORS["person"],
                                -1
                            )

                    # Update metrics
                    wait_time = metrics.get(
                        "estimated_wait_time", 0
                    )

                    people_metric.metric(
                        "People Count",
                        people_count
                    )

                    queue_metric.metric(
                        "Queue Count",
                        queue_count
                    )

                    wait_metric.metric(
                        "Estimated Wait",
                        str(wait_time)
                    )

                    # Display frame
                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    video_display.image(
                        frame_rgb,
                        channels="RGB",
                        use_container_width=True
                    )

                    progress.progress(
                        (frame_number + 1) / total_to_process
                    )

                    st.session_state.history.append({
                        "Frame": frame_number + 1,
                        "People": people_count,
                        "Queues": queue_count,
                        "Wait Time": wait_time
                    })

                    time.sleep(1 / fps)

                cap.release()

                st.success("Video processing completed!")

        except Exception as e:
            st.error(f"Detection Error: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

# ---------------- ANALYTICS ----------------

st.divider()

st.subheader("Queue Analytics")

if st.session_state.history:

    import pandas as pd

    df = pd.DataFrame(st.session_state.history)

    st.line_chart(
        df.set_index("Frame")[["People", "Queues"]]
    )

    st.dataframe(
        df.tail(20),
        use_container_width=True
    )

    csv_data = df.to_csv(index=False)

    st.download_button(
        "Download Analytics CSV",
        csv_data,
        file_name="queue_analytics.csv",
        mime="text/csv"
    )

else:
    st.info("Upload a video and start detection to see analytics.")

st.divider()

st.caption("AI Queue Management System | Powered by YOLO and OpenCV")
