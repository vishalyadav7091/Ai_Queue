import cv2
from datetime import datetime
from flask import Flask, render_template, jsonify, Response
from queue_detector import QueueDetector
from wait_time_estimator import WaitTimeEstimator
from analytics import QueueAnalytics
from config import Config
import threading
import time

app = Flask(__name__)

# Global queue data
queue_data_global = {
    'people_count': 0,
    'queue_count': 0,
    'queues': [],
    'metrics': {}
}
data_lock = threading.Lock()

# Initialize queue tracking objects
tracker = QueueDetector()
estimator = WaitTimeEstimator()
analytics = QueueAnalytics()


def generate_frames():
    """Capture frames from webcam and yield as JPEG for video feed."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Cannot read frame")
            continue

        # Process frame for queue detection
        queue_data = tracker.process_frame(frame)
        timestamp = datetime.now()
        metrics = estimator.get_queue_metrics(queue_data, timestamp)
        analytics.record_metrics(metrics, timestamp)

        # Update global data safely
        with data_lock:
            queue_data_global['people_count'] = queue_data.get('people_count', 0)
            queue_data_global['queue_count'] = queue_data.get('queue_count', 0)
            queue_data_global['queues'] = queue_data.get('queue_lines', [])
            queue_data_global['metrics'] = metrics

        # Draw detected people points
        with data_lock:
            queues = queue_data_global.get('queues', [])
        for queue_line in queues:
            for x, y in queue_line:
                cv2.circle(frame, (int(x), int(y)), 5, Config.COLORS['person'], -1)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        # Yield frame for streaming
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.01)  # reduce CPU usage

    cap.release()


# ----------------- Flask Routes -----------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/queue_status')
def queue_status():
    with data_lock:
        data_copy = queue_data_global.copy()
    return jsonify(data_copy)


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')



# ----------------- Run App -----------------

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
