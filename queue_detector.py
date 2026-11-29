
import cv2
import numpy as np
from ultralytics import YOLO
from scipy.spatial.distance import euclidean
from config import Config


class QueueDetector:

    def __init__(self):
        self.model = YOLO(Config.YOLO_MODEL)
        self.queue_lines = []
        self.people_positions = []

    def detect_people(self, frame):
        """Detect and track people using YOLO."""

        results = self.model.track(
            frame,
            persist=True,
            classes=[Config.PERSON_CLASS_ID],
            conf=Config.CONFIDENCE_THRESHOLD,
            verbose=False
        )

        people_data = []

        if not results or results[0].boxes is None:
            return people_data

        boxes = results[0].boxes

        if len(boxes) == 0:
            return people_data

        xywh = boxes.xywh.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
        else:
            track_ids = list(range(len(xywh)))

        for box, track_id, conf in zip(
            xywh, track_ids, confidences
        ):

            x, y, w, h = box

            people_data.append({
                "track_id": int(track_id),
                "center": (float(x), float(y)),
                "bbox": (
                    float(x - w / 2),
                    float(y - h / 2),
                    float(w),
                    float(h)
                ),
                "confidence": float(conf)
            })

        self.people_positions = people_data

        return people_data

    def form_queue_lines(self, people_data):
        """Group nearby people using connected components."""

        if len(people_data) < 2:
            return []

        centers = np.array(
            [person["center"] for person in people_data],
            dtype=float
        )

        count = len(centers)

        visited = set()
        queue_lines = []

        for i in range(count):

            if i in visited:
                continue

            component = []
            stack = [i]
            visited.add(i)

            while stack:

                current = stack.pop()
                component.append(current)

                for j in range(count):

                    if j in visited:
                        continue

                    dist = euclidean(
                        centers[current],
                        centers[j]
                    )

                    if dist < Config.MAX_QUEUE_DISTANCE:

                        visited.add(j)
                        stack.append(j)

            if len(component) >= 2:

                line = [
                    tuple(centers[idx])
                    for idx in component
                ]

                line.sort(key=lambda point: point[0])

                queue_lines.append(line)

        return queue_lines

    def process_frame(self, frame):
        """Process frame and return queue information."""

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Invalid video frame")

        people_data = self.detect_people(frame)

        self.queue_lines = self.form_queue_lines(
            people_data
        )

        return {
            "people_count": len(people_data),
            "queue_count": len(self.queue_lines),
            "queue_lengths": [
                len(line) for line in self.queue_lines
            ],
            "people_data": people_data,
            "queue_lines": self.queue_lines
        }
