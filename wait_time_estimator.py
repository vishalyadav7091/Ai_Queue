
import numpy as np
from collections import defaultdict, deque
from datetime import datetime
from config import Config


class WaitTimeEstimator:

    def __init__(self):

        self.person_history = defaultdict(
            lambda: deque(maxlen=Config.FRAME_HISTORY)
        )

        self.queue_history = defaultdict(
            lambda: deque(maxlen=Config.FRAME_HISTORY)
        )

        self.service_times = []

        self.default_service_time = 30.0

    def update_person_movement(
        self, track_id, position, timestamp
    ):
        """Maintain movement history for each tracked person."""

        self.person_history[track_id].append(
            (position, timestamp)
        )

    def calculate_person_speed(self, track_id):
        """Calculate approximate movement speed in pixels/second."""

        history = self.person_history[track_id]

        if len(history) < 2:
            return 0.0

        (pos1, time1) = history[0]
        (pos2, time2) = history[-1]

        elapsed = (time2 - time1).total_seconds()

        if elapsed <= 0:
            return 0.0

        distance = np.linalg.norm(
            np.array(pos2) - np.array(pos1)
        )

        return float(distance / elapsed)

    def estimate_wait_time(
        self, queue_line, current_time
    ):
        """Estimate waiting time based on queue length."""

        queue_length = len(queue_line)

        if queue_length == 0:
            return 0.0

        if self.service_times:
            avg_service_time = np.mean(
                self.service_times[-10:]
            )
        else:
            avg_service_time = self.default_service_time

        estimated_wait = queue_length * avg_service_time

        return round(max(0.0, float(estimated_wait)), 2)

    def record_service_time(
        self, track_id, entry_time, exit_time
    ):
        """Record actual service duration."""

        service_time = (
            exit_time - entry_time
        ).total_seconds()

        if service_time > 0:
            self.service_times.append(service_time)

            self.service_times = self.service_times[-100:]

    def get_queue_metrics(
        self, queue_data, timestamp
    ):
        """Generate dashboard metrics."""

        metrics = {}

        queue_lines = queue_data.get(
            "queue_lines", []
        )

        total_waiting_time = 0.0

        for i, queue_line in enumerate(queue_lines):

            wait_time = self.estimate_wait_time(
                queue_line, timestamp
            )

            total_waiting_time += wait_time

            metrics[f"queue_{i}"] = {
                "length": len(queue_line),
                "estimated_wait_time": wait_time,
                "position": (
                    queue_line[0]
                    if queue_line else (0, 0)
                )
            }

        metrics["total_queues"] = len(queue_lines)

        metrics["total_people"] = queue_data.get(
            "people_count", 0
        )

        metrics["estimated_wait_time"] = round(
            total_waiting_time, 2
        )

        metrics["average_wait_time"] = round(
            total_waiting_time / len(queue_lines), 2
        ) if queue_lines else 0.0

        return metrics
