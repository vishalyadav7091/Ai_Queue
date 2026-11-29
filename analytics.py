
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime, timedelta


class QueueAnalytics:

    def __init__(self):
        self.history_data = []
        self.metrics_df = None

    def record_metrics(self, metrics, timestamp):
        """Record queue metrics with timestamp."""

        record = metrics.copy()
        record["timestamp"] = timestamp

        self.history_data.append(record)

        # Keep last 1000 records
        if len(self.history_data) > 1000:
            self.history_data.pop(0)

    def _extract_queue_data(self, recent_data):

        queue_lengths = []
        wait_times = []

        for record in recent_data:

            for key, value in record.items():

                if (
                    key.startswith("queue_")
                    and isinstance(value, dict)
                ):

                    if "length" in value:
                        queue_lengths.append(value["length"])

                    if "estimated_wait_time" in value:
                        wait_times.append(
                            value["estimated_wait_time"]
                        )

        return queue_lengths, wait_times

    def generate_report(self, time_window_minutes=60):

        if not self.history_data:
            return {"error": "No data available"}

        cutoff_time = (
            datetime.now()
            - timedelta(minutes=time_window_minutes)
        )

        recent_data = [
            record
            for record in self.history_data
            if record["timestamp"] >= cutoff_time
        ]

        if not recent_data:
            return {
                "error": "No data in specified time window"
            }

        queue_lengths, wait_times = (
            self._extract_queue_data(recent_data)
        )

        total_people = sum(
            record.get("total_people", 0)
            for record in recent_data
        )

        report = {

            "time_period": (
                f"Last {time_window_minutes} minutes"
            ),

            "total_people_detected": int(total_people),

            "average_queue_length": (
                float(np.mean(queue_lengths))
                if queue_lengths else 0
            ),

            "max_queue_length": (
                int(np.max(queue_lengths))
                if queue_lengths else 0
            ),

            "average_wait_time": (
                float(np.mean(wait_times))
                if wait_times else 0
            ),

            "max_wait_time": (
                float(np.max(wait_times))
                if wait_times else 0
            ),

            "total_queues_detected": sum(
                1 for record in recent_data
                if record.get("total_queues", 0) > 0
            ),

            "data_points_collected": len(recent_data)
        }

        return report

    def _find_peak_hour(self, data):

        if not data:
            return "Unknown"

        hours = [
            record["timestamp"].hour
            for record in data
            if "timestamp" in record
        ]

        if not hours:
            return "Unknown"

        peak_hour = max(
            set(hours),
            key=hours.count
        )

        return (
            f"{peak_hour}:00 - "
            f"{(peak_hour + 1) % 24}:00"
        )

    def _calculate_efficiency(self, data):

        _, wait_times = self._extract_queue_data(data)

        if not wait_times:
            return 0

        max_reasonable_wait = 600

        efficiency_scores = [
            max(0, 1 - (wait / max_reasonable_wait))
            for wait in wait_times
        ]

        return float(
            np.mean(efficiency_scores) * 100
        )

    def plot_metrics(self, save_path=None):

        if len(self.history_data) < 2:
            return None

        timestamps = list(
            range(len(self.history_data))
        )

        people_counts = [
            record.get("total_people", 0)
            for record in self.history_data
        ]

        queue_counts = [
            record.get("total_queues", 0)
            for record in self.history_data
        ]

        queue_lengths = []
        wait_times = []

        for record in self.history_data:

            lengths, waits = self._extract_queue_data(
                [record]
            )

            queue_lengths.append(
                np.mean(lengths) if lengths else 0
            )

            wait_times.append(
                np.mean(waits) if waits else 0
            )

        fig, axes = plt.subplots(
            2, 2, figsize=(14, 9)
        )

        charts = [
            (
                axes[0, 0],
                queue_lengths,
                "Queue Length Over Time",
                "Queue Length"
            ),
            (
                axes[0, 1],
                wait_times,
                "Estimated Wait Time",
                "Seconds"
            ),
            (
                axes[1, 0],
                people_counts,
                "People Count",
                "People"
            ),
            (
                axes[1, 1],
                queue_counts,
                "Queue Count",
                "Queues"
            )
        ]

        for ax, values, title, ylabel in charts:

            ax.plot(timestamps, values)
            ax.set_title(title)
            ax.set_xlabel("Frames")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path)

        return fig
