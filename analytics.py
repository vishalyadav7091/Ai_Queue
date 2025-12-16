import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json

class QueueAnalytics:
    def __init__(self):
        self.history_data = []
        self.metrics_df = None
        
    def record_metrics(self, metrics, timestamp):
        """Record queue metrics with timestamp"""
        record = metrics.copy()
        record['timestamp'] = timestamp
        self.history_data.append(record)
        
        # Keep only last 1000 records to prevent memory issues
        if len(self.history_data) > 1000:
            self.history_data.pop(0)
    
    def _extract_queue_data(self, recent_data):
        """Safely extract queue data from DataFrame"""
        queue_lengths = []
        wait_times = []
        
        for record in recent_data:
            # Check if any queue data exists
            for key in record.keys():
                if key.startswith('queue_') and isinstance(record[key], dict):
                    queue_data = record[key]
                    if 'length' in queue_data:
                        queue_lengths.append(queue_data['length'])
                    if 'estimated_wait_time' in queue_data:
                        wait_times.append(queue_data['estimated_wait_time'])
        
        return queue_lengths, wait_times
    
    def generate_report(self, time_window_minutes=60):
        """Generate analytics report for the specified time window"""
        if not self.history_data:
            return {"error": "No data available"}
        
        # Convert to DataFrame
        df = pd.DataFrame(self.history_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Filter by time window
        cutoff_time = datetime.now() - timedelta(minutes=time_window_minutes)
        recent_data = [record for record in self.history_data 
                      if record['timestamp'] >= cutoff_time]
        
        if not recent_data:
            return {"error": "No data in specified time window"}
        
        # Extract queue data safely
        queue_lengths, wait_times = self._extract_queue_data(recent_data)
        
        # Calculate total people
        total_people = sum([record.get('total_people', 0) for record in recent_data])
        
        report = {
            'time_period': f"Last {time_window_minutes} minutes",
            'total_people_detected': total_people,
            'average_queue_length': np.mean(queue_lengths) if queue_lengths else 0,
            'max_queue_length': np.max(queue_lengths) if queue_lengths else 0,
            'average_wait_time': np.mean(wait_times) if wait_times else 0,
            'max_wait_time': np.max(wait_times) if wait_times else 0,
            'total_queues_detected': len([r for r in recent_data if r.get('total_queues', 0) > 0]),
            'data_points_collected': len(recent_data)
        }
        
        return report
    
    def _find_peak_hour(self, data):
        """Find the busiest hour"""
        if not data:
            return "Unknown"
        
        hours = [record['timestamp'].hour for record in data if 'timestamp' in record]
        if not hours:
            return "Unknown"
            
        peak_hour = max(set(hours), key=hours.count)
        return f"{peak_hour}:00 - {peak_hour+1}:00"
    
    def _calculate_efficiency(self, data):
        """Calculate queue efficiency score"""
        wait_times = []
        for record in data:
            for key in record.keys():
                if key.startswith('queue_') and isinstance(record[key], dict):
                    queue_data = record[key]
                    if 'estimated_wait_time' in queue_data:
                        wait_times.append(queue_data['estimated_wait_time'])
        
        if not wait_times:
            return 0
            
        max_reasonable_wait = 600  # 10 minutes
        efficiency_scores = [max(0, 1 - (wait / max_reasonable_wait)) for wait in wait_times if wait > 0]
        
        return np.mean(efficiency_scores) * 100 if efficiency_scores else 0
    
    def plot_metrics(self, save_path=None):
        """Plot queue metrics over time"""
        if not self.history_data or len(self.history_data) < 2:
            print("Not enough data to plot")
            return
        
        # Extract data for plotting
        timestamps = [i for i in range(len(self.history_data))]
        people_counts = [record.get('total_people', 0) for record in self.history_data]
        queue_counts = [record.get('total_queues', 0) for record in self.history_data]
        
        # Extract queue lengths and wait times
        queue_lengths = []
        wait_times = []
        
        for record in self.history_data:
            current_lengths = []
            current_waits = []
            
            for key in record.keys():
                if key.startswith('queue_') and isinstance(record[key], dict):
                    queue_data = record[key]
                    if 'length' in queue_data:
                        current_lengths.append(queue_data['length'])
                    if 'estimated_wait_time' in queue_data:
                        current_waits.append(queue_data['estimated_wait_time'])
            
            queue_lengths.append(np.mean(current_lengths) if current_lengths else 0)
            wait_times.append(np.mean(current_waits) if current_waits else 0)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Queue length over time
        ax1.plot(timestamps, queue_lengths, 'b-', label='Avg Queue Length')
        ax1.set_title('Queue Length Over Time')
        ax1.set_xlabel('Time (frames)')
        ax1.set_ylabel('Queue Length')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Wait time over time
        ax2.plot(timestamps, wait_times, 'r-', label='Avg Wait Time')
        ax2.set_title('Estimated Wait Time Over Time')
        ax2.set_xlabel('Time (frames)')
        ax2.set_ylabel('Wait Time (seconds)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: People count over time
        ax3.plot(timestamps, people_counts, 'g-', label='People Count')
        ax3.set_title('Total People in Frame Over Time')
        ax3.set_xlabel('Time (frames)')
        ax3.set_ylabel('People Count')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Queue count over time
        ax4.plot(timestamps, queue_counts, 'm-', label='Queue Count')
        ax4.set_title('Number of Queues Over Time')
        ax4.set_xlabel('Time (frames)')
        ax4.set_ylabel('Queue Count')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved to {save_path}")
        else:
            plt.show()