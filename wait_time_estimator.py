import numpy as np
from collections import defaultdict, deque
from config import Config

class WaitTimeEstimator:
    def __init__(self):
        self.person_history = defaultdict(lambda: deque(maxlen=Config.FRAME_HISTORY))
        self.queue_history = defaultdict(lambda: deque(maxlen=Config.FRAME_HISTORY))
        self.service_times = []
        
    def update_person_movement(self, track_id, position, timestamp):
        """Update movement history for a person"""
        self.person_history[track_id].append((position, timestamp))
        
    def estimate_wait_time(self, queue_line, current_time):
        """Estimate wait time for a queue line"""
        if len(queue_line) < 2:
            return 0
            
        # Calculate movement speed of people in queue
        speeds = []
        for person_pos in queue_line:
            # This is a simplified estimation - in real scenario, you'd track actual movement
            speeds.append(0.5)  # Placeholder speed
            
        if not speeds:
            return len(queue_line) * 30  # Fallback: 30 seconds per person
            
        avg_speed = np.mean(speeds)
        
        # Simple linear estimation based on queue length and average service time
        if self.service_times:
            avg_service_time = np.mean(self.service_times[-10:])  # Last 10 service times
        else:
            avg_service_time = 30  # Default 30 seconds
            
        estimated_wait = len(queue_line) * avg_service_time
        
        return max(0, estimated_wait)
    
    def record_service_time(self, track_id, entry_time, exit_time):
        """Record service time when a person leaves the queue"""
        service_time = exit_time - entry_time
        if service_time > 0:
            self.service_times.append(service_time)
    
    def get_queue_metrics(self, queue_data, timestamp):
        """Get comprehensive queue metrics"""
        metrics = {}
        
        for i, queue_line in enumerate(queue_data.get('queue_lines', [])):
            wait_time = self.estimate_wait_time(queue_line, timestamp)
            metrics[f'queue_{i}'] = {
                'length': len(queue_line),
                'estimated_wait_time': wait_time,
                'position': queue_line[0] if queue_line else (0, 0)
            }
            
        metrics['total_queues'] = len(queue_data.get('queue_lines', []))
        metrics['total_people'] = queue_data.get('people_count', 0)
        
        return metrics