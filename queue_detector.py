import cv2
import numpy as np
from ultralytics import YOLO
from scipy.spatial import distance
from config import Config

class QueueDetector:
    def __init__(self):
        self.model = YOLO(Config.YOLO_MODEL)
        self.track_history = []
        self.people_positions = []
        self.queue_lines = []
        
    def detect_people(self, frame):
        """Detect people in the frame using YOLO"""
        results = self.model.track(frame, persist=True, classes=[Config.PERSON_CLASS_ID],
                                 conf=Config.CONFIDENCE_THRESHOLD, verbose=False)
        
        people_data = []
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confidences = results[0].boxes.conf.float().cpu().tolist()
            
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x, y, w, h = box
                people_data.append({
                    'track_id': track_id,
                    'center': (float(x), float(y)),
                    'bbox': (float(x-w/2), float(y-h/2), float(w), float(h)),
                    'confidence': conf
                })
                
        return people_data
    
    def form_queue_lines(self, people_data):
        """Form queue lines based on people positions"""
        if len(people_data) < 2:
            return []
        
        centers = [person['center'] for person in people_data]
        centers_array = np.array(centers)
        
        # Use DBSCAN-like approach to find people close to each other
        queue_lines = []
        used_indices = set()
        
        for i, center1 in enumerate(centers):
            if i in used_indices:
                continue
                
            current_queue = [i]
            used_indices.add(i)
            
            for j, center2 in enumerate(centers):
                if j in used_indices:
                    continue
                    
                dist = distance.euclidean(center1, center2)
                if dist < Config.MAX_QUEUE_DISTANCE:
                    current_queue.append(j)
                    used_indices.add(j)
            
            if len(current_queue) >= 2:
                # Sort by x-coordinate to form a line
                queue_centers = [centers[idx] for idx in current_queue]
                queue_centers.sort(key=lambda x: x[0])
                queue_lines.append(queue_centers)
                
        return queue_lines
    
    def process_frame(self, frame):
        """Process a single frame and return queue information"""
        people_data = self.detect_people(frame)
        self.queue_lines = self.form_queue_lines(people_data)
        
        return {
            'people_count': len(people_data),
            'queue_count': len(self.queue_lines),
            'queue_lengths': [len(line) for line in self.queue_lines],
            'people_data': people_data,
            'queue_lines': self.queue_lines
        }