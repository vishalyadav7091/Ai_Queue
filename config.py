import cv2

class Config:
    # YOLO model configuration
    YOLO_MODEL = "yolov8n.pt"  # Will be downloaded automatically
    CONFIDENCE_THRESHOLD = 0.5
    PERSON_CLASS_ID = 0  # COCO dataset person class
    
    # Queue detection parameters
    QUEUE_REGION_HEIGHT = 100  # Height of queue detection region in pixels
    MAX_QUEUE_DISTANCE = 200   # Max distance between people in queue (pixels)
    
    # Wait time estimation
    FRAME_HISTORY = 30  # Number of frames to keep for tracking
    MIN_DETECTION_TIME = 10  # Minimum frames to consider stable detection
    
    # Visualization
    COLORS = {
        'person': (0, 255, 0),
        'queue_line': (255, 0, 0),
        'wait_time': (0, 0, 255),
        'analytics': (255, 255, 0)
    }
    
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.6
    FONT_THICKNESS = 2
#..............DATABASE CONNECTOR..................
    class Config:
        YOLO_MODEL = 'yolov8n.pt'  # Path to your YOLO model
    PERSON_CLASS_ID = 0
    CONFIDENCE_THRESHOLD = 0.5
    MAX_QUEUE_DISTANCE = 50  # Pixels for queue formation
    QUEUE_ALERT_THRESHOLD = 5  # Max queue length before alert
    WAIT_TIME_ALERT_THRESHOLD = 300  # Seconds (5 min) before wait alert
    VIDEO_SOURCE = 0  # 0 for webcam, or path to video file
    DB_URI = 'sqlite:///queue_analytics.db'  # SQLite database