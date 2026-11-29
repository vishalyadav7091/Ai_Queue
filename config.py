
class Config:

    # YOLO Model Configuration
    YOLO_MODEL = "yolov8n.pt"
    PERSON_CLASS_ID = 0
    CONFIDENCE_THRESHOLD = 0.5

    # Queue Detection
    QUEUE_REGION_HEIGHT = 100
    MAX_QUEUE_DISTANCE = 200
    QUEUE_ALERT_THRESHOLD = 5

    # Waiting Time
    FRAME_HISTORY = 30
    MIN_DETECTION_TIME = 10
    WAIT_TIME_ALERT_THRESHOLD = 300

    # Video Configuration
    VIDEO_SOURCE = 0

    # Database
    DB_URI = "sqlite:///queue_analytics.db"

    # Visualization Colors (BGR)
    COLORS = {
        "person": (0, 255, 0),
        "queue_line": (255, 0, 0),
        "wait_time": (0, 0, 255),
        "analytics": (255, 255, 0)
    }

    FONT_SCALE = 0.6
    FONT_THICKNESS = 2
