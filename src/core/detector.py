"""Object detector using YOLO"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
from ultralytics import YOLO
from ..utils.logger import setup_logger


class CigaretteVapeDetector:
    """Cigarette and Vape detector using YOLOv8"""

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'cpu'
    ):
        """
        Initialize detector

        Args:
            model_path: Path to trained YOLO model
            confidence: Confidence threshold for detections
            iou_threshold: IOU threshold for NMS
            device: Device to run inference on ('cpu' or '0' for GPU)
        """
        self.logger = setup_logger("detector")
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device

        # Load model
        self.model = self._load_model(model_path)
        self.class_names = ['cigarette', 'vape']

        self.logger.info(f"Detector initialized with confidence={confidence}")

    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLO model"""
        model_file = Path(model_path)

        if not model_file.exists():
            self.logger.warning(f"Model not found at {model_path}, using pretrained YOLOv8n")
            model = YOLO('yolov8n.pt')
        else:
            self.logger.info(f"Loading model from {model_path}")
            model = YOLO(model_path)

        return model

    def detect(self, frame: np.ndarray) -> Tuple[List, np.ndarray]:
        """
        Detect cigarettes and vapes in frame

        Args:
            frame: Input image frame

        Returns:
            Tuple of (detections, annotated_frame)
        """
        # Run inference
        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []
        annotated_frame = frame.copy()

        if results and len(results) > 0:
            result = results[0]

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls_id in zip(boxes, confidences, class_ids):
                    x1, y1, x2, y2 = map(int, box)

                    # Get class name
                    class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"Class {cls_id}"

                    detection = {
                        'bbox': (x1, y1, x2, y2),
                        'confidence': float(conf),
                        'class_id': int(cls_id),
                        'class_name': class_name
                    }
                    detections.append(detection)

                    # Draw bounding box and label
                    annotated_frame = self._draw_detection(
                        annotated_frame, x1, y1, x2, y2, class_name, conf
                    )

        return detections, annotated_frame

    def _draw_detection(
        self,
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        class_name: str,
        confidence: float
    ) -> np.ndarray:
        """Draw detection on frame"""
        # Color coding: red for cigarette, blue for vape
        color = (0, 0, 255) if class_name == 'cigarette' else (255, 0, 0)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        label = f"{class_name}: {confidence:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )

        cv2.rectangle(
            frame,
            (x1, y1 - label_height - 10),
            (x1 + label_width, y1),
            color,
            -1
        )

        # Draw label text
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return frame

