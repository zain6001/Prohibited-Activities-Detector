"""Camera capture and management"""

import cv2
import numpy as np
from typing import Optional, Tuple
from ..utils.logger import setup_logger


class CameraCapture:
    """Handle camera capture and frame processing"""

    def __init__(
        self,
        source: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30
    ):
        """
        Initialize camera capture

        Args:
            source: Camera source (0 for default webcam)
            width: Frame width
            height: Frame height
            fps: Frames per second
        """
        self.logger = setup_logger("camera")
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None

    def start(self) -> bool:
        """
        Start camera capture

        Returns:
            True if successful, False otherwise
        """
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.logger.error(f"Failed to open camera source: {self.source}")
            return False

        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.logger.info(
            f"Camera started: {actual_width}x{actual_height} @ {actual_fps} FPS"
        )

        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read frame from camera

        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.logger.info("Camera released")

    def is_opened(self) -> bool:
        """Check if camera is opened"""
        return self.cap is not None and self.cap.isOpened()

