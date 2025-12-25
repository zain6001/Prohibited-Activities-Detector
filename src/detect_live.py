"""Detection using video files or images"""

import sys
import cv2
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog



# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.detector import CigaretteVapeDetector
from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger




def select_input_source():
    """
    Let user choose input source: video file or image file
    Returns: (source_type, source_path)
        source_type: 'video' or 'image'
        source_path: file path
    """
    # Ask user what they want to use
    print("\n" + "="*60)
    print("CIGARETTE & VAPE DETECTION")
    print("="*60)
    choice = input("\nSelect input source:\n"
                   "1. Video file\n"
                   "2. Image file\n"
                   "Enter choice (1-2): ").strip()

    # Create Tkinter root for file dialogs
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    root.attributes('-topmost', True)  # Bring dialog to front
    root.focus_force()  # Force focus

    if choice == '1':
        print("\nOpening file browser for video selection...")
        print("Please select a video file from the dialog window...")
        root.update()  # Process pending events

        file_path = filedialog.askopenfilename(
            parent=root,
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"),
                ("All files", "*.*")
            ]
        )
        root.destroy()

        if file_path:
            print(f"Selected: {file_path}")
            return 'video', file_path
        else:
            print("No file selected. Exiting...")
            sys.exit(0)

    elif choice == '2':
        print("\nOpening file browser for image selection...")
        print("Please select an image file from the dialog window...")
        root.update()  # Process pending events

        file_path = filedialog.askopenfilename(
            parent=root,
            title="Select Image File",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        root.destroy()

        if file_path:
            print(f"Selected: {file_path}")
            return 'image', file_path
        else:
            print("No file selected. Exiting...")
            sys.exit(0)

    else:
        root.destroy()
        print("Invalid choice. Exiting...")
        sys.exit(0)


def process_image(image_path, detector, logger):
    """Process a single image"""
    logger.info(f"Processing image: {image_path}")

    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        logger.error(f"Failed to load image: {image_path}")
        return 'next'

    # Run detection
    detections, annotated_frame = detector.detect(frame)

    # Draw detection info
    info_text = f"Detections: {len(detections)}"
    cv2.putText(
        annotated_frame,
        info_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Draw instructions
    cv2.putText(
        annotated_frame,
        "Press 'q' to quit | 's' to save | 'n' for next",
        (10, annotated_frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    # Log detections
    if detections:
        for i, det in enumerate(detections):
            logger.info(
                f"Detection {i+1}: {det['class_name']} "
                f"(conf: {det['confidence']:.2f})"
            )
    else:
        logger.info("No detections found")

    # Show image
    cv2.imshow('Cigarette & Vape Detection', annotated_frame)

    # Wait for key press
    while True:
        key = cv2.waitKey(0) &    0xFF

        if key == ord('q') or key == 27:  # q or ESC
            return 'quit'
        elif key == ord('s'):
            # Save screenshot
            screenshot_path = Path('screenshots')
            screenshot_path.mkdir(exist_ok=True)
            filename = screenshot_path / f"detection_{Path(image_path).stem}_{int(time.time())}.jpg"
            cv2.imwrite(str(filename), annotated_frame)
            logger.info(f"Screenshot saved: {filename}")
        elif key == ord('n'):
            return 'next'




def main():
    """Run detection on video file or image"""
    logger = setup_logger("live_detection")
    logger.info("Starting detection application...")

    # Get input source from user
    source_type, source_path = select_input_source()
    logger.info(f"Input source: {source_type}")
    logger.info(f"File: {source_path}")

    # Load configuration
    config_loader = ConfigLoader()

    # Get detection config
    confidence = config_loader.get('detect.confidence', 0.5)
    iou_threshold = config_loader.get('detect.iou_threshold', 0.45)
    device = config_loader.get('detect.device', 'cpu')

    # Check for trained model
    model_path = Path('runs/train/cigarette_vape_detector/weights/best.pt')
    if not model_path.exists():
        logger.warning("Trained model not found. Please train the model first using train.py")
        logger.info("Using pretrained YOLOv8n as fallback (won't detect cigarettes/vapes properly)")
        model_path = 'yolov8n.pt'

    # Initialize detector
    detector = CigaretteVapeDetector(
        model_path=str(model_path),
        confidence=confidence,
        iou_threshold=iou_threshold,
        device=device
    )

    # Handle different input sources
    if source_type == 'image':
        # Process single image
        process_image(source_path, detector, logger)
        cv2.destroyAllWindows()
        logger.info("Application closed")
        return

    # For video file
    if source_type == 'video':
        # Use video file
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video file: {source_path}")
            return
        logger.info(f"Opened video file: {source_path}")
        logger.info("Press 'q' to quit, 's' to save screenshot, 'p' to pause")

    # FPS calculation
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    paused = False

    try:
        while True:
            # Read frame
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    logger.info("Video ended")
                    break
            else:
                ret = True  # Keep last frame when paused

            if not ret:
                logger.warning("Failed to read frame")
                break

            # Run detection (skip if paused to save processing)
            if not paused:
                detections, annotated_frame = detector.detect(frame)
            else:
                annotated_frame = frame.copy()
                detections = []

            # Calculate FPS
            if not paused:
                fps_counter += 1
                if time.time() - fps_start_time >= 1.0:
                    current_fps = fps_counter
                    fps_counter = 0
                    fps_start_time = time.time()

            # Draw FPS and detection count
            status = "PAUSED" if paused else f"FPS: {current_fps}"
            info_text = f"{status} | Detections: {len(detections)}"
            cv2.putText(
                annotated_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if paused else (0, 255, 0),
                2
            )

            # Draw instructions
            instruction_text = "Press 'q' to quit | 's' to save | 'p' to pause"

            cv2.putText(
                annotated_frame,
                instruction_text,
                (10, annotated_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # Display detections info
            if detections and not paused:
                for i, det in enumerate(detections):
                    logger.info(
                        f"Detection {i+1}: {det['class_name']} "
                        f"(conf: {det['confidence']:.2f})"
                    )

            # Show frame
            cv2.imshow('Cigarette & Vape Detection', annotated_frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # q or ESC
                logger.info("Quit requested by user")
                break
            elif key == ord('s'):
                # Save screenshot
                screenshot_path = Path('screenshots')
                screenshot_path.mkdir(exist_ok=True)
                filename = screenshot_path / f"detection_{int(time.time())}.jpg"
                cv2.imwrite(str(filename), annotated_frame)
                logger.info(f"Screenshot saved: {filename}")
            elif key == ord('p'):
                # Toggle pause
                paused = not paused
                logger.info(f"Video {'paused' if paused else 'resumed'}")

    except KeyboardInterrupt:
        logger.info("Interrupted by user")

    except Exception as e:
        logger.error(f"Error during detection: {str(e)}")
        raise

    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Application closed")


if __name__ == "__main__":
    main()



