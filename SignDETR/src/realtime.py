import argparse
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import torch

from model import DETR
from utils.boxes import rescale_bboxes
from utils.camera import list_available_cameras, list_serial_ports, open_camera
from utils.gesture_speech import (
    GestureSequenceRecognizer,
    SequentialSpeechEngine,
    is_valid_hand_box,
)
from utils.logger import get_logger
from utils.rich_handlers import DetectionHandler
from utils.setup import get_classes, get_colors, get_phrases

parser = argparse.ArgumentParser(description="Real-time SignDETR detection with laptop camera (or optional external ESP32-CAM) and TTS")
parser.add_argument("--camera", type=int, default=None, help="Camera index (defaults to 0 for built-in laptop camera)")
parser.add_argument("--serial-port", type=str, default=None, help="USB Serial port for ESP32-CAM JPEG stream (e.g. COM3)")
parser.add_argument("--baud", type=int, default=921600, help="Baud rate for --serial-port (default: 921600)")
parser.add_argument("--stream-url", type=str, default=None, help="Optional ESP32-CAM MJPEG URL (e.g. http://192.168.1.50:81/stream)")
parser.add_argument("--allow-laptop-cam", action="store_true", default=True, help="Allow built-in laptop camera (index 0, enabled by default)")
parser.add_argument("--conf", type=float, default=0.35, help="Minimum confidence threshold for displaying bounding boxes (default: 0.35)")
parser.add_argument("--speak-conf", type=float, default=0.70, help="Minimum confidence threshold (> 0.70) required to predict/speak a word (default: 0.70)")
parser.add_argument("--cooldown", type=float, default=1.5, help="Minimum gap in seconds between consecutive spoken predictions (default: 1.5)")
parser.add_argument("--min-skin-ratio", type=float, default=0.0, help="Minimum YCrCb skin-pixel ratio inside bbox to reject background (default: 0.0 disabled)")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint (defaults to checkpoints/latest_model.pt if present, else pretrained/4426_model.pt)")
parser.add_argument("--list-cameras", action="store_true", help="List available OpenCV camera indices & COM ports and exit")
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LATEST_CKPT = PROJECT_ROOT / "checkpoints" / "latest_model.pt"
DEFAULT_CKPT = PROJECT_ROOT / "pretrained" / "4426_model.pt"
CHECKPOINT_PATH = Path(args.checkpoint) if args.checkpoint else (LATEST_CKPT if LATEST_CKPT.exists() else DEFAULT_CKPT)

# Initialize logger and handlers
logger = get_logger("realtime")
detection_handler = DetectionHandler()

logger.print_banner()

if args.list_cameras:
    cams = list_available_cameras()
    ports = list_serial_ports()
    logger.realtime(f"Available OpenCV camera indices: {cams}")
    logger.realtime(f"Available USB Serial COM ports: {ports}")
    sys.exit(0)

logger.realtime("Initializing real-time sign language detection...")

transforms = A.Compose(
    [
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        A.ToTensorV2(),
    ]
)

CLASSES = get_classes()
COLORS = get_colors()
PHRASES = get_phrases()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DETR(num_classes=len(CLASSES)).to(device)
model.eval()
model.load_pretrained(str(CHECKPOINT_PATH))

selected_camera = args.camera
if selected_camera is None and args.serial_port is None and args.stream_url is None:
    selected_camera = 0

logger.realtime("Starting camera capture...")
try:
    cap, camera_source = open_camera(
        camera_index=selected_camera,
        serial_port=args.serial_port,
        baud=args.baud,
        stream_url=args.stream_url,
        allow_laptop_cam=args.allow_laptop_cam,
    )
except Exception as e:
    logger.error(str(e))
    sys.exit(1)

if not cap.isOpened():
    logger.error(f"Could not open camera ({camera_source})")
    sys.exit(1)
logger.success(f"Connected to {camera_source}")

# Initialize temporal gesture recognizer & sequential TTS engine
gesture_recognizer = GestureSequenceRecognizer(
    window_size=4,
    min_consistent_frames=3,
    reset_empty_frames=15,
    cooldown_seconds=args.cooldown,
    phrase_map=PHRASES,
)
speech_engine = SequentialSpeechEngine()

# Initialize performance tracking
frame_count = 0
fps_start_time = time.time()

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read frame from camera")
            break

        frame_h, frame_w = frame.shape[:2]

        # Time the inference (convert OpenCV BGR frame to RGB for model)
        inference_start = time.time()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        transformed = transforms(image=rgb_frame)
        input_tensor = torch.unsqueeze(transformed["image"], dim=0).to(device)
        with torch.no_grad():
            result = model(input_tensor)
        inference_time = (time.time() - inference_start) * 1000  # Convert to ms

        full_probs = result["pred_logits"].softmax(-1)
        probabilities = full_probs[:, :, :-1]
        no_obj_probs = full_probs[:, :, -1]
        max_probs, max_classes = probabilities.max(-1)
        keep_mask = (max_probs > args.conf) & (max_probs > no_obj_probs)

        batch_indices, query_indices = torch.where(keep_mask)

        norm_boxes = result["pred_boxes"][batch_indices, query_indices, :].cpu()
        bboxes = rescale_bboxes(norm_boxes, (frame_w, frame_h))
        classes = max_classes[batch_indices, query_indices].cpu()
        probas = max_probs[batch_indices, query_indices].cpu()

        # Prepare detection results for logging (rejecting background false positives)
        detections = []
        for bclass, bprob, bbox, nbox in zip(classes, probas, bboxes, norm_boxes):
            bclass_idx = int(bclass.item())
            bprob_val = float(bprob.item())
            x1, y1, x2, y2 = bbox.detach().numpy()
            cx, cy, nw, nh = nbox.detach().numpy()

            if not is_valid_hand_box(
                frame,
                (float(x1), float(y1), float(x2), float(y2)),
                (float(cx), float(cy), float(nw), float(nh)),
                min_skin_ratio=args.min_skin_ratio,
            ):
                continue

            detections.append(
                {
                    "class": CLASSES[bclass_idx],
                    "confidence": bprob_val,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                }
            )

            # Convert RGB color from config.json to BGR for OpenCV
            r, g, b = COLORS[bclass_idx]
            bgr_color = (int(b), int(g), int(r))

            # Draw bounding boxes on frame
            pt1 = (max(0, int(x1)), max(0, int(y1)))
            pt2 = (min(frame_w, int(x2)), min(frame_h, int(y2)))
            frame = cv2.rectangle(frame, pt1, pt2, bgr_color, 3)
            frame_text = f"{CLASSES[bclass_idx]} - {bprob_val:.2f}"
            label_y = max(30, pt1[1])
            frame = cv2.rectangle(
                frame, (pt1[0], label_y - 30), (pt1[0] + 260, label_y), bgr_color, -1
            )
            frame = cv2.putText(
                frame,
                frame_text,
                (pt1[0] + 4, label_y - 8),
                cv2.FONT_HERSHEY_DUPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # 1. Predict first: only commit/speak when confidence > speak_conf (70%)
        top_det = max(detections, key=lambda d: d["confidence"]) if detections else None
        confident_gesture = (
            top_det["class"]
            if (top_det is not None and top_det["confidence"] > args.speak_conf)
            else None
        )
        new_phrase = gesture_recognizer.update(confident_gesture)

        # 2. Display prediction & HUD on screen first, then speak sequentially
        live_text = f"{top_det['class']} ({top_det['confidence']:.2f})" if top_det else "None"
        latest_text = gesture_recognizer.latest_gesture_text or "Waiting..."
        sentence_text = gesture_recognizer.get_sentence() or "(waiting for sign...)"
        speech_status = speech_engine.get_status()
        hud_top = max(0, frame_h - 115)
        cv2.rectangle(frame, (0, hud_top), (frame_w, frame_h), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"Live: {live_text}   |   Last: {latest_text}   |   Speech: {speech_status}",
            (12, frame_h - 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 220, 100),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Sentence: {sentence_text}",
            (12, frame_h - 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "[q] Quit   [c] Clear sentence   [s] Speak sentence",
            (12, frame_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Frame", frame)

        # 3. Log prediction and enqueue speech after displaying the predicted output
        if new_phrase is not None:
            sentence = gesture_recognizer.get_sentence()
            logger.detection(f"Predicted: '{new_phrase}' | Sentence: \"{sentence}\"")
            speech_engine.speak(new_phrase)

        # Calculate FPS
        frame_count += 1
        if frame_count % 30 == 0:  # Log every 30 frames
            elapsed_time = time.time() - fps_start_time
            fps = 30 / elapsed_time

            # Log detection results and performance
            if detections:
                detection_handler.log_detections(detections, frame_id=frame_count)
            detection_handler.log_inference_time(inference_time, fps)

            # Reset FPS counter
            fps_start_time = time.time()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            logger.realtime("Stopping real-time detection...")
            break
        elif key == ord("c"):
            gesture_recognizer.clear()
            logger.realtime("Sentence cleared.")
        elif key == ord("s"):
            full_sentence = gesture_recognizer.get_sentence()
            if full_sentence:
                speech_engine.speak(full_sentence)
finally:
    speech_engine.stop()
    cap.release()
    cv2.destroyAllWindows() 
