import cv2
from ultralytics import YOLO
from config import Config
from pathlib import Path
import sys
from utils import UtilsFunction
from typing import Optional
import argparse
class ObjectTracker:
    def __init__(self, model_path: str = Config.MODEL_NAME, use_coreml: bool = False, device: str = "mps"):
        self.device = device
        self.use_coreml = use_coreml

        if use_coreml:
            coreml_path = Path(Config.COREML_MODEL)
            if not coreml_path.exists():
                print(f"[!] Cannot find coreML Model: {coreml_path}")
                sys.exit(1)
            model_path = str(coreml_path)

        print(f"[*] Loading Model: {model_path}")
        print(f"[*] Device: {device}")

        self.model = YOLO(model_path)

        self.frame_count: int = 0
        self.total_unique_ids: set[int] = set()

    def process_frame(self, frame, target_classes: list[int] = Config.TARGET_CLASSES, conf_threshold: float = Config.CONFIDENCE_THRESHOLD,) -> tuple:
        self.frame_count += 1

        results = self.model.track(source=frame, persist=True, conf=conf_threshold, iou=Config.IOU_THRESHOLD, classes=target_classes, device=self.device, verbose=False,)

        current_count = 0
        class_counts: dict[str, int] = {}

        if results and len(results) > 0:
            result = results[0]

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes

                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    cls_name = Config.CLASS_NAMES.get(cls_id, f"class_{cls_id}")

                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0])
                        self.total_unique_ids.add(track_id)

                    current_count += 1
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                    frame = UtilsFunction._draw_box(frame, x1, y1 , x2 ,y2 ,track_id, cls_name, conf)
        frame = UtilsFunction._draw_stats(frame, current_count, class_counts, self.total_unique_ids, self.frame_count)

        return frame, current_count, class_counts
    
    def run_video_tracking(source: str = '0', use_coreml: bool = False, output_path: Optional[str] = None):
        if source == '0' or source.isdigit():
            cap = cv2.VideoCapture(int(source))
            print(f"[*] Webcam is opening (index: {source})...")
        else:
            if not Path(source).exists():
                print(f"[!] Cannot find video file: {source}")
                sys.exit(1)
            cap = cv2.VideoCapture(source)
            print(f"[*] Video file is opening: {source}")
        
        if not cap.isOpened():
            print("[!] Video source cannot opened!")
            sys.exit(1)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[*] Output will save: {output_path}")
    
        device = "mps" if not use_coreml else "cpu"
        tracker = ObjectTracker(use_coreml=use_coreml, device=device)

        print("\nTracking start\n")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                processed_frame, count, class_counts = tracker.process_frame(frame)

                cv2.imshow('YOLO11 Object Detection and Tracking', processed_frame)

                if writer:
                    writer.write(processed_frame)
                
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[*] Pressed q exit by user")
                    break
        except KeyboardInterrupt:
            print("\n[*] Stopped by keyboard")
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            


        
        
                    


