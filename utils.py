from config import Config
from ultralytics import YOLO
import argparse
import sys
from pathlib import Path
from typing import Optional
import cv2

class UtilsFunction:
    def __init__(self, model_path:str, half=True, nms=True):
        self.model_path = Config.MODEL_NAME
        self.half = half
        self.nms = True


    def export_to_coreml(self,model_path:str, half:bool, nms:bool):
        model_path = self.model_path
        output_path = Optional[str] = None
        half = self.half
        nms = self.nms
        model = YOLO(model_path)
        exported_path = model.export(format='coreml',half=half, nms=nms,imgsz=640)
        return exported_path
    
    @staticmethod
    def _draw_box(frame, x1:int, y1:int, x2:int, y2:int,
                  track_id: Optional[int], cls_name:str, conf:float):
        cv2.rectangle(frame, (x1,y1), (x2,y2), Config.BOX_COLOR, 2)

        if track_id is not None:
            label = f"ID:{track_id} - {cls_name} ({conf:.2f})"
        else:
            label = f"{cls_name} ({conf:.2f})"

        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX,
            Config.FONT_SCALE, Config.FONT_THICKNESS
        )
        cv2.rectangle(frame, (x1,y1 - text_h - 10), (x1 + text_w + 5, y1),
                      Config.TEXT_BG_COLOR, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, Config.FONT_SCALE,
            Config.TEXT_COLOR, Config.FONT_THICKNESS
        )

        return frame

    @staticmethod
    def _draw_text_with_bg(frame, text: str, position: tuple[int, int]):
        (text_w, text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX,
            Config.FONT_SCALE, Config.FONT_THICKNESS
        )

        x, y = position

        cv2.rectangle(
            frame, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5),
            Config.TEXT_BG_COLOR, -1
        )

        cv2.putText(
            frame, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, Config.FONT_SCALE,
            Config.TEXT_COLOR, Config.FONT_THICKNESS
        )
    
    @staticmethod
    def _draw_stats(frame, current_count: int, class_counts: dict[str, int],
                    total_unique_ids: set, frame_count: int):
        y_offset = 30

        stats_text = f"Total Count: {current_count}"
        UtilsFunction._draw_text_with_bg(frame, stats_text, (10, y_offset))
        y_offset += 35

        for cls_name, count in class_counts.items():
            text = f"{cls_name}: {count}"
            UtilsFunction._draw_text_with_bg(frame, text, (10, y_offset))
            y_offset += 30

        y_offset += 10
        unique_text = f" Number of Unique Objects: {len(total_unique_ids)}"
        UtilsFunction._draw_text_with_bg(frame, unique_text, (10, y_offset))

        y_offset += 30
        fps_text = f"frame: {frame_count}"
        UtilsFunction._draw_text_with_bg(frame, fps_text, (10, y_offset))

        return frame
        
        

