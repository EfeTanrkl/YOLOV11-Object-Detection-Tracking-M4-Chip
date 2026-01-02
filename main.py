import cv2
from ultralytics import YOLO
import argparse
import sys
from pathlib import Path
from typing import Optional
from config import Config
from utils import UtilsFunction
from tracker import ObjectTracker

def main():
    parser = argparse.ArgumentParser(
        description="YOLO11 Real Time Detection&Tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python yolo_tracker.py                     
  python yolo_tracker.py --source video.mp4  
  python yolo_tracker.py --export            
  python yolo_tracker.py --coreml           
  python yolo_tracker.py -o output.mp4       
        """
    )

    parser.add_argument(
        "--source", "-s",
        type=str,
        default="0",
        help="Video Source: '0' webcam, or video path"
    )

    parser.add_argument(
        "--export", "-e",
        action="store_true",
        help="Convert YOLO Model to coreML"
    )

    parser.add_argument(
        "--coreml", "-c",
        action="store_true",
        help="Use coreml model"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output path"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=Config.MODEL_NAME,
        help=f"YOLO model file (default: {Config.MODEL_NAME})"
    )

    args = parser.parse_args()

    # Model adını güncelle
    Config.MODEL_NAME = args.model


    if args.export:
        # CoreML'e dönüştür
        UtilsFunction.export_to_coreml(model_path=args.model)
    else:
        # Video takibi başlat
        ObjectTracker.run_video_tracking(
            source=args.source,
            use_coreml=args.coreml,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()







