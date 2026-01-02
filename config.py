class Config:
    MODEL_NAME: str = "yolo11m.pt"
    COREML_MODEL: str = "yolo11m.mlpackage"

    TARGET_CLASSES: list[int] = [0,1,2,3,5,7]

    CLASS_NAMES: dict[int, str] = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    BOX_COLOR: tuple[int, int, int] = (0, 255, 0) # green
    TEXT_COLOR: tuple[int, int, int] = (255, 255, 255) # white
    TEXT_BG_COLOR: tuple[int, int, int] = (0, 0, 0) # black
    FONT_SCALE: float = 0.6
    FONT_THICKNESS: int = 2

    IOU_THRESHOLD: float = 0.5
    CONFIDENCE_THRESHOLD: float = 0.5
