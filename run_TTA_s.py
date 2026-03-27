from ultralytics import YOLO
import json
from pathlib import Path

if __name__ == "__main__":
    model = YOLO("E:/YOLOv11/runs/baseline_up_s/weights/best.pt")

    save_dir = Path("E:/YOLOv11/runs/TTA_up_s")
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics = model.val(
        data="E:/YOLOv11/mushroom/data.yaml",
        split="test",
        imgsz=832,
        batch=4,
        device=0,
        workers=0,
        augment=True,
        project="E:/YOLOv11/runs",
        name="TTA_up_s",
        exist_ok=True,
    )

    results = {
        "P": float(metrics.box.mp),
        "R": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }

    print(results)