from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11s.pt")

    model.train(
        data="E:/YOLOv11/mushroom/data.yaml",
        epochs=100,
        imgsz=832,
        batch=4,
        device=0,
        workers=4,
        project="E:/YOLOv11/runs",
        name="baseline_up_s",
        exist_ok=True,
        patience=20
    )