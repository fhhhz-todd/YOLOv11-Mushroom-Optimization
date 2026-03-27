from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO("yolo11n.pt")

    model.train(
        data="E:/YOLOv11/mushroom/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project="E:/YOLOv11/runs",
        name="baseline",
        exist_ok=True
    )