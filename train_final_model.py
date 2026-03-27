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
        name="final_aug_model",
        exist_ok=True,

        # augmentation
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.08,
        scale=0.3,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
    )