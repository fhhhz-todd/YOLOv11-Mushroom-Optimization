from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11s.pt")

    model.train(
        data="E:/YOLOv11/mushroom/data.yaml",
        epochs=100,
        imgsz=640,
        batch=4,
        device=0,
        workers=4,
        project="E:/YOLOv11/runs",
        name="baseline_aug_v1",
        exist_ok=True,
        patience=20,

        # 温和数据增强
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.08,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.1,
    )