from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")

    model.train(
        data="E:/YOLOv11/mushroom/data.yaml",
        epochs=200,          
        imgsz=832,           
        batch=4,            
        device=0,
        workers=4,
        project="E:/YOLOv11/runs",
        name="baseline_up",
        exist_ok=True,
        patience=50,   
    )