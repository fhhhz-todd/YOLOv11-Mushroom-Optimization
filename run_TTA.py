import json
from pathlib import Path
from ultralytics import YOLO


def main():
    model_path = "E:/YOLOv11/runs/baseline/weights/best.pt"
    data_yaml = "E:/YOLOv11/mushroom/data.yaml"
    save_dir = Path("E:/YOLOv11/runs/TTA")
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)

    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,          # Windows 下更稳
        augment=True,       # 关键：开启 TTA
        project="E:/YOLOv11/runs",
        name="TTA",
        exist_ok=True,
        save_json=True,
        plots=True,
        verbose=True,
    )

    results = {
        "mAP50-95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "mAP75": float(metrics.box.map75),
        "per_class_mAP50-95": [float(x) for x in metrics.box.maps],
    }

    print("\n===== Final TTA Metrics =====")
    print(f"mAP50-95: {results['mAP50-95']:.4f}")
    print(f"mAP50:    {results['mAP50']:.4f}")
    print(f"mAP75:    {results['mAP75']:.4f}")

    json_path = save_dir / "metrics_summary.json"
    txt_path = save_dir / "metrics_summary.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("TTA Evaluation Results\n")
        f.write("======================\n")
        f.write(f"mAP50-95: {results['mAP50-95']:.4f}\n")
        f.write(f"mAP50:    {results['mAP50']:.4f}\n")
        f.write(f"mAP75:    {results['mAP75']:.4f}\n")
        f.write("per_class_mAP50-95:\n")
        for i, v in enumerate(results["per_class_mAP50-95"]):
            f.write(f"  class_{i}: {v:.4f}\n")

    print(f"\nResults saved to: {save_dir}")


if __name__ == "__main__":
    main()