import json
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("E:/YOLOv11/runs/baseline_up/weights/best.pt")
    save_dir = Path("E:/YOLOv11/runs/TTA_up")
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
        name="TTA_up",
        exist_ok=True,
        save_json=True,
        plots=True,
        verbose=True,
    )

    results = {
        "P": float(metrics.box.mp),
        "R": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "mAP75": float(metrics.box.map75),
    }

    print("\n===== Final TTA_up Metrics =====")
    print(f"P:       {results['P']:.4f}")
    print(f"R:       {results['R']:.4f}")
    print(f"mAP50:   {results['mAP50']:.4f}")
    print(f"mAP50-95:{results['mAP50_95']:.4f}")
    print(f"mAP75:   {results['mAP75']:.4f}")

    with open(save_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(save_dir / "metrics_summary.txt", "w", encoding="utf-8") as f:
        for k, v in results.items():
            f.write(f"{k}: {v:.4f}\n")

    print(f"\nResults saved to: {save_dir}")