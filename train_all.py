import json
import csv
from pathlib import Path
from ultralytics import YOLO

DATA = "E:/YOLOv11/mushroom/data.yaml"
RUNS = Path("E:/YOLOv11/runs")

COMMON_TRAIN_ARGS = dict(
    data=DATA,
    epochs=100,
    imgsz=640,
    batch=8,
    device=0,
    workers=4,
    project=str(RUNS),
    exist_ok=True,
)

COMMON_VAL_ARGS = dict(
    data=DATA,
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    workers=0,   # Windows 下 val 更稳
    save_json=True,
    plots=True,
    verbose=True,
)


def save_experiment_metrics(save_dir: Path, result: dict):
    save_dir.mkdir(parents=True, exist_ok=True)

    json_path = save_dir / "metrics_summary.json"
    txt_path = save_dir / "metrics_summary.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Experiment: {result['name']}\n")
        f.write("=" * 40 + "\n")
        f.write(f"P:         {result['P']:.4f}\n")
        f.write(f"R:         {result['R']:.4f}\n")
        f.write(f"mAP50:     {result['mAP50']:.4f}\n")
        f.write(f"mAP50-95:  {result['mAP50_95']:.4f}\n")
        f.write(f"mAP75:     {result['mAP75']:.4f}\n")
        f.write("\nPer-class mAP50-95:\n")
        for i, v in enumerate(result["per_class_mAP50_95"]):
            f.write(f"  class_{i}: {v:.4f}\n")


def evaluate_experiment(best_pt: str, exp_name: str, val_name: str):
    print(f"\n{'=' * 20} Evaluating {exp_name} {'=' * 20}")

    model = YOLO(best_pt)
    metrics = model.val(
        **COMMON_VAL_ARGS,
        project=str(RUNS),
        name=val_name,
        exist_ok=True,
    )

    result = {
        "name": exp_name,
        "P": float(metrics.box.mp),
        "R": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "mAP75": float(metrics.box.map75),
        "per_class_mAP50_95": [float(x) for x in metrics.box.maps],
    }

    print("\n===== Final Metrics =====")
    print(f"{exp_name} P:         {result['P']:.4f}")
    print(f"{exp_name} R:         {result['R']:.4f}")
    print(f"{exp_name} mAP50:     {result['mAP50']:.4f}")
    print(f"{exp_name} mAP50-95:  {result['mAP50_95']:.4f}")
    print(f"{exp_name} mAP75:     {result['mAP75']:.4f}")

    save_experiment_metrics(RUNS / val_name, result)
    return result


def save_final_summary(all_results):
    json_path = RUNS / "final_summary.json"
    csv_path = RUNS / "final_summary.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Experiment", "P", "R", "mAP50", "mAP50-95", "mAP75"])
        for r in all_results:
            writer.writerow([
                r["name"],
                f"{r['P']:.4f}",
                f"{r['R']:.4f}",
                f"{r['mAP50']:.4f}",
                f"{r['mAP50_95']:.4f}",
                f"{r['mAP75']:.4f}",
            ])


if __name__ == "__main__":
    all_results = []

    # =========================
    # 1. AUG
    # =========================
    #print("\n" + "=" * 20 + " Training AUG " + "=" * 20)
    #model = YOLO("yolo11n.pt")
    #model.train(
    #    **COMMON_TRAIN_ARGS,
    #    name="aug_exp",
    #    hsv_h=0.015,
    #    hsv_s=0.5,
    #    hsv_v=0.3,
    #    degrees=5.0,
    #    translate=0.08,
    #    scale=0.3,
    #    fliplr=0.5,
    #    mosaic=0.5,
    #    mixup=0.1,
    #)
    #all_results.append(
    #    evaluate_experiment(
    #        best_pt=str(RUNS / "aug_exp" / "weights" / "best.pt"),
    #        exp_name="AUG",
    #        val_name="aug_exp_eval",
    #    )
    #)

    # =========================
    # 2. CBAM
    # =========================
    print("\n" + "=" * 20 + " Training CBAM " + "=" * 20)
    model = YOLO("E:/YOLOv11/models/yolo11n_cbam.yaml")
    model.train(
        **COMMON_TRAIN_ARGS,
        name="cbam_exp",
    )
    all_results.append(
        evaluate_experiment(
            best_pt=str(RUNS / "cbam_exp" / "weights" / "best.pt"),
            exp_name="CBAM",
            val_name="cbam_exp_eval",
        )
    )

    # =========================
    # 3. ECA
    # =========================
    print("\n" + "=" * 20 + " Training ECA " + "=" * 20)
    model = YOLO("E:/YOLOv11/models/yolo11n_eca.yaml")
    model.train(
        **COMMON_TRAIN_ARGS,
        name="eca_exp",
    )
    all_results.append(
        evaluate_experiment(
            best_pt=str(RUNS / "eca_exp" / "weights" / "best.pt"),
            exp_name="ECA",
            val_name="eca_exp_eval",
        )
    )

    # =========================
    # Final summary
    # =========================
    print("\n" + "=" * 20 + " FINAL SUMMARY " + "=" * 20)
    for r in all_results:
        print(
            f"{r['name']} -> "
            f"P: {r['P']:.4f}, "
            f"R: {r['R']:.4f}, "
            f"mAP50: {r['mAP50']:.4f}, "
            f"mAP50-95: {r['mAP50_95']:.4f}, "
            f"mAP75: {r['mAP75']:.4f}"
        )

    save_final_summary(all_results)
    print(f"\nAll summaries saved to: {RUNS}")
    # =========================
    # 4. P2 small head
    # =========================
    print("\n" + "=" * 20 + " Training P2 " + "=" * 20)
    model = YOLO("E:/YOLOv11/models/yolo11n_p2.yaml")
    model.train(
        **COMMON_TRAIN_ARGS,
        name="p2_exp",
    )
    all_results.append(
        evaluate_experiment(
            best_pt=str(RUNS / "p2_exp" / "weights" / "best.pt"),
            exp_name="P2",
            val_name="p2_exp_eval",
        )
    )