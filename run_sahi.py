import json
from pathlib import Path
from typing import List, Dict, Tuple

import yaml
from PIL import Image
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# =========================
# 配置区：按你的路径填写
# =========================
DATA_YAML = "E:/YOLOv11/mushroom/data.yaml"
MODEL_PATH = "E:/YOLOv11/runs/baseline/weights/best.pt"
OUTPUT_DIR = "E:/YOLOv11/runs/SAHI"

# SAHI 参数
SLICE_HEIGHT = 320
SLICE_WIDTH = 320
OVERLAP_HEIGHT_RATIO = 0.2
OVERLAP_WIDTH_RATIO = 0.2
CONF_THRESHOLD = 0.25
DEVICE = "cuda:0"   # 没GPU可改成 "cpu"


def load_data_yaml(yaml_path: str) -> dict:
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def get_image_files(image_dir: Path) -> List[Path]:
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    files = []
    for ext in exts:
        files.extend(image_dir.glob(ext))
    return sorted(files)


def yolo_label_to_coco_bbox(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
) -> List[float]:
    x = (x_center - width / 2.0) * img_w
    y = (y_center - height / 2.0) * img_h
    w = width * img_w
    h = height * img_h
    return [x, y, w, h]


def coco_bbox_to_yolo(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> Tuple[float, float, float, float]:
    x_center = (x + w / 2.0) / img_w
    y_center = (y + h / 2.0) / img_h
    width = w / img_w
    height = h / img_h
    return x_center, y_center, width, height


def build_categories(names) -> List[Dict]:
    categories = []
    if isinstance(names, dict):
        items = sorted((int(k), v) for k, v in names.items())
        for k, v in items:
            categories.append({"id": k + 1, "name": str(v)})
    elif isinstance(names, list):
        for i, name in enumerate(names):
            categories.append({"id": i + 1, "name": str(name)})
    else:
        raise ValueError("data.yaml 中 names 格式不正确。")
    return categories


def build_ground_truth_coco(
    image_dir: Path,
    label_dir: Path,
    categories: List[Dict],
    output_json: Path,
) -> Tuple[dict, Dict[str, int], Dict[int, Tuple[int, int]]]:
    images = []
    annotations = []
    image_id_map = {}
    image_size_map = {}
    ann_id = 1

    image_files = get_image_files(image_dir)

    for img_id, img_path in enumerate(image_files, start=1):
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": img_w,
                "height": img_h,
            }
        )
        image_id_map[img_path.name] = img_id
        image_size_map[img_id] = (img_w, img_h)

        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            bbox = yolo_label_to_coco_bbox(
                x_center, y_center, width, height, img_w, img_h
            )
            area = bbox[2] * bbox[3]

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,  # COCO 类别从 1 开始
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_gt = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco_gt, f, ensure_ascii=False, indent=2)

    return coco_gt, image_id_map, image_size_map


def run_sahi_predictions(
    model_path: str,
    image_dir: Path,
    image_id_map: Dict[str, int],
    output_dir: Path,
) -> List[Dict]:
    vis_dir = output_dir / "visuals"
    txt_dir = output_dir / "labels"
    ensure_dir(vis_dir)
    ensure_dir(txt_dir)

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        confidence_threshold=CONF_THRESHOLD,
        device=DEVICE,
    )

    predictions_coco = []
    image_files = get_image_files(image_dir)

    for idx, img_path in enumerate(image_files, start=1):
        result = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,
            overlap_height_ratio=OVERLAP_HEIGHT_RATIO,
            overlap_width_ratio=OVERLAP_WIDTH_RATIO,
        )

        image_id = image_id_map[img_path.name]

        # 保存可视化图
        result.export_visuals(
            export_dir=str(vis_dir),
            file_name=img_path.stem,
            hide_labels=False,
            hide_conf=False,
        )

        # 保存 YOLO 预测 txt
        txt_path = txt_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        with open(txt_path, "w", encoding="utf-8") as f:
            for obj in result.object_prediction_list:
                x1 = obj.bbox.minx
                y1 = obj.bbox.miny
                x2 = obj.bbox.maxx
                y2 = obj.bbox.maxy
                score = float(obj.score.value)
                cat_id = int(obj.category.id)  # 这里通常是 0-based

                w = x2 - x1
                h = y2 - y1

                # COCO 预测
                predictions_coco.append(
                    {
                        "image_id": image_id,
                        "category_id": cat_id + 1,  # COCO 类别从 1 开始
                        "bbox": [x1, y1, w, h],
                        "score": score,
                    }
                )

                # YOLO txt 预测
                x_center, y_center, ww, hh = coco_bbox_to_yolo(
                    x1, y1, w, h, img_w, img_h
                )
                f.write(
                    f"{cat_id} {x_center:.6f} {y_center:.6f} "
                    f"{ww:.6f} {hh:.6f} {score:.6f}\n"
                )

        print(f"[{idx}/{len(image_files)}] SAHI done: {img_path.name}")

    pred_json = output_dir / "predictions_coco.json"
    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(predictions_coco, f, ensure_ascii=False, indent=2)

    return predictions_coco


def evaluate_coco(gt_json: Path, pred_json: Path) -> Dict[str, float]:
    coco_gt = COCO(str(gt_json))
    coco_dt = coco_gt.loadRes(str(pred_json))

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats

    metrics = {
        "mAP50_95": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "Recall_maxDets_1": float(stats[6]),
        "Recall_maxDets_10": float(stats[7]),
        "Recall_maxDets_100": float(stats[8]),
    }

    # 额外估算一个 Precision@0.5（宏观近似，不是 Ultralytics 控制台那种逐类均值格式）
    # 为了避免误导，这里保存为 coco_eval_primary_precision，论文里建议仍以 mAP/AR 为主。
    metrics["coco_primary_precision_proxy"] = float(stats[1])

    return metrics


def save_summary(metrics: Dict[str, float], output_dir: Path):
    summary_json = output_dir / "metrics_summary.json"
    summary_txt = output_dir / "metrics_summary.txt"

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("SAHI Evaluation Results\n")
        f.write("=======================\n")
        f.write(f"mAP50-95: {metrics['mAP50_95']:.4f}\n")
        f.write(f"mAP50:    {metrics['mAP50']:.4f}\n")
        f.write(f"mAP75:    {metrics['mAP75']:.4f}\n")
        f.write(f"Recall@1:   {metrics['Recall_maxDets_1']:.4f}\n")
        f.write(f"Recall@10:  {metrics['Recall_maxDets_10']:.4f}\n")
        f.write(f"Recall@100: {metrics['Recall_maxDets_100']:.4f}\n")
        f.write(
            f"Precision(proxy): {metrics['coco_primary_precision_proxy']:.4f}\n"
        )


def main():
    output_dir = Path(OUTPUT_DIR)
    ensure_dir(output_dir)

    cfg = load_data_yaml(DATA_YAML)
    base_path = Path(cfg["path"])
    test_image_dir = base_path / cfg["test"]
    test_label_dir = base_path / "test" / "labels"

    if not test_image_dir.exists():
        raise FileNotFoundError(f"未找到 test 图片目录: {test_image_dir}")
    if not test_label_dir.exists():
        raise FileNotFoundError(f"未找到 test 标签目录: {test_label_dir}")

    categories = build_categories(cfg["names"])

    gt_json = output_dir / "gt_coco.json"
    pred_json = output_dir / "predictions_coco.json"

    print("Step 1/4: Building COCO GT...")
    _, image_id_map, _ = build_ground_truth_coco(
        test_image_dir, test_label_dir, categories, gt_json
    )

    print("Step 2/4: Running SAHI inference...")
    run_sahi_predictions(
        model_path=MODEL_PATH,
        image_dir=test_image_dir,
        image_id_map=image_id_map,
        output_dir=output_dir,
    )

    print("Step 3/4: Evaluating with COCOeval...")
    metrics = evaluate_coco(gt_json, pred_json)

    print("\n===== Final SAHI Metrics =====")
    print(f"mAP50-95: {metrics['mAP50_95']:.4f}")
    print(f"mAP50:    {metrics['mAP50']:.4f}")
    print(f"mAP75:    {metrics['mAP75']:.4f}")
    print(f"Recall@1:   {metrics['Recall_maxDets_1']:.4f}")
    print(f"Recall@10:  {metrics['Recall_maxDets_10']:.4f}")
    print(f"Recall@100: {metrics['Recall_maxDets_100']:.4f}")

    print("Step 4/4: Saving summary...")
    save_summary(metrics, output_dir)

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()