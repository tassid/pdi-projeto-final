"""Benchmark de detecção de objetos em lavouras e frutos de café (YOLOv8n vs. YOLO11n + Ablação CLAHE).

Converte anotações COCO [x, y, w, h] do Hugging Face para formato YOLO normalizado,
limpa rótulos com ruído (ex.: 'ferrugemw' -> 'ferrugem'), treina e avalia no conjunto de teste.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from config import DATA_DIR, DET_BATCH_SIZE, DET_EPOCHS, DET_IMG_SIZE, FIGURES_DIR, RESULTS_DIR, SEED
from src.pdi_features import apply_clahe_lab


def prepare_yolo_dataset(
    dataset_name: str,
    samples: List[Dict[str, Any]],
    class_names: List[str],
    use_clahe: bool = False,
    max_side: int = 640,
) -> Path:
    """Exporta lista de amostras {image_rgb, bboxes_xywh, labels, split} para estrutura YOLO."""
    suffix = "_clahe" if use_clahe else ""
    root = DATA_DIR / f"yolo_{dataset_name}{suffix}"
    if root.exists():
        shutil.rmtree(root)

    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    total_boxes = 0

    for idx, item in enumerate(samples):
        sp = item["split"]
        if sp == "validation":
            sp = "val"
        if sp not in counts:
            sp = "train"

        rgb = item["image"]
        h0, w0 = rgb.shape[:2]
        scale = min(1.0, max_side / max(h0, w0))
        if scale < 1.0:
            new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
            rgb_out = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = w0, h0
            rgb_out = rgb

        if use_clahe:
            rgb_out = apply_clahe_lab(rgb_out)

        stem = f"{dataset_name}_{idx:05d}"
        img_path = root / "images" / sp / f"{stem}.jpg"
        lbl_path = root / "labels" / sp / f"{stem}.txt"

        cv2.imwrite(str(img_path), cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        lines = []
        for bbox, cls_id in zip(item["bboxes"], item["labels"]):
            bx, by, bw, bh = [float(v) for v in bbox]
            # Normaliza pelas dimensões originais (invariante ao redimensionamento proporcional)
            x1 = max(0.0, min(w0, bx))
            y1 = max(0.0, min(h0, by))
            x2 = max(0.0, min(w0, bx + bw))
            y2 = max(0.0, min(h0, by + bh))
            nw = (x2 - x1) / w0
            nh = (y2 - y1) / h0
            if nw < 0.004 or nh < 0.004:
                continue
            xc = ((x1 + x2) / 2.0) / w0
            yc = ((y1 + y2) / 2.0) / h0
            lines.append(f"{int(cls_id)} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            total_boxes += 1

        lbl_path.write_text("\n".join(lines), encoding="utf-8")
        counts[sp] += 1

    yaml_cfg = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test" if counts["test"] > 0 else "images/val",
        "nc": len(class_names),
        "names": {i: n for i, n in enumerate(class_names)},
    }
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def train_eval_yolo(
    dataset_key: str,
    yaml_path: Path,
    model_weights: str,
    run_name: str,
    class_names: List[str],
    epochs: int = DET_EPOCHS,
    imgsz: int = DET_IMG_SIZE,
    batch: int = DET_BATCH_SIZE,
) -> Dict[str, Any]:
    """Treina modelo YOLO em CPU/GPU e avalia mAP@50, mAP@50-95, precisão, revocação e latência."""
    project_dir = DATA_DIR / "yolo_runs"
    project_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_weights)
    t0 = time.perf_counter()
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="0" if False else "cpu",
        workers=0,
        seed=SEED,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=False,
        cache=False,
        amp=False,
        patience=8,
    )
    train_time_s = time.perf_counter() - t0

    best_pt = project_dir / run_name / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt if best_pt.exists() else model_weights))

    # Avalia no split de teste (ou val se test vazio)
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    eval_split = "test" if "test" in yaml_data.get("test", "") else "val"

    val_res = eval_model.val(
        data=str(yaml_path),
        split=eval_split,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        verbose=False,
        plots=False,
    )

    box = val_res.box
    ap50_per_class = {}
    if hasattr(box, "ap50") and box.ap50 is not None:
        ap_arr = np.atleast_1d(box.ap50)
        ap_idx = getattr(box, "ap_class_index", list(range(len(ap_arr))))
        for ci, apv in zip(ap_idx, ap_arr):
            if int(ci) < len(class_names):
                ap50_per_class[class_names[int(ci)]] = round(float(apv), 4)

    # Mede latência de inferência em até 24 imagens de teste
    test_dir = Path(yaml_data["path"]) / yaml_data["test"]
    test_imgs = sorted(test_dir.glob("*.jpg"))[:24]
    t_inf = time.perf_counter()
    if test_imgs:
        eval_model.predict(
            source=[str(p) for p in test_imgs],
            imgsz=imgsz,
            conf=0.25,
            device="cpu",
            verbose=False,
        )
    infer_ms = ((time.perf_counter() - t_inf) / max(1, len(test_imgs))) * 1000.0

    # Lê histórico de épocas (results.csv) se existir
    history = []
    csv_path = project_dir / run_name / "results.csv"
    if csv_path.exists():
        import pandas as pd
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            history.append({
                "epoch": int(row.get("epoch", 0)),
                "mAP50": round(float(row.get("metrics/mAP50(B)", 0.0)), 4),
                "mAP50_95": round(float(row.get("metrics/mAP50-95(B)", 0.0)), 4),
                "precision": round(float(row.get("metrics/precision(B)", 0.0)), 4),
                "recall": round(float(row.get("metrics/recall(B)", 0.0)), 4),
            })

    return {
        "model": model_weights.replace(".pt", ""),
        "eval_split": eval_split,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class_ap50": ap50_per_class,
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms, 2),
        "best_weights": str(best_pt),
        "history": history,
    }


def render_detection_showcase(
    dataset_key: str,
    title: str,
    yaml_path: Path,
    weights_path: str,
    class_names: List[str],
    out_file: Path,
    n_samples: int = 4,
    imgsz: int = DET_IMG_SIZE,
) -> Optional[Path]:
    """Salva mosaico visual comparando Ground Truth (topo) vs. Predições YOLO (base)."""
    import matplotlib.pyplot as plt

    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img_dir = Path(yaml_data["path"]) / yaml_data["test"]
    lbl_dir = Path(yaml_data["path"]) / yaml_data["test"].replace("images", "labels")
    imgs = sorted(img_dir.glob("*.jpg"))
    # Seleciona imagens que possuam anotações
    candidates = []
    for p in imgs:
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.exists() and lp.read_text(encoding="utf-8").strip():
            candidates.append((p, lp))
        if len(candidates) >= n_samples:
            break
    if not candidates:
        return None

    model = YOLO(weights_path)
    colors = [(46, 125, 50), (185, 28, 28), (217, 119, 6), (37, 99, 235), (147, 51, 234)]

    fig, axes = plt.subplots(2, len(candidates), figsize=(4.2 * len(candidates), 7.6), dpi=200)
    if len(candidates) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, (img_p, lbl_p) in enumerate(candidates):
        bgr = cv2.imread(str(img_p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        # Linha 0: Ground Truth
        gt_vis = rgb.copy()
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            c = colors[cid % len(colors)]
            cv2.rectangle(gt_vis, (x1, y1), (x2, y2), c, 2)
            lbl_txt = class_names[cid] if cid < len(class_names) else str(cid)
            cv2.putText(gt_vis, lbl_txt, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, c, 2)

        axes[0, col].imshow(gt_vis)
        axes[0, col].set_title(f"Real (GT) #{col + 1}", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        # Linha 1: Predição YOLO
        pred_res = model.predict(source=str(img_p), imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
        pred_vis = rgb.copy()
        if pred_res.boxes is not None:
            for b in pred_res.boxes:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                cid = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                c = colors[cid % len(colors)]
                cv2.rectangle(pred_vis, (x1, y1), (x2, y2), c, 2)
                lbl_txt = f"{class_names[cid] if cid < len(class_names) else cid} {conf:.2f}"
                cv2.putText(pred_vis, lbl_txt, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, c, 2)

        axes[1, col].imshow(pred_vis)
        axes[1, col].set_title(f"Predição YOLO #{col + 1}", fontsize=10, fontweight="bold")
        axes[1, col].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_file, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_file


def save_detection_results(results: Dict[str, Any], path: Path | None = None) -> Path:
    out = path or (RESULTS_DIR / "detection_results.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
