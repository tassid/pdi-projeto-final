"""Sessão 8 de Refinamento Contínuo (5h):
Lavoura Brasileira Ampliada (542 imgs = 100% da base HF, 480px, 14 épocas)
+ Curvas Precision-Recall e F1-Confiança nos 3 Datasets de Detecção.

Descoberta metodológica corrigida nesta sessão:
- No baseline (260 imgs em streaming sequencial), o Parquet do dataset
  `InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete`
  está ordenado por classe: 257 das primeiras 260 imagens continham apenas
  `bicho_mineiro`, deixando a classe `ferrugem` ausente do conjunto de teste
  (e capturando 0 rótulos tipográficos `ferrugemw`).
- Carregando 100% da base (542 imagens, 3.487 caixas: 1.245 `bicho_mineiro`,
  2.205 `ferrugem` e 37 `ferrugemw` higienizados -> `ferrugem` em 29 imagens)
  com split estratificado por classe (70/15/15: 379 treino / 81 val / 82 teste):
  1. Avalia de forma pareada os checkpoints baseline 320px sobre o novo teste
     estratificado (revelando o colapso do baseline na classe `ferrugem`).
  2. Treina YOLOv8n e YOLO11n em 480px com cronograma progressivo de 14 épocas
     (10 ép. @ 320px + 4 ép. @ 480px, cos_lr, mosaic) sobre toda a base curada.
  3. Extrai curvas Precision-Recall (por classe e média) e F1 × Limiar de
     Confiança (1.000 limiares) nos 3 datasets de detecção refinados em 480px:
     DeCafIA (182 imgs teste), AgML Frutos (96 imgs teste) e Lavoura BR (82 imgs teste).
  4. Atualiza `results/detection_results.json`, `fig08_deteccao_br_rust_miner_det.png`
     e gera `results/figures/fig15_curvas_pr_deteccao.png`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from ultralytics import YOLO

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.exp_session2_decafia_480 import eval_yolo_checkpoint, train_progressive_yolo
from src.train_detection import prepare_yolo_dataset, render_detection_showcase


def load_br_full_stratified(max_side: int = 640) -> Dict[str, Any]:
    """Carrega 100% da base Lavoura BR (542 imgs), limpa 'ferrugemw' -> 'ferrugem' e estratifica 70/15/15."""
    hf_id = "InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete"
    ds = load_dataset(hf_id, split="train")
    raw_names = list(ds.features["objects"]["categories"].feature.names)
    clean_names = ["bicho_mineiro", "ferrugem"]

    remap: Dict[int, int] = {}
    for cid, cname in enumerate(raw_names):
        cl = cname.lower()
        remap[cid] = 0 if ("bicho" in cl or "miner" in cl) else 1

    raw_items: List[Dict[str, Any]] = []
    strata: List[int] = []
    cleaned_typos = 0
    cleaned_typo_imgs = 0
    box_counts = Counter()

    for row in ds:
        objs = row["objects"]
        if not objs["bbox"]:
            continue
        orig_rgb = np.array(row["image"].convert("RGB"))
        h0, w0 = orig_rgb.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h0, w0)))
        if scale < 1.0:
            rgb_s = cv2.resize(
                orig_rgb,
                (int(round(w0 * scale)), int(round(h0 * scale))),
                interpolation=cv2.INTER_AREA,
            )
            bboxes_s = [
                [b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale]
                for b in objs["bbox"]
            ]
        else:
            rgb_s = orig_rgb
            bboxes_s = objs["bbox"]

        new_cats = []
        had_typo = False
        for c in objs["categories"]:
            if int(c) < len(raw_names) and raw_names[int(c)] == "ferrugemw":
                cleaned_typos += 1
                had_typo = True
            mapped = remap.get(int(c), 1)
            new_cats.append(mapped)
            box_counts[clean_names[mapped]] += 1
        if had_typo:
            cleaned_typo_imgs += 1

        # Estrato por presença de classe (0=só mineiro, 1=só ferrugem, 2=ambas)
        present = set(new_cats)
        if 0 in present and 1 in present:
            st = 2
        elif 0 in present:
            st = 0
        else:
            st = 1

        raw_items.append({
            "image": rgb_s,
            "bboxes": bboxes_s,
            "labels": new_cats,
        })
        strata.append(st)

    # Se estrato 2 (ambas) tiver menos de 4 amostras, agrupa em 1 para estratificação estável
    st_arr = np.array(strata, dtype=np.int64)
    if int((st_arr == 2).sum()) < 4:
        st_arr[st_arr == 2] = 1

    idx_all = np.arange(len(raw_items))
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, tmp_idx = next(sss1.split(idx_all, st_arr))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_rel, te_rel = next(sss2.split(tmp_idx, st_arr[tmp_idx]))
    va_idx = tmp_idx[va_rel]
    te_idx = tmp_idx[te_rel]

    split_map: Dict[int, str] = {}
    for i in tr_idx:
        split_map[int(i)] = "train"
    for i in va_idx:
        split_map[int(i)] = "val"
    for i in te_idx:
        split_map[int(i)] = "test"

    samples = []
    split_class_boxes = {sp: Counter() for sp in ("train", "val", "test")}
    split_class_imgs = {sp: Counter() for sp in ("train", "val", "test")}
    for i, item in enumerate(raw_items):
        sp = split_map[i]
        item["split"] = sp
        samples.append(item)
        for c in item["labels"]:
            split_class_boxes[sp][clean_names[c]] += 1
        for c in set(item["labels"]):
            split_class_imgs[sp][clean_names[c]] += 1

    return {
        "key": "br_rust_miner_det",
        "hf_id": hf_id,
        "short_title": "Lavoura BR (Ferrugem/Mineiro)",
        "total_hf": len(ds),
        "class_names": clean_names,
        "samples": samples,
        "cleaned_typos": cleaned_typos,
        "cleaned_typo_imgs": cleaned_typo_imgs,
        "box_counts": dict(box_counts),
        "split_class_boxes": {sp: dict(c) for sp, c in split_class_boxes.items()},
        "split_class_imgs": {sp: dict(c) for sp, c in split_class_imgs.items()},
        "data_cleaning_note": (
            f"Unificados {cleaned_typos} rótulos com erro de digitação ('ferrugemw' -> 'ferrugem') "
            f"em {cleaned_typo_imgs} imagens; base expandida de 260 (enviesada em bicho-mineiro) "
            f"para 100% ({len(samples)} imgs estratificadas: {box_counts['bicho_mineiro']} bicho-mineiro + "
            f"{box_counts['ferrugem']} ferrugem)."
        ),
    }


def extract_pr_f1_curves(
    weights_path: str,
    yaml_path: Path,
    class_names: List[str],
    imgsz: int = 480,
    batch: int = 16,
    n_points: int = 101,
) -> Dict[str, Any]:
    """Avalia checkpoint YOLO no teste e extrai curvas PR (por classe e média) e F1×Confiança."""
    model = YOLO(weights_path)
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    eval_split = "test" if "test" in yaml_data.get("test", "") else "val"

    vr = model.val(
        data=str(yaml_path),
        split=eval_split,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        verbose=False,
        plots=False,
    )
    box = vr.box
    cr = box.curves_results
    # cr[0]: (Recall, Precision_matrix[C, 1000], 'Recall', 'Precision')
    # cr[1]: (Confidence, F1_matrix[C, 1000], 'Confidence', 'F1')
    # cr[2]: (Confidence, P_matrix[C, 1000], 'Confidence', 'Precision')
    # cr[3]: (Confidence, R_matrix[C, 1000], 'Confidence', 'Recall')
    rec_x = np.asarray(cr[0][0], dtype=np.float64)
    prec_y = np.asarray(cr[0][1], dtype=np.float64)
    conf_x = np.asarray(cr[1][0], dtype=np.float64)
    f1_y = np.asarray(cr[1][1], dtype=np.float64)
    p_conf_y = np.asarray(cr[2][1], dtype=np.float64)
    r_conf_y = np.asarray(cr[3][1], dtype=np.float64)

    if prec_y.ndim == 1:
        prec_y = prec_y[None, :]
        f1_y = f1_y[None, :]
        p_conf_y = p_conf_y[None, :]
        r_conf_y = r_conf_y[None, :]

    ap_idx = [int(i) for i in np.atleast_1d(getattr(box, "ap_class_index", list(range(prec_y.shape[0]))))]
    ap50_arr = np.atleast_1d(box.ap50)

    # Subamostra uniformemente em n_points (0.00 .. 1.00) para JSON compacto e gráficos suaves
    idxs = np.linspace(0, len(rec_x) - 1, n_points).round().astype(int)

    mean_prec_curve = np.mean(prec_y, axis=0)
    mean_f1_curve = np.mean(f1_y, axis=0)
    mean_p_conf = np.mean(p_conf_y, axis=0)
    mean_r_conf = np.mean(r_conf_y, axis=0)

    best_i = int(np.argmax(mean_f1_curve))
    opt_point = {
        "conf": round(float(conf_x[best_i]), 3),
        "f1": round(float(mean_f1_curve[best_i]), 4),
        "precision": round(float(mean_p_conf[best_i]), 4),
        "recall": round(float(mean_r_conf[best_i]), 4),
    }

    per_class_pr: Dict[str, Dict[str, Any]] = {}
    for row_i, cid in enumerate(ap_idx):
        cname = class_names[cid] if cid < len(class_names) else str(cid)
        ci_best = int(np.argmax(f1_y[row_i]))
        per_class_pr[cname] = {
            "ap50": round(float(ap50_arr[row_i]), 4),
            "precision_curve": [round(float(v), 4) for v in prec_y[row_i, idxs]],
            "f1_curve": [round(float(v), 4) for v in f1_y[row_i, idxs]],
            "best_conf": round(float(conf_x[ci_best]), 3),
            "best_f1": round(float(f1_y[row_i, ci_best]), 4),
        }

    return {
        "eval_split": eval_split,
        "imgsz": imgsz,
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "optimal_f1_point": opt_point,
        "recall_grid": [round(float(v), 4) for v in rec_x[idxs]],
        "mean_precision_curve": [round(float(v), 4) for v in mean_prec_curve[idxs]],
        "conf_grid": [round(float(v), 4) for v in conf_x[idxs]],
        "mean_f1_curve": [round(float(v), 4) for v in mean_f1_curve[idxs]],
        "mean_p_conf_curve": [round(float(v), 4) for v in mean_p_conf[idxs]],
        "mean_r_conf_curve": [round(float(v), 4) for v in mean_r_conf[idxs]],
        "per_class": per_class_pr,
    }


def render_br_bilingual_showcase(
    yaml_path: Path,
    weights_path: str,
    class_names: List[str],
    out_file: Path,
    imgsz: int = 480,
    title: str = "",
) -> Path:
    """Seleciona 2 imagens de bicho_mineiro e 2 de ferrugem no teste para mosaico equilibrado."""
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img_dir = Path(yaml_data["path"]) / yaml_data["test"]
    lbl_dir = Path(yaml_data["path"]) / yaml_data["test"].replace("images", "labels")

    cls0, cls1 = [], []
    for p in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        lines = [ln.strip().split() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        cids = [int(ln[0]) for ln in lines if len(ln) == 5]
        if 1 in cids and len(cls1) < 2 and len(cids) >= 2:
            cls1.append((p, lp))
        elif 0 in cids and len(cls0) < 2 and len(cids) >= 2:
            cls0.append((p, lp))
        if len(cls0) >= 2 and len(cls1) >= 2:
            break

    candidates = cls0 + cls1
    if len(candidates) < 4:
        return render_detection_showcase(
            "br_rust_miner_det", title, yaml_path, weights_path, class_names, out_file, n_samples=4, imgsz=imgsz
        )

    model = YOLO(weights_path)
    colors = [(46, 125, 50), (185, 28, 28), (217, 119, 6)]

    fig, axes = plt.subplots(2, len(candidates), figsize=(4.3 * len(candidates), 7.6), dpi=210)
    for col, (img_p, lbl_p) in enumerate(candidates):
        rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        gt_vis = rgb.copy()
        gt_cls_set = set()
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            gt_cls_set.add(class_names[cid])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            c = colors[cid % len(colors)]
            cv2.rectangle(gt_vis, (x1, y1), (x2, y2), c, 2)
            cv2.putText(gt_vis, class_names[cid], (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, c, 2)

        axes[0, col].imshow(gt_vis)
        axes[0, col].set_title(f"Real ({', '.join(sorted(gt_cls_set))})", fontsize=9.8, fontweight="bold")
        axes[0, col].axis("off")

        pred_res = model.predict(source=str(img_p), imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
        pred_vis = rgb.copy()
        n_det = 0
        if pred_res.boxes is not None:
            n_det = len(pred_res.boxes)
            for b in pred_res.boxes:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                cid = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                c = colors[cid % len(colors)]
                cv2.rectangle(pred_vis, (x1, y1), (x2, y2), c, 2)
                lbl_txt = f"{class_names[cid] if cid < len(class_names) else cid} {conf:.2f}"
                cv2.putText(pred_vis, lbl_txt, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, c, 2)

        axes[1, col].imshow(pred_vis)
        axes[1, col].set_title(f"Predição 480px ({n_det} det.)", fontsize=9.8, fontweight="bold")
        axes[1, col].axis("off")

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_file, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_pr_and_f1_curves_all3(
    pr_bundle: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Gera fig15_curvas_pr_deteccao.png (2×3): Curvas PR (topo) + F1×Confiança (base) nos 3 datasets."""
    ds_order = [
        ("decafia_leaf_det", "DeCafIA — Doenças em Campo (182 imgs teste, 480px)"),
        ("agml_coffee_det", "AgML — Frutos por Maturação (96 imgs teste, 480px)"),
        ("br_rust_miner_det", "Lavoura BR — Ferrugem & Mineiro (82 imgs teste, 480px)"),
    ]
    cls_palette = ["#2E7D32", "#C0392B", "#D4882A", "#2563EB", "#7E22CE"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=240)

    for col, (ds_key, ds_title) in enumerate(ds_order):
        ax_pr = axes[0, col]
        ax_f1 = axes[1, col]
        entry = pr_bundle[ds_key]
        models_map = entry["models"]

        v8 = models_map["YOLOv8n"]
        v11 = models_map["YOLO11n"]
        best_m_name = "YOLOv8n" if v8["mAP50"] >= v11["mAP50"] else "YOLO11n"
        best_m = models_map[best_m_name]

        # Linha 0: Curvas Precision-Recall
        rec = np.array(best_m["recall_grid"])
        # Curvas por classe do melhor modelo (pontilhadas/suaves)
        for ci, (cname, cdata) in enumerate(best_m["per_class"].items()):
            if cdata["ap50"] <= 0.001 and len(best_m["per_class"]) > 3:
                continue
            ax_pr.plot(
                rec,
                cdata["precision_curve"],
                linestyle="--",
                linewidth=1.35,
                alpha=0.78,
                color=cls_palette[ci % len(cls_palette)],
                label=f"{cname} (AP@50 {cdata['ap50']*100:.1f}%)",
            )

        # Curvas médias YOLOv8n vs. YOLO11n (e CLAHE no DeCafIA)
        ax_pr.plot(
            v8["recall_grid"],
            v8["mean_precision_curve"],
            linewidth=2.6,
            color=COFFEE_PALETTE["espresso"],
            label=f"YOLOv8n média (mAP@50 {v8['mAP50']*100:.1f}%)",
        )
        ax_pr.plot(
            v11["recall_grid"],
            v11["mean_precision_curve"],
            linewidth=2.4,
            linestyle="-.",
            color=COFFEE_PALETTE["cherry"],
            label=f"YOLO11n média (mAP@50 {v11['mAP50']*100:.1f}%)",
        )
        if "YOLOv8n_CLAHE" in models_map:
            vcl = models_map["YOLOv8n_CLAHE"]
            ax_pr.plot(
                vcl["recall_grid"],
                vcl["mean_precision_curve"],
                linewidth=1.9,
                linestyle=":",
                color=COFFEE_PALETTE["leaf"],
                label=f"YOLOv8n+CLAHE ({vcl['mAP50']*100:.1f}%)",
            )
        ax_pr.fill_between(
            best_m["recall_grid"],
            0,
            best_m["mean_precision_curve"],
            color=COFFEE_PALETTE["caramel"],
            alpha=0.10,
        )
        ax_pr.set_title(ds_title, fontsize=10.3, fontweight="bold", pad=6)
        ax_pr.set_xlabel("Revocação (Recall)", fontsize=9.3, fontweight="bold")
        if col == 0:
            ax_pr.set_ylabel("Precisão (Precision)", fontsize=9.8, fontweight="bold")
        ax_pr.set_xlim(0.0, 1.02)
        ax_pr.set_ylim(0.0, 1.05)
        ax_pr.grid(True, alpha=0.45)
        ax_pr.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

        # Linha 1: Curvas F1 × Limiar de Confiança (e P / R do melhor modelo)
        ax_f1.plot(
            v8["conf_grid"],
            v8["mean_f1_curve"],
            linewidth=2.6,
            color=COFFEE_PALETTE["espresso"],
            label=f"F1 YOLOv8n (máx {v8['optimal_f1_point']['f1']*100:.1f}% @ {v8['optimal_f1_point']['conf']:.2f})",
        )
        ax_f1.plot(
            v11["conf_grid"],
            v11["mean_f1_curve"],
            linewidth=2.3,
            linestyle="-.",
            color=COFFEE_PALETTE["cherry"],
            label=f"F1 YOLO11n (máx {v11['optimal_f1_point']['f1']*100:.1f}% @ {v11['optimal_f1_point']['conf']:.2f})",
        )
        ax_f1.plot(
            best_m["conf_grid"],
            best_m["mean_p_conf_curve"],
            linewidth=1.3,
            linestyle="--",
            color=COFFEE_PALETTE["leaf"],
            alpha=0.75,
            label=f"Precisão ({best_m_name})",
        )
        ax_f1.plot(
            best_m["conf_grid"],
            best_m["mean_r_conf_curve"],
            linewidth=1.3,
            linestyle=":",
            color=COFFEE_PALETTE["caramel"],
            alpha=0.85,
            label=f"Revocação ({best_m_name})",
        )

        # Marca o ponto operacional ótimo do melhor modelo
        opt = best_m["optimal_f1_point"]
        ax_f1.scatter([opt["conf"]], [opt["f1"]], s=72, zorder=6, color=COFFEE_PALETTE["cherry"], edgecolors="white", linewidth=1.4)
        ax_f1.axvline(opt["conf"], color=COFFEE_PALETTE["cherry"], linestyle=":", linewidth=1.1, alpha=0.7)
        ax_f1.annotate(
            f"Ótimo: conf={opt['conf']:.2f}\nF1={opt['f1']*100:.1f}% (P {opt['precision']*100:.0f}% / R {opt['recall']*100:.0f}%)",
            xy=(opt["conf"], opt["f1"]),
            xytext=(min(0.50, opt["conf"] + 0.12), opt["f1"] + 0.22 if opt["f1"] < 0.45 else max(0.28, opt["f1"] - 0.20)),
            fontsize=7.9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFDF8", ec=COFFEE_PALETTE["cherry"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=COFFEE_PALETTE["cherry"], lw=1.0),
        )
        ax_f1.set_xlabel("Limiar de Confiança (Confidence Threshold)", fontsize=9.3, fontweight="bold")
        if col == 0:
            ax_f1.set_ylabel("F1 / Precisão / Revocação", fontsize=9.8, fontweight="bold")
        ax_f1.set_xlim(0.0, 1.0)
        ax_f1.set_ylim(0.0, 1.05)
        ax_f1.grid(True, alpha=0.45)
        ax_f1.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Sessão 8 — Curvas Precision-Recall e Calibração F1 × Confiança nos 3 Datasets de Detecção (480px)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_session8(budget_min: float = 12.5) -> None:
    t_start = time.perf_counter()
    budget_s = budget_min * 60.0
    print("=" * 76)
    print(f"SESSÃO 8: LAVOURA BR COMPLETA (542 imgs, 480px, 14 ép.) + CURVAS PR/F1 (budget {budget_min:.1f} min)")
    print("=" * 76, flush=True)

    det_path = RESULTS_DIR / "detection_results.json"
    det_res = json.loads(det_path.read_text(encoding="utf-8"))
    br_base = json.loads(json.dumps(det_res["datasets"]["br_rust_miner_det"]))

    # 1. Carrega 100% da base Lavoura BR (542 imgs) com limpeza real e estratificação
    t_load = time.perf_counter()
    bundle = load_br_full_stratified(max_side=640)
    samples = bundle["samples"]
    cnames = bundle["class_names"]
    sp_counts = Counter(s["split"] for s in samples)
    total_boxes = sum(len(s["bboxes"]) for s in samples)
    print(
        f">>> Lavoura BR carregada em {time.perf_counter() - t_load:.1f}s: {len(samples)} imgs ({dict(sp_counts)}), "
        f"{total_boxes} caixas {bundle['box_counts']} | typos 'ferrugemw' corrigidos={bundle['cleaned_typos']} "
        f"em {bundle['cleaned_typo_imgs']} imgs.",
        flush=True,
    )
    print(f"    Caixas por split: {bundle['split_class_boxes']}", flush=True)

    yaml_br_480 = prepare_yolo_dataset("br_rust_miner_det_480", samples, cnames, use_clahe=False, max_side=640)

    # 2. Avaliação pareada dos checkpoints baseline 320px sobre o novo teste estratificado (82 imgs)
    paired_base_eval: Dict[str, Any] = {}
    for m_key in ("YOLOv8n", "YOLO11n"):
        w_base = br_base["models"][m_key].get("best_weights", "")
        if w_base and Path(w_base).exists():
            ev = eval_yolo_checkpoint(w_base, yaml_br_480, cnames, imgsz=320, batch=16, model_label=f"{m_key}_base320")
            paired_base_eval[m_key] = {
                k: ev[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "per_class_ap50")
            }
            print(
                f"    [Baseline 320px/260imgs no teste estratificado completo 82 imgs — {m_key}] "
                f"mAP50={ev['mAP50']:.4f} mAP50-95={ev['mAP50_95']:.4f} per_class={ev['per_class_ap50']}",
                flush=True,
            )

    # 3. Treino progressivo 14 épocas (10 ép. @ 320px + 4 ép. @ 480px) para YOLOv8n e YOLO11n
    ep320, ep480 = 10, 4
    print(f"\n>>> [1/2] Treinando YOLOv8n na Lavoura BR completa ({ep320}ep@320px + {ep480}ep@480px = {ep320+ep480} ép.)...", flush=True)
    v8 = train_progressive_yolo(
        yaml_path=yaml_br_480,
        base_weights="yolov8n.pt",
        run_prefix="br_rust_miner_det_480_yolov8n",
        class_names=cnames,
        epochs_320=ep320,
        epochs_480=ep480,
        batch=16,
    )
    print(
        f"    [YOLOv8n 480px BR] mAP50={v8['mAP50']:.4f} mAP50-95={v8['mAP50_95']:.4f} "
        f"P={v8['precision']:.4f} R={v8['recall']:.4f} F1={v8['f1']:.4f} "
        f"per_class={v8['per_class_ap50']} ({v8['train_time_s']}s)",
        flush=True,
    )

    # Verifica orçamento antes do YOLO11n
    elapsed = time.perf_counter() - t_start
    rem_s = budget_s - elapsed
    v11_ep320, v11_ep480 = ep320, ep480
    if rem_s < v8["train_time_s"] * 0.85:
        v11_ep320, v11_ep480 = 8, 4
        print(f"    [Ajuste de orçamento] Tempo restante {rem_s/60:.1f} min -> YOLO11n em {v11_ep320}+{v11_ep480} ép.", flush=True)

    print(f"\n>>> [2/2] Treinando YOLO11n na Lavoura BR completa ({v11_ep320}ep@320px + {v11_ep480}ep@480px = {v11_ep320+v11_ep480} ép.)...", flush=True)
    v11 = train_progressive_yolo(
        yaml_path=yaml_br_480,
        base_weights="yolo11n.pt",
        run_prefix="br_rust_miner_det_480_yolo11n",
        class_names=cnames,
        epochs_320=v11_ep320,
        epochs_480=v11_ep480,
        batch=16,
    )
    print(
        f"    [YOLO11n 480px BR] mAP50={v11['mAP50']:.4f} mAP50-95={v11['mAP50_95']:.4f} "
        f"P={v11['precision']:.4f} R={v11['recall']:.4f} F1={v11['f1']:.4f} "
        f"per_class={v11['per_class_ap50']} ({v11['train_time_s']}s)",
        flush=True,
    )

    # Atualiza showcase fig08_deteccao_br_rust_miner_det.png em 480px (2 mineiro + 2 ferrugem)
    best_br_key = "YOLOv8n" if v8["mAP50"] >= v11["mAP50"] else "YOLO11n"
    best_br = v8 if best_br_key == "YOLOv8n" else v11
    render_br_bilingual_showcase(
        yaml_br_480,
        best_br["best_weights"],
        cnames,
        FIGURES_DIR / "fig08_deteccao_br_rust_miner_det.png",
        imgsz=480,
        title=f"Detecção Refinada 480px: Lavoura BR 100% ({best_br_key} | mAP@50: {best_br['mAP50']*100:.1f}%)",
    )

    # Atualiza entrada principal de br_rust_miner_det no detection_results.json
    det_res["datasets"]["br_rust_miner_det"]["n_used"] = len(samples)
    det_res["datasets"]["br_rust_miner_det"]["splits"] = dict(sp_counts)
    det_res["datasets"]["br_rust_miner_det"]["total_boxes"] = total_boxes
    det_res["datasets"]["br_rust_miner_det"]["imgsz"] = 480
    det_res["datasets"]["br_rust_miner_det"]["epochs"] = len(v8["history"])
    det_res["datasets"]["br_rust_miner_det"]["data_cleaning_note"] = bundle["data_cleaning_note"]
    det_res["datasets"]["br_rust_miner_det"]["models"]["YOLOv8n"] = v8
    det_res["datasets"]["br_rust_miner_det"]["models"]["YOLO11n"] = v11

    # 4. Extração de Curvas Precision-Recall e F1×Confiança nos 3 datasets de detecção (480px)
    print("\n>>> Extraindo curvas Precision-Recall e F1×Confiança (1.000 limiares) nos 3 datasets (480px)...", flush=True)
    pr_specs = [
        (
            "decafia_leaf_det",
            DATA_DIR / "yolo_decafia_leaf_det_480" / "dataset.yaml",
            det_res["datasets"]["decafia_leaf_det"]["class_names"],
            [
                ("YOLOv8n", det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n"]["best_weights"], DATA_DIR / "yolo_decafia_leaf_det_480" / "dataset.yaml"),
                ("YOLO11n", det_res["datasets"]["decafia_leaf_det"]["models"]["YOLO11n"]["best_weights"], DATA_DIR / "yolo_decafia_leaf_det_480" / "dataset.yaml"),
                ("YOLOv8n_CLAHE", det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n_CLAHE"]["best_weights"], DATA_DIR / "yolo_decafia_leaf_det_480_clahe" / "dataset.yaml"),
            ],
        ),
        (
            "agml_coffee_det",
            DATA_DIR / "yolo_agml_coffee_det_480" / "dataset.yaml",
            det_res["datasets"]["agml_coffee_det"]["class_names"],
            [
                ("YOLOv8n", det_res["datasets"]["agml_coffee_det"]["models"]["YOLOv8n"]["best_weights"], DATA_DIR / "yolo_agml_coffee_det_480" / "dataset.yaml"),
                ("YOLO11n", det_res["datasets"]["agml_coffee_det"]["models"]["YOLO11n"]["best_weights"], DATA_DIR / "yolo_agml_coffee_det_480" / "dataset.yaml"),
            ],
        ),
        (
            "br_rust_miner_det",
            yaml_br_480,
            cnames,
            [
                ("YOLOv8n", v8["best_weights"], yaml_br_480),
                ("YOLO11n", v11["best_weights"], yaml_br_480),
            ],
        ),
    ]

    pr_curves_all: Dict[str, Any] = {}
    for ds_key, _, ds_cnames, model_list in pr_specs:
        pr_curves_all[ds_key] = {
            "short_title": det_res["datasets"][ds_key]["short_title"],
            "class_names": ds_cnames,
            "models": {},
        }
        for m_name, w_path, y_path in model_list:
            c_res = extract_pr_f1_curves(w_path, y_path, ds_cnames, imgsz=480, batch=16)
            pr_curves_all[ds_key]["models"][m_name] = c_res
            opt = c_res["optimal_f1_point"]
            print(
                f"    [PR/F1] {ds_key} | {m_name}: mAP@50={c_res['mAP50']*100:.1f}% | "
                f"Ótimo F1={opt['f1']*100:.1f}% @ conf={opt['conf']:.2f} (P={opt['precision']*100:.1f}%, R={opt['recall']*100:.1f}%)",
                flush=True,
            )

    fig15_path = plot_pr_and_f1_curves_all3(pr_curves_all, FIGURES_DIR / "fig15_curvas_pr_deteccao.png")
    print(f">>> Figura salva: {fig15_path}", flush=True)

    # Salva bloco consolidado da Sessão 8 em detection_results.json
    det_res["session8_br_480_and_pr_curves"] = {
        "br_expansion": {
            "n_used_baseline": br_base["n_used"],
            "n_used_refined": len(samples),
            "total_hf": bundle["total_hf"],
            "splits": dict(sp_counts),
            "total_boxes": total_boxes,
            "box_counts": bundle["box_counts"],
            "split_class_boxes": bundle["split_class_boxes"],
            "split_class_imgs": bundle["split_class_imgs"],
            "cleaned_typos": bundle["cleaned_typos"],
            "cleaned_typo_imgs": bundle["cleaned_typo_imgs"],
            "data_cleaning_note": bundle["data_cleaning_note"],
            "baseline_320px_260imgs_biased": {
                k: {mk: br_base["models"][k][mk] for mk in ("mAP50", "mAP50_95", "precision", "recall", "per_class_ap50", "infer_ms_per_img")}
                for k in ("YOLOv8n", "YOLO11n")
            },
            "baseline_320px_paired_full_test": paired_base_eval,
            "refined_480px_542imgs": {
                "YOLOv8n": {k: v8[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "per_class_ap50", "infer_ms_per_img", "progressive_schedule", "train_time_s")},
                "YOLO11n": {k: v11[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "per_class_ap50", "infer_ms_per_img", "progressive_schedule", "train_time_s")},
            },
        },
        "pr_f1_curves_480px": pr_curves_all,
        "figure_pr_f1": "fig15_curvas_pr_deteccao.png",
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }

    det_path.write_text(json.dumps(det_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n>>> SESSÃO 8 CONCLUÍDA em {(time.perf_counter() - t_start)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=12.5)
    args = parser.parse_args()
    run_session8(budget_min=args.budget_min)
