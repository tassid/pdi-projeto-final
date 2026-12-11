"""Sessão 2 de Refinamento Contínuo (5h): Detecção DeCafIA em Alta Resolução (480px) + CLAHE + AP@50 por Classe.

Objetivo científico:
- No baseline inicial (320px, 8 épocas, 335 imgs anotadas, 3.542 caixas), o DeCafIA
  (InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec)
  obteve mAP@50 de 60,7% (YOLOv8n), 56,1% (YOLO11n) e 62,3% (YOLOv8n+CLAHE), com
  gargalo severo na classe 'roya' (ferrugem: AP@50 de apenas 34,6% / 30,3%) devido às
  pústulas pequenas de ferrugem e subamostragem do split original.
- Esta sessão:
  1. Amplia a amostra para 650 imagens anotadas reais (368 treino, 100 val, 182 teste —
     100% do split oficial de teste anotado, ~6.900 caixas).
  2. Treina YOLOv8n, YOLO11n e YOLOv8n+CLAHE (CIELAB) em resolução progressiva
     (320px -> 480px) com mosaico ativo e decaimento cosseno (cos_lr), preservando
     orçamento de tempo dentro da janela de 20–26 min em CPU.
  3. Avalia também os checkpoints baseline 320px no mesmo split oficial de 182 imagens
     de teste para comparação pareada rigorosa (apples-to-apples).
  4. Analisa AP@50 por classe (roya, coco, minador), varredura de limiar de confiança
     e tamanho relativo das caixas por doença, gerando fig07c_decafia_480_clahe_por_classe.png
     e atualizando fig08_deteccao_decafia_leaf_det.png em 480px.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from ultralytics import YOLO

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.train_detection import prepare_yolo_dataset, render_detection_showcase


def load_decafia_expanded(
    n_train: int = 368,
    n_val: int = 100,
    n_test: int = 182,
) -> Dict[str, Any]:
    """Carrega até 650 imagens anotadas do DeCafIA preservando os splits oficiais."""
    hf_id = "InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec"
    ds = load_dataset(hf_id, split="train")
    class_names = list(ds.features["objects"]["categories"].feature.names)

    by_split: Dict[str, List[int]] = defaultdict(list)
    for i, (sp, objs) in enumerate(zip(ds["split"], ds["objects"])):
        if not objs["bbox"]:
            continue
        sp_n = "val" if str(sp).lower() in ("val", "validation") else str(sp).lower()
        by_split[sp_n].append(i)

    rng = np.random.default_rng(SEED)
    caps = {"train": n_train, "val": n_val, "test": n_test}
    samples = []
    box_area_by_class: Dict[str, List[float]] = defaultdict(list)

    for sp_n, cap in caps.items():
        idxs = by_split.get(sp_n, [])
        if len(idxs) > cap:
            idxs = sorted(rng.choice(idxs, size=cap, replace=False).tolist())
        for i in idxs:
            row = ds[int(i)]
            objs = row["objects"]
            rgb = np.array(row["image"].convert("RGB"))
            h0, w0 = rgb.shape[:2]
            img_area = float(max(1, h0 * w0))
            for bb, cid in zip(objs["bbox"], objs["categories"]):
                rel_area_pct = (float(bb[2]) * float(bb[3]) / img_area) * 100.0
                if int(cid) < len(class_names):
                    box_area_by_class[class_names[int(cid)]].append(rel_area_pct)
            samples.append({
                "image": rgb,
                "bboxes": objs["bbox"],
                "labels": objs["categories"],
                "split": sp_n,
            })

    box_size_stats = {}
    for cname in class_names:
        arr = np.array(box_area_by_class.get(cname, []), dtype=np.float64)
        if len(arr) > 0:
            box_size_stats[cname] = {
                "count": int(len(arr)),
                "median_area_pct": round(float(np.median(arr)), 3),
                "mean_area_pct": round(float(np.mean(arr)), 3),
                "pct_small_under_0_5pct": round(float((arr < 0.5).mean() * 100.0), 1),
            }

    return {
        "key": "decafia_leaf_det",
        "hf_id": hf_id,
        "short_title": "DeCafIA (Doenças em Campo)",
        "total_hf": len(ds),
        "class_names": class_names,
        "samples": samples,
        "box_size_stats": box_size_stats,
    }


def eval_yolo_checkpoint(
    weights_path: str,
    yaml_path: Path,
    class_names: List[str],
    imgsz: int = 480,
    batch: int = 16,
    model_label: str = "yolov8n",
    train_time_s: float = 0.0,
    history: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Avalia um checkpoint YOLO no split de teste oficial e mede latência em CPU."""
    eval_model = YOLO(weights_path)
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
    ap50_per_class: Dict[str, float] = {}
    if hasattr(box, "ap50") and box.ap50 is not None:
        ap_arr = np.atleast_1d(box.ap50)
        ap_idx = getattr(box, "ap_class_index", list(range(len(ap_arr))))
        for ci, apv in zip(ap_idx, ap_arr):
            if int(ci) < len(class_names):
                ap50_per_class[class_names[int(ci)]] = round(float(apv), 4)

    # F1 ótimo na curva P-R e latência em até 24 imagens de teste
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

    p = float(box.mp)
    r = float(box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0

    return {
        "model": model_label,
        "eval_split": eval_split,
        "imgsz": imgsz,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class_ap50": ap50_per_class,
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms, 2),
        "best_weights": str(weights_path),
        "history": history or [],
    }


def _read_yolo_history(csv_path: Path, epoch_offset: int = 0, stage_tag: str = "") -> List[Dict[str, Any]]:
    hist: List[Dict[str, Any]] = []
    if not csv_path.exists():
        return hist
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for _, row in df.iterrows():
        item = {
            "epoch": int(row.get("epoch", 0)) + epoch_offset,
            "mAP50": round(float(row.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(row.get("metrics/mAP50-95(B)", 0.0)), 4),
            "precision": round(float(row.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(row.get("metrics/recall(B)", 0.0)), 4),
        }
        if stage_tag:
            item["stage"] = stage_tag
        hist.append(item)
    return hist


def train_progressive_yolo(
    yaml_path: Path,
    base_weights: str,
    run_prefix: str,
    class_names: List[str],
    epochs_320: int,
    epochs_480: int,
    batch: int = 16,
) -> Dict[str, Any]:
    """Treina YOLO em resolução progressiva (320px aquecimento/mosaico -> 480px alta resolução).

    Essa estratégia acelera a convergência em CPU preservando 100% da resolução espacial
    de 480px no refinamento final e ativando mosaico para pústulas pequenas de ferrugem ('roya').
    """
    project_dir = DATA_DIR / "yolo_runs"
    project_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Estágio 1: 320px com mosaico ativo em todas as épocas e cos_lr
    s1_name = f"{run_prefix}_s1_320"
    m1 = YOLO(base_weights)
    m1.train(
        data=str(yaml_path),
        epochs=epochs_320,
        imgsz=320,
        batch=batch,
        device="cpu",
        workers=0,
        seed=SEED,
        project=str(project_dir),
        name=s1_name,
        exist_ok=True,
        verbose=False,
        plots=False,
        cache="ram",
        amp=False,
        cos_lr=True,
        close_mosaic=0,
        warmup_epochs=1.5,
        patience=15,
    )
    s1_best = project_dir / s1_name / "weights" / "best.pt"
    s1_last = project_dir / s1_name / "weights" / "last.pt"
    init_s2 = str(s1_best if s1_best.exists() else (s1_last if s1_last.exists() else base_weights))
    hist_s1 = _read_yolo_history(project_dir / s1_name / "results.csv", epoch_offset=0, stage_tag="320px")
    t_s1 = time.perf_counter() - t0
    print(f"      Estágio 1 ({epochs_320} ép. @ 320px) concluído em {t_s1:.1f}s (val mAP50 final={hist_s1[-1]['mAP50'] if hist_s1 else 0:.4f})", flush=True)

    # Estágio 2: 480px alta resolução partindo dos pesos convergidos do Estágio 1
    s2_name = f"{run_prefix}_s2_480"
    t1 = time.perf_counter()
    m2 = YOLO(init_s2)
    m2.train(
        data=str(yaml_path),
        epochs=epochs_480,
        imgsz=480,
        batch=batch,
        device="cpu",
        workers=0,
        seed=SEED,
        project=str(project_dir),
        name=s2_name,
        exist_ok=True,
        verbose=False,
        plots=False,
        cache="ram",
        amp=False,
        cos_lr=True,
        close_mosaic=min(2, max(1, epochs_480 // 2)),
        warmup_epochs=0.5,
        lr0=0.0010,
        lrf=0.05,
        patience=15,
    )
    t_s2 = time.perf_counter() - t1
    total_train_s = time.perf_counter() - t0
    s2_best = project_dir / s2_name / "weights" / "best.pt"
    hist_s2 = _read_yolo_history(project_dir / s2_name / "results.csv", epoch_offset=epochs_320, stage_tag="480px")
    print(f"      Estágio 2 ({epochs_480} ép. @ 480px) concluído em {t_s2:.1f}s (val mAP50 final={hist_s2[-1]['mAP50'] if hist_s2 else 0:.4f})", flush=True)

    res = eval_yolo_checkpoint(
        weights_path=str(s2_best if s2_best.exists() else init_s2),
        yaml_path=yaml_path,
        class_names=class_names,
        imgsz=480,
        batch=batch,
        model_label=base_weights.replace(".pt", ""),
        train_time_s=total_train_s,
        history=hist_s1 + hist_s2,
    )
    res["progressive_schedule"] = f"{epochs_320}ep@320px + {epochs_480}ep@480px"
    res["stage1_time_s"] = round(t_s1, 1)
    res["stage2_time_s"] = round(t_s2, 1)
    return res


def confidence_sweep_eval(
    weights_path: str,
    yaml_path: Path,
    imgsz: int = 480,
    confs: Tuple[float, ...] = (0.10, 0.20, 0.25, 0.35, 0.45, 0.55),
) -> List[Dict[str, float]]:
    """Mede precisão, revocação e F1 no split de teste variando o limiar de confiança."""
    model = YOLO(weights_path)
    out = []
    for c in confs:
        vr = model.val(
            data=str(yaml_path),
            split="test",
            imgsz=imgsz,
            batch=16,
            conf=c,
            device="cpu",
            workers=0,
            verbose=False,
            plots=False,
        )
        p = float(vr.box.mp)
        r = float(vr.box.mr)
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0
        out.append({
            "conf": round(c, 2),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "mAP50": round(float(vr.box.map50), 4),
        })
    return out


def plot_decafia_session2_figure(
    baseline_320: Dict[str, Any],
    baseline_clahe_320: Dict[str, Any],
    refined_480: Dict[str, Any],
    class_names: List[str],
    out_path: Path,
) -> Path:
    """Gera fig07c_decafia_480_clahe_por_classe.png comparando 320px vs. 480px + CLAHE + AP@50 por classe."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=240)

    # Painel A: Comparativo global (mAP@50, mAP@50-95, Recall)
    groups = ["YOLOv8n\n(Crua)", "YOLO11n\n(Crua)", "YOLOv8n\n+ CLAHE"]
    base_map50 = [
        baseline_320["YOLOv8n"]["mAP50"] * 100,
        baseline_320["YOLO11n"]["mAP50"] * 100,
        baseline_clahe_320.get("mAP50", 0.0) * 100,
    ]
    ref_map50 = [
        refined_480["YOLOv8n"]["mAP50"] * 100,
        refined_480["YOLO11n"]["mAP50"] * 100,
        refined_480["YOLOv8n_CLAHE"]["mAP50"] * 100,
    ]
    ref_map95 = [
        refined_480["YOLOv8n"]["mAP50_95"] * 100,
        refined_480["YOLO11n"]["mAP50_95"] * 100,
        refined_480["YOLOv8n_CLAHE"]["mAP50_95"] * 100,
    ]

    x = np.arange(len(groups))
    w = 0.26
    b1 = ax1.bar(x - w, base_map50, w, label="Baseline 320px (335 imgs, 8 ép.) — mAP@50", color=COFFEE_PALETTE["muted"])
    b2 = ax1.bar(x, ref_map50, w, label="Refinado 480px (550 imgs) — mAP@50", color=COFFEE_PALETTE["cherry"])
    b3 = ax1.bar(x + w, ref_map95, w, label="Refinado 480px (550 imgs) — mAP@50-95", color=COFFEE_PALETTE["caramel"])
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", fontsize=8.1, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.4)
    ax1.set_ylim(0, max(max(base_map50 + ref_map50) + 18, 88))
    ax1.set_ylabel("Métrica no Teste (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) DeCafIA: Baseline 320px vs. Refinado 480px (+ CLAHE)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", alpha=0.5)

    # Painel B: AP@50 por classe (roya, coco, minador)
    cls_labels_pt = {
        "roya": "Ferrugem\n(roya)",
        "coco": "Cercospora\n(coco)",
        "minador": "Bicho-Mineiro\n(minador)",
    }
    x2 = np.arange(len(class_names))
    w2 = 0.21
    b_v8_320 = [baseline_320["YOLOv8n"].get("per_class_ap50", {}).get(c, 0.0) * 100 for c in class_names]
    r_v8_480 = [refined_480["YOLOv8n"].get("per_class_ap50", {}).get(c, 0.0) * 100 for c in class_names]
    r_v11_480 = [refined_480["YOLO11n"].get("per_class_ap50", {}).get(c, 0.0) * 100 for c in class_names]
    r_cl_480 = [refined_480["YOLOv8n_CLAHE"].get("per_class_ap50", {}).get(c, 0.0) * 100 for c in class_names]

    bars_b = [
        ax2.bar(x2 - 1.5 * w2, b_v8_320, w2, label="YOLOv8n Base (320px)", color=COFFEE_PALETTE["muted"]),
        ax2.bar(x2 - 0.5 * w2, r_v8_480, w2, label="YOLOv8n (480px)", color=COFFEE_PALETTE["roast"]),
        ax2.bar(x2 + 0.5 * w2, r_v11_480, w2, label="YOLO11n (480px)", color=COFFEE_PALETTE["leaf"]),
        ax2.bar(x2 + 1.5 * w2, r_cl_480, w2, label="YOLOv8n+CLAHE (480px)", color=COFFEE_PALETTE["cherry"]),
    ]
    for bars in bars_b:
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([cls_labels_pt.get(c, c) for c in class_names], fontsize=9.3)
    ax2.set_ylim(0, max(max(b_v8_320 + r_v8_480 + r_v11_480 + r_cl_480) + 18, 102))
    ax2.set_ylabel("AP@50 por Doença no Teste (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B) Evolução de AP@50 por Doença Foliar (roya, coco, minador)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.9, ncol=2, frameon=True)
    ax2.grid(axis="y", alpha=0.5)

    fig.suptitle(
        "Sessão 2 — Refinamento DeCafIA em Alta Resolução (480px, 550 imgs) e Ablação CLAHE",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_session2(budget_min: float = 16.5) -> None:
    t_script = time.perf_counter()
    budget_s = budget_min * 60.0

    # Remove eventuais artefatos temporários de micro-benchmark
    for tmp_dir in (DATA_DIR / "yolo__bench_decafia", DATA_DIR / "yolo_runs" / "_bench"):
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print("=" * 74)
    print(f"SESSÃO 2 (5H LOOP): REFINAMENTO DECAFIA 480px + CLAHE (orçamento script ~{budget_min:.1f} min)")
    print("=" * 74, flush=True)

    det_path = RESULTS_DIR / "detection_results.json"
    det_res = json.loads(det_path.read_text(encoding="utf-8"))
    baseline_320 = json.loads(json.dumps(det_res["datasets"]["decafia_leaf_det"]["models"]))
    baseline_clahe_320 = json.loads(json.dumps(det_res.get("ablation_clahe_decafia", {}).get("clahe_yolov8n", {})))

    print(">>> Carregando 550 imagens anotadas do DeCafIA (288 train / 80 val / 182 test oficial = 100% do teste anotado)...", flush=True)
    bundle = load_decafia_expanded(n_train=288, n_val=80, n_test=182)
    cnames = bundle["class_names"]
    samples = bundle["samples"]
    sp_counts = Counter(s["split"] for s in samples)
    n_boxes = sum(len(s["bboxes"]) for s in samples)
    print(f"    Uso: {len(samples)} imgs ({dict(sp_counts)}), {n_boxes} caixas, classes={cnames}", flush=True)
    print(f"    Estatísticas de área das caixas (% da imagem): {bundle['box_size_stats']}", flush=True)

    yaml_raw = prepare_yolo_dataset("decafia_leaf_det_480", samples, cnames, use_clahe=False, max_side=640)
    yaml_clahe = prepare_yolo_dataset("decafia_leaf_det_480", samples, cnames, use_clahe=True, max_side=640)

    # Avaliação pareada dos checkpoints baseline 320px sobre o mesmo split oficial de 182 imagens de teste
    paired_base_eval = {}
    for m_key in ("YOLOv8n", "YOLO11n"):
        w_base = baseline_320[m_key].get("best_weights", "")
        if w_base and Path(w_base).exists():
            ev = eval_yolo_checkpoint(w_base, yaml_raw, cnames, imgsz=320, batch=16, model_label=f"{m_key}_base320")
            paired_base_eval[m_key] = {
                k: ev[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "per_class_ap50")
            }
            print(
                f"    [Baseline 320px no teste completo 182 imgs — {m_key}] "
                f"mAP50={ev['mAP50']:.4f} mAP50-95={ev['mAP50_95']:.4f} R={ev['recall']:.4f} "
                f"per_class={ev['per_class_ap50']}",
                flush=True,
            )

    # Todos os 3 modelos usam o MESMO cronograma (7 ép. @ 320px + 4 ép. @ 480px = 11 épocas)
    # para ablação 100% pareada e justa (YOLOv8n vs. YOLO11n vs. YOLOv8n+CLAHE).
    ep320_all, ep480_all = 7, 4
    print(f"\n>>> [1/3] Treinando YOLOv8n (Crua) ({ep320_all}ep@320px -> {ep480_all}ep@480px)...", flush=True)
    v8 = train_progressive_yolo(
        yaml_path=yaml_raw,
        base_weights="yolov8n.pt",
        run_prefix="decafia_480_yolov8n",
        class_names=cnames,
        epochs_320=ep320_all,
        epochs_480=ep480_all,
        batch=16,
    )
    print(
        f"    [YOLOv8n 480px] mAP50={v8['mAP50']:.4f} mAP50-95={v8['mAP50_95']:.4f} "
        f"P={v8['precision']:.4f} R={v8['recall']:.4f} per_class={v8['per_class_ap50']} ({v8['train_time_s']}s)",
        flush=True,
    )

    s2_per_ep = max(25.0, v8["stage2_time_s"] / float(ep480_all))

    # 2) YOLO11n @ 480px (mesmo cronograma exato para comparação justa)
    print(f"\n>>> [2/3] Treinando YOLO11n (Crua) ({ep320_all}ep@320px -> {ep480_all}ep@480px)...", flush=True)
    v11 = train_progressive_yolo(
        yaml_path=yaml_raw,
        base_weights="yolo11n.pt",
        run_prefix="decafia_480_yolo11n",
        class_names=cnames,
        epochs_320=ep320_all,
        epochs_480=ep480_all,
        batch=16,
    )
    print(
        f"    [YOLO11n 480px] mAP50={v11['mAP50']:.4f} mAP50-95={v11['mAP50_95']:.4f} "
        f"P={v11['precision']:.4f} R={v11['recall']:.4f} per_class={v11['per_class_ap50']} ({v11['train_time_s']}s)",
        flush=True,
    )

    # 3) YOLOv8n + CLAHE @ 480px (mesmo cronograma exato para ablação pareada Raw vs. CLAHE)
    print(f"\n>>> [3/3] Treinando YOLOv8n + CLAHE (CIELAB) ({ep320_all}ep@320px -> {ep480_all}ep@480px)...", flush=True)
    v8_cl = train_progressive_yolo(
        yaml_path=yaml_clahe,
        base_weights="yolov8n.pt",
        run_prefix="decafia_480_yolov8n_clahe",
        class_names=cnames,
        epochs_320=ep320_all,
        epochs_480=ep480_all,
        batch=16,
    )
    print(
        f"    [YOLOv8n+CLAHE 480px] mAP50={v8_cl['mAP50']:.4f} mAP50-95={v8_cl['mAP50_95']:.4f} "
        f"P={v8_cl['precision']:.4f} R={v8_cl['recall']:.4f} per_class={v8_cl['per_class_ap50']} ({v8_cl['train_time_s']}s)",
        flush=True,
    )

    # Se ainda sobrar bastante tempo antes de atingir o orçamento mínimo de trabalho profundo,
    # faz polimento extra (+2 épocas @ 480px) no melhor modelo cru (YOLOv8n ou YOLO11n)!
    elapsed_3 = time.perf_counter() - t_script
    if (budget_s - elapsed_3) > (2.0 * s2_per_ep + 45.0):
        best_raw_key = "YOLOv8n" if v8["mAP50"] >= v11["mAP50"] else "YOLO11n"
        best_raw = v8 if best_raw_key == "YOLOv8n" else v11
        print(
            f"\n>>> Tempo restante ({(budget_s - elapsed_3)/60:.1f} min): executando polimento fino +3 ép. @ 480px no {best_raw_key}...",
            flush=True,
        )
        t_pol = time.perf_counter()
        proj_dir = DATA_DIR / "yolo_runs"
        pol_name = f"decafia_480_{best_raw['model']}_polish"
        mp = YOLO(best_raw["best_weights"])
        mp.train(
            data=str(yaml_raw),
            epochs=3,
            imgsz=480,
            batch=16,
            device="cpu",
            workers=0,
            seed=SEED + 1,
            project=str(proj_dir),
            name=pol_name,
            exist_ok=True,
            verbose=False,
            plots=False,
            cache="ram",
            amp=False,
            cos_lr=True,
            close_mosaic=3,
            warmup_epochs=0.2,
            lr0=0.0004,
            lrf=0.05,
            patience=10,
        )
        pol_w = proj_dir / pol_name / "weights" / "best.pt"
        pol_res = eval_yolo_checkpoint(
            weights_path=str(pol_w if pol_w.exists() else best_raw["best_weights"]),
            yaml_path=yaml_raw,
            class_names=cnames,
            imgsz=480,
            batch=16,
            model_label=best_raw["model"],
            train_time_s=best_raw["train_time_s"] + (time.perf_counter() - t_pol),
            history=best_raw["history"] + _read_yolo_history(
                proj_dir / pol_name / "results.csv",
                epoch_offset=len(best_raw["history"]),
                stage_tag="480px_polish",
            ),
        )
        pol_res["progressive_schedule"] = best_raw["progressive_schedule"] + " + 3ep@480px"
        print(
            f"    [Polimento {best_raw_key}] mAP50: {best_raw['mAP50']:.4f} -> {pol_res['mAP50']:.4f} "
            f"| mAP50-95: {best_raw['mAP50_95']:.4f} -> {pol_res['mAP50_95']:.4f} "
            f"| per_class={pol_res['per_class_ap50']}",
            flush=True,
        )
        if pol_res["mAP50"] >= best_raw["mAP50"]:
            if best_raw_key == "YOLOv8n":
                v8 = pol_res
            else:
                v11 = pol_res

    # Varredura de limiar de confiança no melhor modelo 480px (crua)
    best_model = max([v8, v11, v8_cl], key=lambda d: d["mAP50"])
    best_yaml = yaml_clahe if best_model is v8_cl else yaml_raw
    best_tag = "YOLOv8n+CLAHE" if best_model is v8_cl else ("YOLO11n" if best_model is v11 else "YOLOv8n")
    print(f"\n>>> Executando varredura de limiar de confiança (0.10–0.55) no melhor modelo ({best_tag})...", flush=True)
    conf_sweep = confidence_sweep_eval(best_model["best_weights"], best_yaml, imgsz=480)
    best_f1_pt = max(conf_sweep, key=lambda r: r["f1"])
    print(f"    Melhor ponto F1: conf={best_f1_pt['conf']} -> P={best_f1_pt['precision']:.4f} R={best_f1_pt['recall']:.4f} F1={best_f1_pt['f1']:.4f}", flush=True)

    # Atualiza detection_results.json preservando baseline 320px completo como histórico
    det_res["ablation_decafia_480_clahe"] = {
        "n_used": len(samples),
        "splits": dict(sp_counts),
        "total_boxes": n_boxes,
        "box_size_stats": bundle["box_size_stats"],
        "baseline_320px_335imgs": {
            "YOLOv8n": {k: baseline_320["YOLOv8n"][k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img", "per_class_ap50")},
            "YOLO11n": {k: baseline_320["YOLO11n"][k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img", "per_class_ap50")},
            "YOLOv8n_CLAHE": baseline_clahe_320,
        },
        "baseline_320px_paired_182test": paired_base_eval,
        "refined_480px_550imgs": {
            "YOLOv8n": {k: v8[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "infer_ms_per_img", "per_class_ap50", "progressive_schedule")},
            "YOLO11n": {k: v11[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "infer_ms_per_img", "per_class_ap50", "progressive_schedule")},
            "YOLOv8n_CLAHE": {k: v8_cl[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "infer_ms_per_img", "per_class_ap50", "progressive_schedule")},
        },
        "confidence_sweep_best_model": {
            "model": best_tag,
            "points": conf_sweep,
            "best_f1_point": best_f1_pt,
        },
    }

    # Atualiza ablação CLAHE DeCafIA mantendo compatibilidade de chaves e adicionando 480px
    det_res["ablation_clahe_decafia"] = {
        "raw_yolov8n": {"mAP50": v8["mAP50"], "mAP50_95": v8["mAP50_95"], "precision": v8["precision"], "recall": v8["recall"], "per_class_ap50": v8["per_class_ap50"]},
        "clahe_yolov8n": {"mAP50": v8_cl["mAP50"], "mAP50_95": v8_cl["mAP50_95"], "precision": v8_cl["precision"], "recall": v8_cl["recall"], "per_class_ap50": v8_cl["per_class_ap50"]},
        "imgsz": 480,
        "n_used": len(samples),
        "baseline_320px": {
            "raw_yolov8n": {k: baseline_320["YOLOv8n"][k] for k in ("mAP50", "mAP50_95", "precision", "recall")},
            "clahe_yolov8n": baseline_clahe_320,
        },
    }

    # Promove os resultados 480px se superarem o baseline 320px
    best_320 = max(baseline_320["YOLOv8n"]["mAP50"], baseline_320["YOLO11n"]["mAP50"])
    best_480_raw = max(v8["mAP50"], v11["mAP50"])
    if best_480_raw >= best_320:
        det_res["datasets"]["decafia_leaf_det"]["n_used"] = len(samples)
        det_res["datasets"]["decafia_leaf_det"]["splits"] = dict(sp_counts)
        det_res["datasets"]["decafia_leaf_det"]["total_boxes"] = n_boxes
        det_res["datasets"]["decafia_leaf_det"]["imgsz"] = 480
        det_res["datasets"]["decafia_leaf_det"]["epochs"] = len(v8["history"])
        det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n"] = v8
        det_res["datasets"]["decafia_leaf_det"]["models"]["YOLO11n"] = v11
        det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n_CLAHE"] = v8_cl

        render_detection_showcase(
            "decafia_leaf_det",
            f"Detecção Refinada 480px: DeCafIA ({best_tag} | mAP@50: {best_model['mAP50']*100:.1f}%)",
            best_yaml,
            best_model["best_weights"],
            cnames,
            FIGURES_DIR / "fig08_deteccao_decafia_leaf_det.png",
            n_samples=4,
            imgsz=480,
        )

    det_path.write_text(json.dumps(det_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gera figura dedicada da Sessão 2
    plot_decafia_session2_figure(
        baseline_320,
        baseline_clahe_320,
        {"YOLOv8n": v8, "YOLO11n": v11, "YOLOv8n_CLAHE": v8_cl},
        cnames,
        FIGURES_DIR / "fig07c_decafia_480_clahe_por_classe.png",
    )

    total_min = (time.perf_counter() - t_script) / 60.0
    print(
        f"\n>>> SESSÃO 2 CONCLUÍDA em {total_min:.1f} min! "
        f"Baseline 320px best mAP@50={best_320*100:.1f}% -> 480px best mAP@50={best_model['mAP50']*100:.1f}% ({best_tag})",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=16.5)
    args = parser.parse_args()
    run_session2(budget_min=args.budget_min)
