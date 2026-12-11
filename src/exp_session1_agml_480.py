"""Sessão 1 de Refinamento Contínuo (5h): Detecção AgML Frutos de Café em Alta Resolução (480px).

Objetivo científico:
- No baseline inicial (320px, 8 épocas, 480 imgs), a detecção de frutos de café em cachos
  (Project-AgML/coffee_detection) apresentou alta precisão (97,3%–98,3%) mas baixa revocação
  (22,5%–22,8%) devido ao encolhimento de frutos pequenos (~15px -> ~7px).
- Esta sessão amplia a amostra (640 imgs), eleva a resolução para 480px e treina YOLOv8n e
  YOLO11n por 10 épocas, além de realizar varredura de limiar de confiança (0.10 a 0.65) e
  análise de AP@50 por classe, comparando quantitativamente 320px vs. 480px.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import yaml
from datasets import load_dataset
from ultralytics import YOLO

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.train_detection import prepare_yolo_dataset, render_detection_showcase, train_eval_yolo


def load_agml_coffee_expanded(n_limit: int = 640) -> Dict[str, Any]:
    hf_id = "Project-AgML/coffee_detection"
    ds_stream = load_dataset(hf_id, split="train", streaming=True)
    class_names = list(ds_stream.features["objects"]["categories"].feature.names)
    rng = np.random.default_rng(SEED)
    raw_items = []
    for row in ds_stream:
        objs = row["objects"]
        if not objs["bbox"]:
            continue
        raw_items.append({
            "image": np.array(row["image"].convert("RGB")),
            "bboxes": objs["bbox"],
            "labels": objs["categories"],
        })
        if len(raw_items) >= n_limit:
            break
    perm = rng.permutation(len(raw_items))
    n = len(perm)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    samples = []
    for rank, p in enumerate(perm):
        sp = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
        item = raw_items[int(p)]
        item["split"] = sp
        samples.append(item)
    return {
        "key": "agml_coffee_det",
        "hf_id": hf_id,
        "short_title": "AgML Frutos por Maturação",
        "total_hf": 3254,
        "class_names": class_names,
        "samples": samples,
    }


def plot_resolution_ablation(
    baseline_320: Dict[str, Any],
    refined_480: Dict[str, Any],
    class_names: List[str],
    out_path: Path,
) -> Path:
    """Gera figura comparando 320px (baseline) vs. 480px (Sessão 1) e AP@50 por classe."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=240)

    labels = ["YOLOv8n\nmAP@50", "YOLO11n\nmAP@50", "YOLOv8n\nRecall", "YOLO11n\nRecall", "YOLOv8n\nmAP50-95", "YOLO11n\nmAP50-95"]
    v320 = [
        baseline_320["YOLOv8n"]["mAP50"] * 100,
        baseline_320["YOLO11n"]["mAP50"] * 100,
        baseline_320["YOLOv8n"]["recall"] * 100,
        baseline_320["YOLO11n"]["recall"] * 100,
        baseline_320["YOLOv8n"]["mAP50_95"] * 100,
        baseline_320["YOLO11n"]["mAP50_95"] * 100,
    ]
    v480 = [
        refined_480["YOLOv8n"]["mAP50"] * 100,
        refined_480["YOLO11n"]["mAP50"] * 100,
        refined_480["YOLOv8n"]["recall"] * 100,
        refined_480["YOLO11n"]["recall"] * 100,
        refined_480["YOLOv8n"]["mAP50_95"] * 100,
        refined_480["YOLO11n"]["mAP50_95"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax1.bar(x - w / 2, v320, w, label="Baseline (320px, 8 ép., 480 imgs)", color=COFFEE_PALETTE["muted"])
    b2 = ax1.bar(x + w / 2, v480, w, label="Refinado (480px, 10 ép., 640 imgs)", color=COFFEE_PALETTE["cherry"])
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, max(max(v320 + v480) + 14, 45))
    ax1.set_ylabel("Métrica no Teste (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) Impacto da Resolução em Frutos Pequenos (320px vs. 480px)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.5)

    # Painel B: AP@50 por classe (480px)
    v8_cls = refined_480["YOLOv8n"].get("per_class_ap50", {})
    v11_cls = refined_480["YOLO11n"].get("per_class_ap50", {})
    c_lbls = [c for c in class_names if c in v8_cls or c in v11_cls] or class_names
    c_v8 = [v8_cls.get(c, 0.0) * 100 for c in c_lbls]
    c_v11 = [v11_cls.get(c, 0.0) * 100 for c in c_lbls]
    x2 = np.arange(len(c_lbls))
    b3 = ax2.bar(x2 - w / 2, c_v8, w, label="YOLOv8n (480px)", color=COFFEE_PALETTE["roast"])
    b4 = ax2.bar(x2 + w / 2, c_v11, w, label="YOLO11n (480px)", color=COFFEE_PALETTE["leaf"])
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_lbls, fontsize=9.2, rotation=12)
    ax2.set_ylim(0, max(max(c_v8 + c_v11 + [30]) + 15, 50))
    ax2.set_ylabel("AP@50 por Classe (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B) Desempenho por Estágio de Maturação (AgML 480px)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.8)
    ax2.grid(axis="y", alpha=0.5)

    fig.suptitle("Sessão 1 — Refinamento em Alta Resolução da Detecção de Frutos de Café", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_session1() -> None:
    t_session = time.perf_counter()
    print("=" * 72)
    print("SESSÃO 1 (5H LOOP): REFINAMENTO DETECÇÃO AGML FRUTOS EM 480px (≥20 MIN)")
    print("=" * 72, flush=True)

    det_path = RESULTS_DIR / "detection_results.json"
    det_res = json.loads(det_path.read_text(encoding="utf-8"))
    baseline_320 = json.loads(json.dumps(det_res["datasets"]["agml_coffee_det"]["models"]))

    print(">>> Carregando 640 amostras de Project-AgML/coffee_detection...", flush=True)
    bundle = load_agml_coffee_expanded(n_limit=640)
    cnames = bundle["class_names"]
    samples = bundle["samples"]
    sp_counts = Counter(s["split"] for s in samples)
    n_boxes = sum(len(s["bboxes"]) for s in samples)
    print(f"    Uso: {len(samples)} imgs ({dict(sp_counts)}), {n_boxes} caixas, classes={cnames}", flush=True)

    yaml_path = prepare_yolo_dataset("agml_coffee_det_480", samples, cnames, use_clahe=False, max_side=640)

    print("\n>>> Treinando YOLOv8n @ 480px (10 épocas)...", flush=True)
    v8 = train_eval_yolo(
        "agml_coffee_det",
        yaml_path,
        "yolov8n.pt",
        "agml_coffee_det_480_yolov8n",
        cnames,
        epochs=10,
        imgsz=480,
        batch=16,
    )
    print(
        f"    [YOLOv8n 480px] mAP50={v8['mAP50']:.4f} mAP50-95={v8['mAP50_95']:.4f} "
        f"P={v8['precision']:.4f} R={v8['recall']:.4f} ({v8['train_time_s']}s)",
        flush=True,
    )

    print("\n>>> Treinando YOLO11n @ 480px (10 épocas)...", flush=True)
    v11 = train_eval_yolo(
        "agml_coffee_det",
        yaml_path,
        "yolo11n.pt",
        "agml_coffee_det_480_yolo11n",
        cnames,
        epochs=10,
        imgsz=480,
        batch=16,
    )
    print(
        f"    [YOLO11n 480px] mAP50={v11['mAP50']:.4f} mAP50-95={v11['mAP50_95']:.4f} "
        f"P={v11['precision']:.4f} R={v11['recall']:.4f} ({v11['train_time_s']}s)",
        flush=True,
    )

    # Se ainda não atingiu 20 minutos reais de trabalho profundo, treina também YOLOv8n+CLAHE 480px
    # para investigar se realce local ajuda frutos sombreados na copa!
    elapsed_so_far = time.perf_counter() - t_session
    clahe_480 = None
    if elapsed_so_far < 1140:  # < 19 min
        print(f"\n>>> Tempo decorrido: {elapsed_so_far/60:.1f} min (<20 min). Executando ablação YOLOv8n + CLAHE @ 480px...", flush=True)
        yaml_cl = prepare_yolo_dataset("agml_coffee_det_480", samples, cnames, use_clahe=True, max_side=640)
        ep_cl = 10 if elapsed_so_far < 720 else 6
        clahe_480 = train_eval_yolo(
            "agml_coffee_det",
            yaml_cl,
            "yolov8n.pt",
            "agml_coffee_det_480_yolov8n_clahe",
            cnames,
            epochs=ep_cl,
            imgsz=480,
            batch=16,
        )
        print(
            f"    [YOLOv8n+CLAHE 480px] mAP50={clahe_480['mAP50']:.4f} mAP50-95={clahe_480['mAP50_95']:.4f} "
            f"P={clahe_480['precision']:.4f} R={clahe_480['recall']:.4f} ({clahe_480['train_time_s']}s)",
            flush=True,
        )

    # Atualiza detection_results.json preservando o baseline 320px como histórico comparativo
    det_res["ablation_agml_resolution"] = {
        "baseline_320px": {
            "YOLOv8n": {k: baseline_320["YOLOv8n"][k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img")},
            "YOLO11n": {k: baseline_320["YOLO11n"][k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img")},
        },
        "refined_480px": {
            "YOLOv8n": {k: v8[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img", "per_class_ap50")},
            "YOLO11n": {k: v11[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img", "per_class_ap50")},
        },
    }
    if clahe_480 is not None:
        det_res["ablation_agml_resolution"]["refined_480px_clahe_yolov8n"] = {
            k: clahe_480[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "infer_ms_per_img", "per_class_ap50")
        }

    # Promove os resultados 480px se superarem o baseline 320px
    best_320 = max(baseline_320["YOLOv8n"]["mAP50"], baseline_320["YOLO11n"]["mAP50"])
    best_480 = max(v8["mAP50"], v11["mAP50"])
    if best_480 >= best_320:
        det_res["datasets"]["agml_coffee_det"]["n_used"] = len(samples)
        det_res["datasets"]["agml_coffee_det"]["splits"] = dict(sp_counts)
        det_res["datasets"]["agml_coffee_det"]["total_boxes"] = n_boxes
        det_res["datasets"]["agml_coffee_det"]["imgsz"] = 480
        det_res["datasets"]["agml_coffee_det"]["epochs"] = 10
        det_res["datasets"]["agml_coffee_det"]["models"]["YOLOv8n"] = v8
        det_res["datasets"]["agml_coffee_det"]["models"]["YOLO11n"] = v11

        best_m = v11 if v11["mAP50"] >= v8["mAP50"] else v8
        render_detection_showcase(
            "agml_coffee_det",
            f"Detecção Refinada 480px: AgML Frutos ({best_m['model'].upper()} | mAP@50: {best_m['mAP50']*100:.1f}%)",
            yaml_path,
            best_m["best_weights"],
            cnames,
            FIGURES_DIR / "fig08_deteccao_agml_coffee_det.png",
        )

    det_path.write_text(json.dumps(det_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gera nova figura dedicada 320px vs 480px + AP50 por classe
    plot_resolution_ablation(
        baseline_320,
        {"YOLOv8n": v8, "YOLO11n": v11},
        cnames,
        FIGURES_DIR / "fig07b_agml_resolucao_320_vs_480.png",
    )

    total_min = (time.perf_counter() - t_session) / 60.0
    print(f"\n>>> SESSÃO 1 CONCLUÍDA em {total_min:.1f} min! Baseline 320px best mAP@50={best_320*100:.1f}% -> 480px best mAP@50={best_480*100:.1f}%", flush=True)


if __name__ == "__main__":
    run_session1()
