"""Sessão 10 — Experimento Complementar: Calibração PTQ Estática INT8 (QDQ Per-Channel)
vs. Quantização Dinâmica INT8 vs. ONNX FP32 nos conjuntos de teste intocados.

Resolve empiricamente a limitação aberta na Sessão 9:
- Na Sessão 9, quantização dinâmica (QUInt8) comprimiu ~73% em disco, mas degradou
  redes depthwise/Swish (MobileNetV3-Small, EfficientNet-B0, U-Net++ MobileNetV2).
- Aqui aplicamos `quant_pre_process` + `quantize_static` (QuantFormat.QDQ, ativação QUInt8,
  pesos QInt8 per-channel, calibração MinMax sobre imagens reais do split de VALIDAÇÃO —
  zero vazamento do teste) e medimos a métrica real de tarefa no conjunto de TESTE intocado
  (F1-Macro, mIoU 6-cls, Dice lesão), tamanho (MB) e latência/FPS (Edge MT e Mobile 1-Core).

Saídas:
- data/onnx_models/*_ptq_static_int8.onnx (ignorado no git)
- results/onnx_ptq_static_ablation.json
- results/onnx_edge_benchmark.json (campo `ptq_static_ablation` atualizado)
- results/figures/fig16b_onnx_ptq_static_vs_dynamic.png
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from sklearn.metrics import f1_score

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, NUM_THREADS, RESULTS_DIR, SEED
from src.data_loader import load_classification_dataset, load_segmentation_dataset
from src.exp_session7_leaf_severity import _unproject_prob_to_full, extract_leaf_roi

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    im = (im - MEAN) / STD
    return np.transpose(im, (2, 0, 1))[None, ...].astype(np.float32)


class CoffeeCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: List[np.ndarray]):
        self.input_name = input_name
        self.samples = samples
        self._iter = iter([{self.input_name: s} for s in self.samples])

    def get_next(self) -> Dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter([{self.input_name: s} for s in self.samples])


def _make_session(onnx_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _bench_ort(onnx_path: Path, sample_x: np.ndarray, threads: int, warmup: int = 4, iters: int = 24) -> Dict[str, float]:
    sess = _make_session(onnx_path, threads=threads)
    iname = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {iname: sample_x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {iname: sample_x})
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(times)), 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def _quantize_static_qdq(fp32_path: Path, out_path: Path, calib_tensors: List[np.ndarray]) -> Path:
    sess0 = _make_session(fp32_path, threads=1)
    iname = sess0.get_inputs()[0].name
    del sess0

    with tempfile.TemporaryDirectory() as tmpd:
        pre_path = Path(tmpd) / f"{fp32_path.stem}_prep.onnx"
        try:
            quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=False)
        except Exception:
            quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=True)
        reader = CoffeeCalibReader(iname, calib_tensors)
        quantize_static(
            model_input=str(pre_path),
            model_output=str(out_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
    return out_path


def _eval_cls(onnx_path: Path, test_tensors: List[np.ndarray], test_y: np.ndarray) -> Tuple[float, np.ndarray]:
    sess = _make_session(onnx_path, threads=NUM_THREADS)
    iname = sess.get_inputs()[0].name
    preds = []
    for x in test_tensors:
        logits = sess.run(None, {iname: x})[0]
        preds.append(int(np.argmax(logits[0])))
    preds_arr = np.array(preds, dtype=np.int64)
    f1 = float(f1_score(test_y, preds_arr, average="macro"))
    return f1, preds_arr


def _eval_cherry_seg(onnx_path: Path, test_tensors: List[np.ndarray], test_masks: List[np.ndarray], n_classes: int = 6) -> Tuple[float, List[np.ndarray]]:
    sess = _make_session(onnx_path, threads=NUM_THREADS)
    iname = sess.get_inputs()[0].name
    inter = np.zeros(n_classes, dtype=np.float64)
    union = np.zeros(n_classes, dtype=np.float64)
    preds_all = []
    for x, gt in zip(test_tensors, test_masks):
        logits = sess.run(None, {iname: x})[0][0]
        pr = np.argmax(logits, axis=0).astype(np.uint8)
        gt_r = cv2.resize(gt, (pr.shape[1], pr.shape[0]), interpolation=cv2.INTER_NEAREST)
        preds_all.append(pr)
        for c in range(n_classes):
            pm = pr == c
            gm = gt_r == c
            inter[c] += float(np.logical_and(pm, gm).sum())
            union[c] += float(np.logical_or(pm, gm).sum())
    valid = union > 0
    miou = float(np.mean(inter[valid] / union[valid]))
    return miou, preds_all


def _eval_leaf_seg(
    onnx_path: Path,
    test_crops: List[np.ndarray],
    test_masks_full: List[np.ndarray],
    test_bboxes: List[Tuple[int, int, int, int]],
    test_leaves: List[np.ndarray],
    thr: float = 0.50,
) -> Tuple[float, List[np.ndarray]]:
    sess = _make_session(onnx_path, threads=NUM_THREADS)
    iname = sess.get_inputs()[0].name
    tp, fp, fn = 0.0, 0.0, 0.0
    preds_all = []
    for x, gt_full, bbox, leaf_m in zip(test_crops, test_masks_full, test_bboxes, test_leaves):
        logits = sess.run(None, {iname: x})[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        prob_full = _unproject_prob_to_full(prob, gt_full.shape[:2], bbox, leaf_m)
        pr = (prob_full >= thr).astype(np.uint8)
        gt_b = (gt_full > 0).astype(np.uint8)
        preds_all.append(pr)
        tp += float(np.logical_and(pr == 1, gt_b == 1).sum())
        fp += float(np.logical_and(pr == 1, gt_b == 0).sum())
        fn += float(np.logical_and(pr == 0, gt_b == 1).sum())
    dice = float((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
    return dice, preds_all


def _plot_ptq_ablation(records: List[Dict[str, Any]], out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=240)
    labels = [r["short_label"] for r in records]
    x = np.arange(len(records))
    w = 0.25

    v_fp32 = [r["fp32"]["test_metric_pct"] for r in records]
    v_dyn = [r["dynamic_int8"]["test_metric_pct"] for r in records]
    v_stat = [r["static_ptq_int8"]["test_metric_pct"] for r in records]

    b1 = ax1.bar(x - w, v_fp32, w, label="ONNX FP32 (Referência)", color=COFFEE_PALETTE["espresso"])
    b2 = ax1.bar(x, v_dyn, w, label="INT8 Dinâmica (Sessão 9)", color="#DC2626", alpha=0.85)
    b3 = ax1.bar(x + w, v_stat, w, label="INT8 PTQ Estática QDQ (Sessão 10)", color=COFFEE_PALETTE["leaf"])
    for idx_b, bars in enumerate((b1, b2, b3)):
        y_off = 3.2 if idx_b == 1 else 1.0
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + y_off, f"{h:.1f}%", ha="center", fontsize=6.9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Métrica Real no Teste Intocado (%)", fontsize=9.6, fontweight="bold")
    ax1.set_title("A) Qualidade Real no Teste: FP32 vs. INT8 Dinâmica vs. PTQ Estática", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax1.grid(axis="y", alpha=0.45)

    # Painel B: Tamanho (MB) + Latência Edge (ms)
    sz_fp32 = [r["fp32"]["size_mb"] for r in records]
    sz_stat = [r["static_ptq_int8"]["size_mb"] for r in records]
    fps_stat = [r["static_ptq_int8"]["edge_mt"]["fps"] for r in records]

    w2 = 0.34
    s1 = ax2.bar(x - w2 / 2, sz_fp32, w2, label="ONNX FP32 (MB)", color="#94A3B8")
    s2 = ax2.bar(x + w2 / 2, sz_stat, w2, label="ONNX PTQ Estática INT8 (MB)", color=COFFEE_PALETTE["caramel"])
    for b, sz in zip(s1, sz_fp32):
        ax2.text(b.get_x() + b.get_width() / 2, sz + 0.8, f"{sz:.1f}", ha="center", fontsize=7.6, color="#475569")
    for b, r in zip(s2, records):
        sz = r["static_ptq_int8"]["size_mb"]
        comp = r["static_ptq_int8"]["compression_vs_fp32_pct"]
        ax2.text(b.get_x() + b.get_width() / 2, sz + 0.8, f"{sz:.1f}\n(-{comp:.0f}%)", ha="center", fontsize=7.5, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0, max(sz_fp32) * 1.25)
    ax2.set_ylabel("Tamanho do Modelo ONNX em Disco (MB)", fontsize=9.6, fontweight="bold")
    ax2.set_title("B) Compressão Real em Disco (~73%) via PTQ Estática QDQ INT8", fontsize=10.6, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True)
    ax2.grid(axis="y", alpha=0.45)

    fig.suptitle(
        "Ablação de Quantização INT8 em Produção Edge (Sessão 10): Resgate de Redes Depthwise/Swish via PTQ Estática",
        fontsize=12.6, fontweight="bold", y=0.985, color=COFFEE_PALETTE["espresso"],
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_ptq_static_ablation() -> Dict[str, Any]:
    t0_all = time.perf_counter()
    onnx_dir = DATA_DIR / "onnx_models"
    np.random.seed(SEED)

    print(">>> [Sessão 10] Carregando splits reais de validação (calibração) e teste (avaliação)...", flush=True)
    cls_bundle = load_classification_dataset("coffee_leaf_multi")
    cls_va_imgs, _ = cls_bundle["val"]
    cls_te_imgs, cls_te_y = cls_bundle["test"]

    ch_bundle = load_segmentation_dataset("cherry_maturity_seg")
    ch_va_imgs, _ = ch_bundle["val"]
    ch_te_imgs, ch_te_masks = ch_bundle["test"]

    lf_bundle = load_segmentation_dataset("leaf_lesion_seg")
    lf_va_imgs, _ = lf_bundle["val"]
    lf_te_imgs, lf_te_masks = lf_bundle["test"]

    # Pré-crop PdI da folha para U-Net++ 288px (mesmo pipeline exato da Sessão 7)
    lf_va_crops = []
    for im in lf_va_imgs:
        _, (x0, y0, x1, y1) = extract_leaf_roi(im)
        lf_va_crops.append(_prep_rgb(im[y0:y1, x0:x1], 288))
    lf_te_crops, lf_te_bboxes, lf_te_leaves = [], [], []
    for im in lf_te_imgs:
        lm, bbox = extract_leaf_roi(im)
        x0, y0, x1, y1 = bbox
        lf_te_crops.append(_prep_rgb(im[y0:y1, x0:x1], 288))
        lf_te_bboxes.append(bbox)
        lf_te_leaves.append(lm)

    # Limiar calibrado em validação salvo na Sessão 7 (fallback 0.50)
    seg_ref = json.loads((RESULTS_DIR / "segmentation_refined.json").read_text(encoding="utf-8"))
    lf_thr = float(seg_ref["leaf_lesion_seg"]["refined_crop288"]["UNetPlusPlus_MobileNetV2_Crop288"].get("best_threshold_val", 0.50))

    specs = [
        ("cls_mobilenetv3_128", "MobileNetV3\n(128px)", "Classificação", "F1-Macro (Doenças 5-cls)", 128, "cls"),
        ("cls_efficientnet_b0_192", "EfficientNet-B0\n(192px)", "Classificação", "F1-Macro (Doenças 5-cls)", 192, "cls"),
        ("cls_resnet18_192", "ResNet18\n(192px)", "Classificação", "F1-Macro (Doenças 5-cls)", 192, "cls"),
        ("seg_unet_mnv2_224", "U-Net MNv2\n(224px 6-cls)", "Segmentação", "mIoU 6-cls (Cerejas)", 224, "cherry"),
        ("seg_deeplabv3p_rn18_224", "DeepLabV3+\n(224px 6-cls)", "Segmentação", "mIoU 6-cls (Cerejas)", 224, "cherry"),
        ("seg_unetpp_mnv2_288", "U-Net++ MNv2\n(288px Lesão)", "Segmentação", "Dice Lesão (Pré-Crop)", 288, "leaf"),
    ]

    records: List[Dict[str, Any]] = []
    for key, short_lbl, pillar, metric_name, sz, kind in specs:
        fp32_p = onnx_dir / f"{key}_fp32.onnx"
        dyn_p = onnx_dir / f"{key}_int8.onnx"
        stat_p = onnx_dir / f"{key}_ptq_static_int8.onnx"
        if not fp32_p.exists() or not dyn_p.exists():
            print(f"  [SKIP] {key}: arquivo ONNX ausente", flush=True)
            continue

        if kind == "cls":
            calib_x = [_prep_rgb(im, sz) for im in cls_va_imgs[:48]]
            test_x = [_prep_rgb(im, sz) for im in cls_te_imgs]
        elif kind == "cherry":
            calib_x = [_prep_rgb(im, sz) for im in ch_va_imgs[:48]]
            test_x = [_prep_rgb(im, sz) for im in ch_te_imgs]
        else:
            calib_x = lf_va_crops[:48]
            test_x = lf_te_crops

        print(f">>> Calibrando PTQ Estática QDQ INT8 para {key} ({len(calib_x)} imgs de validação)...", flush=True)
        _quantize_static_qdq(fp32_p, stat_p, calib_x)

        if kind == "cls":
            m_fp32, p_fp32 = _eval_cls(fp32_p, test_x, cls_te_y)
            m_dyn, p_dyn = _eval_cls(dyn_p, test_x, cls_te_y)
            m_stat, p_stat = _eval_cls(stat_p, test_x, cls_te_y)
            agr_dyn = float(np.mean(p_dyn == p_fp32))
            agr_stat = float(np.mean(p_stat == p_fp32))
        elif kind == "cherry":
            m_fp32, p_fp32 = _eval_cherry_seg(fp32_p, test_x, ch_te_masks)
            m_dyn, p_dyn = _eval_cherry_seg(dyn_p, test_x, ch_te_masks)
            m_stat, p_stat = _eval_cherry_seg(stat_p, test_x, ch_te_masks)
            agr_dyn = float(np.mean([np.mean(a == b) for a, b in zip(p_dyn, p_fp32)]))
            agr_stat = float(np.mean([np.mean(a == b) for a, b in zip(p_stat, p_fp32)]))
        else:
            m_fp32, p_fp32 = _eval_leaf_seg(fp32_p, test_x, lf_te_masks, lf_te_bboxes, lf_te_leaves, thr=lf_thr)
            m_dyn, p_dyn = _eval_leaf_seg(dyn_p, test_x, lf_te_masks, lf_te_bboxes, lf_te_leaves, thr=lf_thr)
            m_stat, p_stat = _eval_leaf_seg(stat_p, test_x, lf_te_masks, lf_te_bboxes, lf_te_leaves, thr=lf_thr)
            agr_dyn = float(np.mean([np.mean(a == b) for a, b in zip(p_dyn, p_fp32)]))
            agr_stat = float(np.mean([np.mean(a == b) for a, b in zip(p_stat, p_fp32)]))

        sz_fp32 = fp32_p.stat().st_size / 1_000_000.0
        sz_dyn = dyn_p.stat().st_size / 1_000_000.0
        sz_stat = stat_p.stat().st_size / 1_000_000.0

        b_fp32_mt = _bench_ort(fp32_p, test_x[0], threads=NUM_THREADS)
        b_stat_mt = _bench_ort(stat_p, test_x[0], threads=NUM_THREADS)
        b_stat_1t = _bench_ort(stat_p, test_x[0], threads=1)

        rec = {
            "key": key,
            "short_label": short_lbl,
            "label": short_lbl.replace("\n", " "),
            "pillar": pillar,
            "metric_name": metric_name,
            "calib_samples": len(calib_x),
            "test_samples": len(test_x),
            "fp32": {
                "size_mb": round(sz_fp32, 2),
                "test_metric_pct": round(m_fp32 * 100.0, 2),
                "edge_mt": b_fp32_mt,
            },
            "dynamic_int8": {
                "size_mb": round(sz_dyn, 2),
                "compression_vs_fp32_pct": round((1.0 - sz_dyn / sz_fp32) * 100.0, 1),
                "test_metric_pct": round(m_dyn * 100.0, 2),
                "delta_vs_fp32_pp": round((m_dyn - m_fp32) * 100.0, 2),
                "agreement_vs_fp32_pct": round(agr_dyn * 100.0, 2),
            },
            "static_ptq_int8": {
                "size_mb": round(sz_stat, 2),
                "compression_vs_fp32_pct": round((1.0 - sz_stat / sz_fp32) * 100.0, 1),
                "test_metric_pct": round(m_stat * 100.0, 2),
                "delta_vs_fp32_pp": round((m_stat - m_fp32) * 100.0, 2),
                "recovery_vs_dynamic_pp": round((m_stat - m_dyn) * 100.0, 2),
                "agreement_vs_fp32_pct": round(agr_stat * 100.0, 2),
                "edge_mt": b_stat_mt,
                "mobile_1t": b_stat_1t,
            },
        }
        records.append(rec)
        print(
            f"  [{key}] FP32={m_fp32*100:.1f}% | DynINT8={m_dyn*100:.1f}% ({(m_dyn-m_fp32)*100:+.1f}pp) | "
            f"StaticPTQ={m_stat*100:.1f}% ({(m_stat-m_fp32)*100:+.1f}pp, agr={agr_stat*100:.1f}%) | "
            f"{sz_fp32:.1f}->{sz_stat:.1f} MB (-{(1-sz_stat/sz_fp32)*100:.1f}%) | {b_stat_mt['mean_ms']}ms Edge / {b_stat_1t['mean_ms']}ms 1T",
            flush=True,
        )

    fig_p = FIGURES_DIR / "fig16b_onnx_ptq_static_vs_dynamic.png"
    _plot_ptq_ablation(records, fig_p)

    elapsed_min = round((time.perf_counter() - t0_all) / 60.0, 2)
    mean_drop_dyn = round(float(np.mean([r["dynamic_int8"]["delta_vs_fp32_pp"] for r in records])), 2)
    mean_drop_stat = round(float(np.mean([r["static_ptq_int8"]["delta_vs_fp32_pp"] for r in records])), 2)
    mean_comp_stat = round(float(np.mean([r["static_ptq_int8"]["compression_vs_fp32_pct"] for r in records])), 1)

    out = {
        "session": 10,
        "method": "ONNX Runtime Static PTQ (QuantFormat.QDQ, Activation=QUInt8, Weight=QInt8 per-channel, MinMax on held-out val)",
        "elapsed_min": elapsed_min,
        "summary": {
            "n_models_evaluated": len(records),
            "mean_delta_dynamic_int8_pp": mean_drop_dyn,
            "mean_delta_static_ptq_int8_pp": mean_drop_stat,
            "mean_compression_static_pct": mean_comp_stat,
        },
        "models": records,
        "figure": fig_p.name,
    }
    out_p = RESULTS_DIR / "onnx_ptq_static_ablation.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Integra resumo no onnx_edge_benchmark.json principal
    ox_p = RESULTS_DIR / "onnx_edge_benchmark.json"
    if ox_p.exists():
        ox = json.loads(ox_p.read_text(encoding="utf-8"))
        ox["ptq_static_ablation"] = out
        ox_p.write_text(json.dumps(ox, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f">>> [Sessão 10 PTQ] Concluído em {elapsed_min:.2f} min | Queda média DynINT8: {mean_drop_dyn:+.2f} p.p. "
        f"-> PTQ Estática: {mean_drop_stat:+.2f} p.p. | Compressão média: -{mean_comp_stat:.1f}% | Figura: {fig_p.name}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    run_ptq_static_ablation()
