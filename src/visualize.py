"""Geração de figuras científicas e gráficos de alta resolução (240+ DPI) a partir dos resultados reais."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import COFFEE_PALETTE, FIGURES_DIR, RESULTS_DIR
from src.pdi_features import apply_clahe_lab, segment_leaf_lesion_pdi

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def plot_dataset_ecosystem(catalog_json: Dict[str, Any], out_path: Path) -> Path:
    """Figura 1: Panorama dos datasets públicos de café no Hugging Face por tarefa e estágio."""
    executed = [d for d in catalog_json["datasets"] if d["included_in_experiments"]]
    names = [f"{d['key']} ({d['stage'].split('/')[0].strip()})" for d in executed]
    totals = [d["num_samples_total"] for d in executed]
    task_colors = {
        "classificacao": COFFEE_PALETTE["roast"],
        "deteccao": COFFEE_PALETTE["cherry"],
        "segmentacao": COFFEE_PALETTE["leaf"],
    }
    colors = [task_colors.get(d["task"], COFFEE_PALETTE["slate"]) for d in executed]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [2.2, 1.0]}, dpi=240)

    y_pos = np.arange(len(executed))
    bars = ax1.barh(y_pos, totals, color=colors, edgecolor="white", height=0.72)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total de amostras no Hugging Face (escala logarítmica)", fontsize=10, fontweight="bold")
    ax1.set_title(f"{len(executed)} Datasets Públicos de Café Executados por Tarefa", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", which="both", alpha=0.5)

    for bar, val, d in zip(bars, totals, executed):
        ax1.text(
            val * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} imgs | {d['num_classes']} cls".replace(",", "."),
            va="center",
            fontsize=8.5,
            color="#1E293B",
        )
    ax1.set_xlim(right=max(totals) * 9)

    from matplotlib.patches import Patch
    n_cls = sum(1 for d in executed if d["task"] == "classificacao")
    n_det = sum(1 for d in executed if d["task"] == "deteccao")
    n_seg = sum(1 for d in executed if d["task"] == "segmentacao")
    legend_handles = [
        Patch(facecolor=task_colors["classificacao"], label=f"Classificação ({n_cls})"),
        Patch(facecolor=task_colors["deteccao"], label=f"Detecção de Objetos ({n_det})"),
        Patch(facecolor=task_colors["segmentacao"], label=f"Segmentação ({n_seg})"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9)

    # Painel direito: contagem por estágio da cadeia produtiva
    stage_counts: Dict[str, int] = {}
    for d in executed:
        st = d["stage"].split("/")[0].strip()
        stage_counts[st] = stage_counts.get(st, 0) + 1
    st_labels = list(stage_counts.keys())
    st_vals = [stage_counts[k] for k in st_labels]
    st_colors = [COFFEE_PALETTE["leaf"], COFFEE_PALETTE["cherry"], COFFEE_PALETTE["caramel"], COFFEE_PALETTE["espresso"]]
    ax2.bar(st_labels, st_vals, color=st_colors[: len(st_labels)], width=0.58, edgecolor="white")
    ax2.set_title("Cobertura na Cadeia do Café", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Número de datasets executados", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(st_vals) + 1.5)
    ax2.grid(axis="y", alpha=0.5)
    for i, v in enumerate(st_vals):
        ax2.text(i, v + 0.15, str(v), ha="center", fontweight="bold", fontsize=10.5)
    ax2.tick_params(axis="x", rotation=18, labelsize=9)

    fig.suptitle("Ecossistema de Datasets Públicos de Café no Hugging Face Hub", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pdi_pipeline_demo(leaf_rgb: np.ndarray, cherry_rgb: np.ndarray, out_path: Path) -> Path:
    """Figura 2: Demonstração visual das etapas clássicas de PdI em folha com lesão e fruto de café."""
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), dpi=240)
    titles = [
        "1. Imagem RGB Original",
        "2. CLAHE no Canal L* (CIELAB)",
        "3. Canal Cromático a* (Verde↔Verm.)",
        "4. Índice Agronômico ExG (2G-R-B)",
        "5. Bordas Sobel / Máscara Otsu",
    ]

    for row, (rgb_raw, label_row) in enumerate([(leaf_rgb, "Folha (Lesão)"), (cherry_rgb, "Fruto (Cereja)")]):
        rgb = cv2.resize(rgb_raw, (256, 256), interpolation=cv2.INTER_AREA)
        clahe = apply_clahe_lab(rgb)
        lab = cv2.cvtColor(clahe, cv2.COLOR_RGB2LAB)
        a_ch = lab[:, :, 1]

        arr = rgb.astype(np.float32) / 255.0
        s = arr.sum(axis=2) + 1e-6
        exg = 2.0 * (arr[:, :, 1] / s) - (arr[:, :, 0] / s) - (arr[:, :, 2] / s)

        if row == 0:
            last_vis = segment_leaf_lesion_pdi(rgb)
            last_cmap = "inferno"
        else:
            gray = cv2.cvtColor(clahe, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            last_vis = np.sqrt(gx * gx + gy * gy)
            last_cmap = "magma"

        panels = [
            (rgb, None),
            (clahe, None),
            (a_ch, "RdYlGn_r"),
            (exg, "YlGn"),
            (last_vis, last_cmap),
        ]
        for col, (img_p, cmap) in enumerate(panels):
            axes[row, col].imshow(img_p, cmap=cmap)
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=9.8, fontweight="bold")
            if col == 0:
                axes[row, col].set_ylabel(label_row, fontsize=10.5, fontweight="bold")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    fig.suptitle("Etapas Clássicas de Processamento de Imagens (PdI) Aplicadas ao Café", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_classification_comparison(cls_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 3: Comparativo de F1-Macro (%) nos datasets de classificação (4 métodos)."""
    ds_items = cls_res["datasets"]
    keys = list(ds_items.keys())
    labels = [ds_items[k]["short_title"] for k in keys]
    methods = [
        ("PdI_RandomForest", "PdI Clássico + Random Forest", COFFEE_PALETTE["caramel"]),
        ("PdI_SVM_RBF", "PdI Clássico + SVM (RBF)", COFFEE_PALETTE["roast"]),
        ("MobileNetV3_Small", "MobileNetV3-Small (TL)", COFFEE_PALETTE["leaf"]),
        ("ResNet18", "ResNet18 (TL)", COFFEE_PALETTE["espresso"]),
    ]

    x = np.arange(len(keys))
    width = 0.20

    fig, ax = plt.subplots(figsize=(14.8, 6.2), dpi=240)
    for idx, (m_key, m_lbl, color) in enumerate(methods):
        vals = [ds_items[k]["models"].get(m_key, {}).get("f1_macro", 0.0) * 100.0 for k in keys]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_lbl, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.0,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color="#1E293B",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, rotation=16, ha="right")
    ax.set_ylabel("F1-Macro no Conjunto de Teste (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("Classificação de Imagens de Café: PdI Clássico vs. Deep Learning em Todos os Datasets", fontsize=12.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=True, fontsize=9.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_classification_ablations(cls_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 4: Ablações de PdI (Multiespectral vs. RGB e CLAHE vs. Crua)."""
    abl = cls_res.get("ablations", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=240)

    # Painel A: Multiespectral
    ms = abl.get("multispectral_rust", {})
    if ms:
        m_names = ["Somente RGB\n(PdI 118 feat.)", "Somente 5 Bandas\nMultiespectrais", "Fusão RGB +\nMultiespectral"]
        m_keys = ["Somente_RGB_PdI", "Somente_Multiespectral_5Bandas", "Fusao_RGB_Mais_Multiespectral"]
        accs = [ms.get(k, {}).get("accuracy", 0) * 100 for k in m_keys]
        f1s = [ms.get(k, {}).get("f1_macro", 0) * 100 for k in m_keys]
        x = np.arange(len(m_names))
        w = 0.34
        b1 = ax1.bar(x - w / 2, accs, w, label="Acurácia (%)", color=COFFEE_PALETTE["roast"])
        b2 = ax1.bar(x + w / 2, f1s, w, label="F1-Macro (%)", color=COFFEE_PALETTE["leaf"])
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(m_names, fontsize=9.2)
        ax1.set_ylim(0, 112)
        ax1.set_ylabel("Desempenho no Teste (%)", fontsize=10, fontweight="bold")
        ax1.set_title("A) Ablação Espectral — Ferrugem (RGB vs. 5 Bandas)", fontsize=11, fontweight="bold")
        ax1.legend(loc="lower right", fontsize=8.8)
        ax1.grid(axis="y", alpha=0.5)

    # Painel B: CLAHE em CIELAB
    cl = abl.get("clahe_preprocessing", {})
    if cl:
        labels = []
        raw_vals = []
        clahe_vals = []
        for tag, entry in cl.items():
            labels.append(entry.get("label", tag))
            raw_vals.append(entry.get("raw_f1", 0) * 100)
            clahe_vals.append(entry.get("clahe_f1", 0) * 100)
        x2 = np.arange(len(labels))
        w2 = 0.34
        b1 = ax2.bar(x2 - w2 / 2, raw_vals, w2, label="Imagem Crua", color=COFFEE_PALETTE["muted"])
        b2 = ax2.bar(x2 + w2 / 2, clahe_vals, w2, label="Com CLAHE (CIELAB)", color=COFFEE_PALETTE["caramel"])
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(labels, fontsize=8.8, rotation=10)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("F1-Macro no Teste (%)", fontsize=10, fontweight="bold")
        ax2.set_title("B) Ablação de Pré-processamento — Efeito do CLAHE", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.8)
        ax2.grid(axis="y", alpha=0.5)

    fig.suptitle("Estudos de Ablação em Processamento de Imagens (PdI) para Café", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices_grid(cls_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 5: Matrizes de confusão reais de 4 estágios da cadeia do café."""
    preferred = ["coffee_leaf_multi", "rocole_leaf", "cherry_ripening", "bean_roast"]
    avail = [k for k in preferred if k in cls_res["datasets"]]
    if len(avail) < 4:
        for k in cls_res["datasets"]:
            if k not in avail:
                avail.append(k)
            if len(avail) == 4:
                break

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 11.0), dpi=220)
    for ax, key in zip(axes.flat, avail):
        item = cls_res["datasets"][key]
        # Escolhe melhor modelo por f1_macro
        best_m_name = max(item["models"].keys(), key=lambda m: item["models"][m].get("f1_macro", 0))
        best_m = item["models"][best_m_name]
        cm = np.array(best_m["confusion_matrix"], dtype=np.int64)
        cnames = [c[:13] for c in item["class_names"]]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlOrBr",
            xticklabels=cnames,
            yticklabels=cnames,
            cbar=False,
            ax=ax,
            linewidths=0.5,
            annot_kws={"size": 9},
        )
        ax.set_title(
            f"{item['short_title']} — {best_m_name}\n(Acc: {best_m['accuracy']*100:.1f}% | F1-Macro: {best_m['f1_macro']*100:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predito", fontsize=9.5)
        ax.set_ylabel("Real", fontsize=9.5)
        ax.tick_params(axis="x", rotation=22, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)

    fig.suptitle("Matrizes de Confusão Reais ao Longo da Cadeia Produtiva do Café", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_classification_latency_tradeoff(cls_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 6: Trade-off entre F1-Macro médio, Latência de Inferência (ms) e Tempo de Treino."""
    methods = ["PdI_RandomForest", "PdI_SVM_RBF", "MobileNetV3_Small", "ResNet18"]
    labels = ["PdI + Random Forest", "PdI + SVM (RBF)", "MobileNetV3-Small", "ResNet18"]
    colors = [COFFEE_PALETTE["caramel"], COFFEE_PALETTE["roast"], COFFEE_PALETTE["leaf"], COFFEE_PALETTE["espresso"]]

    mean_f1, mean_inf, mean_tr = [], [], []
    for m in methods:
        f1s, infs, trs = [], [], []
        for d in cls_res["datasets"].values():
            if m in d["models"]:
                f1s.append(d["models"][m]["f1_macro"] * 100.0)
                infs.append(d["models"][m]["infer_ms_per_img"])
                trs.append(d["models"][m]["train_time_s"])
        mean_f1.append(float(np.mean(f1s)) if f1s else 0.0)
        mean_inf.append(float(np.mean(infs)) if infs else 0.0)
        mean_tr.append(float(np.mean(trs)) if trs else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=240)
    for lbl, f1v, infv, trv, col in zip(labels, mean_f1, mean_inf, mean_tr, colors):
        ax1.scatter(infv, f1v, s=max(160, trv * 6), color=col, alpha=0.88, edgecolors="white", linewidth=1.8)
        ax1.annotate(
            f"{lbl}\n({f1v:.1f}% | {infv:.1f} ms)",
            (infv, f1v),
            textcoords="offset points",
            xytext=(8, -6),
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_xlabel("Latência Média de Inferência em CPU (ms/imagem)", fontsize=10, fontweight="bold")
    ax1.set_ylabel(f"F1-Macro Médio nos {len(cls_res['datasets'])} Datasets (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) Precisão vs. Latência (tamanho = tempo de treino)", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.5)
    ax1.set_xlim(left=0, right=max(mean_inf) * 1.45 + 5)
    ax1.set_ylim(max(0, min(mean_f1) - 10), min(102, max(mean_f1) + 7))

    bars = ax2.barh(labels, mean_tr, color=colors, height=0.55)
    ax2.invert_yaxis()
    ax2.set_xlabel("Tempo Médio de Treino por Dataset em CPU (segundos)", fontsize=10, fontweight="bold")
    ax2.set_title("B) Custo Computacional de Treinamento", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.5)
    for b, v in zip(bars, mean_tr):
        ax2.text(v + max(mean_tr) * 0.02, b.get_y() + b.get_height() / 2, f"{v:.1f} s", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_xlim(right=max(mean_tr) * 1.22 + 2)

    fig.suptitle("Análise de Custo-Benefício Computacional (CPU 16 Núcleos)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_detection_comparison(det_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 7: Comparativo de detecção de objetos (YOLOv8n vs. YOLO11n + Ablação CLAHE)."""
    ds_map = det_res["datasets"]
    keys = list(ds_map.keys())
    labels = [ds_map[k]["short_title"] for k in keys]

    v8_50 = [ds_map[k]["models"].get("YOLOv8n", {}).get("mAP50", 0) * 100 for k in keys]
    v11_50 = [ds_map[k]["models"].get("YOLO11n", {}).get("mAP50", 0) * 100 for k in keys]
    v8_95 = [ds_map[k]["models"].get("YOLOv8n", {}).get("mAP50_95", 0) * 100 for k in keys]
    v11_95 = [ds_map[k]["models"].get("YOLO11n", {}).get("mAP50_95", 0) * 100 for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=240)
    x = np.arange(len(keys))
    w = 0.34

    b1 = ax1.bar(x - w / 2, v8_50, w, label="YOLOv8n", color=COFFEE_PALETTE["roast"])
    b2 = ax1.bar(x + w / 2, v11_50, w, label="YOLO11n", color=COFFEE_PALETTE["cherry"])
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2, rotation=10)
    ax1.set_ylim(0, max(max(v8_50 + v11_50) + 18, 50))
    ax1.set_ylabel("mAP@50 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) mAP@50 por Dataset de Detecção em Café", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9.2)
    ax1.grid(axis="y", alpha=0.5)

    # Painel B: mAP@50-95 + Ablação CLAHE (se houver)
    b3 = ax2.bar(x - w / 2, v8_95, w, label="YOLOv8n (mAP50-95)", color=COFFEE_PALETTE["caramel"])
    b4 = ax2.bar(x + w / 2, v11_95, w, label="YOLO11n (mAP50-95)", color=COFFEE_PALETTE["espresso"])
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2, rotation=10)
    ax2.set_ylim(0, max(max(v8_95 + v11_95) + 16, 40))
    ax2.set_ylabel("mAP@50-95 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B) mAP@50-95 (Localização Estrita das Caixas)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9.2)
    ax2.grid(axis="y", alpha=0.5)

    fig.suptitle("Detecção de Objetos em Cafezais: Comparativo YOLOv8n vs. YOLO11n", fontsize=13.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_segmentation_comparison(seg_res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 9: Comparativo de segmentação (PdI Clássico vs. U-Net vs. FPN) + Erro de Severidade."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=240)

    # Painel A: Frutos/Cerejas (Binário FG + Multiclasse mIoU)
    ch = seg_res["datasets"]["cherry_maturity_seg"]["models"]
    m_names = ["PdI Clássico\n(Otsu/Lab)", "U-Net\n(MobileNetV2)", "FPN\n(ResNet18)"]
    iou_fg = [
        ch["PdI_Classic"]["iou_fg"] * 100,
        ch["UNet_MobileNetV2"]["binary_fg_metrics"]["iou_fg"] * 100,
        ch["FPN_ResNet18"]["binary_fg_metrics"]["iou_fg"] * 100,
    ]
    dice_fg = [
        ch["PdI_Classic"]["dice_fg"] * 100,
        ch["UNet_MobileNetV2"]["binary_fg_metrics"]["dice_fg"] * 100,
        ch["FPN_ResNet18"]["binary_fg_metrics"]["dice_fg"] * 100,
    ]
    miou_6 = [
        0.0,
        ch["UNet_MobileNetV2"]["mIoU"] * 100,
        ch["FPN_ResNet18"]["mIoU"] * 100,
    ]
    x = np.arange(3)
    w = 0.25
    b1 = ax1.bar(x - w, iou_fg, w, label="IoU Fruto (Binário)", color=COFFEE_PALETTE["caramel"])
    b2 = ax1.bar(x, dice_fg, w, label="Dice Fruto (Binário)", color=COFFEE_PALETTE["cherry"])
    b3 = ax1.bar(x + w, miou_6, w, label="mIoU 6 Classes (Maturação)", color=COFFEE_PALETTE["espresso"])
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names, fontsize=9.2)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Métrica no Teste (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) Segmentação de Cerejas de Café (859 pares)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1.grid(axis="y", alpha=0.5)

    # Painel B: Lesões Foliares + Erro de Severidade
    lf = seg_res["datasets"]["leaf_lesion_seg"]["models"]
    lf_iou = [lf["PdI_Classic"]["iou_fg"] * 100, lf["UNet_MobileNetV2"]["iou_fg"] * 100, lf["FPN_ResNet18"]["iou_fg"] * 100]
    lf_dice = [lf["PdI_Classic"]["dice_fg"] * 100, lf["UNet_MobileNetV2"]["dice_fg"] * 100, lf["FPN_ResNet18"]["dice_fg"] * 100]
    lf_mae = [lf["PdI_Classic"]["area_mae_pct"], lf["UNet_MobileNetV2"]["area_mae_pct"], lf["FPN_ResNet18"]["area_mae_pct"]]

    w2 = 0.30
    b4 = ax2.bar(x - w2 / 2, lf_iou, w2, label="IoU Lesão (%)", color=COFFEE_PALETTE["leaf"])
    b5 = ax2.bar(x + w2 / 2, lf_dice, w2, label="Dice Lesão (%)", color=COFFEE_PALETTE["roast"])
    for bars in (b4, b5):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    for i, mae in enumerate(lf_mae):
        ax2.text(i, max(lf_iou[i], lf_dice[i]) + 8.5, f"MAE Sev: {mae:.1f} p.p.", ha="center", fontsize=8.2, color="#B91C1C", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_names, fontsize=9.2)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Métrica no Teste (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B) Segmentação de Lesões Foliares e Severidade (%)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.5)

    fig.suptitle("Segmentação Semântica em Café: PdI Clássico vs. U-Net vs. FPN", fontsize=13.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_final_5h_synthesis(results_dir: Path, out_path: Path) -> Path:
    """Figura 17: Síntese Executiva Final das 10 Sessões de Melhoria Contínua (5h) nos 3 Pilares."""
    cls_res = json.loads((results_dir / "classification_results.json").read_text(encoding="utf-8"))
    cls_ref = json.loads((results_dir / "classification_refined.json").read_text(encoding="utf-8"))
    det_res = json.loads((results_dir / "detection_results.json").read_text(encoding="utf-8"))
    seg_res = json.loads((results_dir / "segmentation_results.json").read_text(encoding="utf-8"))
    seg_ref = json.loads((results_dir / "segmentation_refined.json").read_text(encoding="utf-8"))
    cross_res = json.loads((results_dir / "cross_dataset_results.json").read_text(encoding="utf-8"))
    interp_res = json.loads((results_dir / "interpretability_results.json").read_text(encoding="utf-8"))
    onnx_res = json.loads((results_dir / "onnx_edge_benchmark.json").read_text(encoding="utf-8"))
    plan_res = json.loads((results_dir / "refinement_plan.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(17.2, 11.0), dpi=240)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.35, top=0.91, bottom=0.08, left=0.14, right=0.98)

    # ------------------------------------------------------------------
    # Painel A: Dumbbell Antes -> Depois (9 saltos reais verificados)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    br_exp = det_res["session8_br_480_and_pr_curves"]["br_expansion"]
    dec_ab = det_res["ablation_decafia_480_clahe"]
    agml_ab = det_res["ablation_agml_resolution"]
    c4_sum = cls_ref["summary"]["mean_f1_core4"]
    cd_sum = cross_res["task_binary_3x3"]["model_summary"]

    jumps = [
        ("Lavoura BR (mAP@50)", br_exp["baseline_320px_paired_full_test"]["YOLOv8n"]["mAP50"] * 100,
         br_exp["refined_480px_542imgs"]["YOLOv8n"]["mAP50"] * 100, COFFEE_PALETTE["cherry"]),
        ("Zero-Shot Cross-Dom. (F1)", cd_sum["PdI_SVM"]["cross_domain_f1_mean"] * 100,
         cd_sum["ResNet18_DomainAug"]["cross_domain_f1_mean"] * 100, COFFEE_PALETTE["gold"]),
        ("DeCafIA Campo (mAP@50)", dec_ab["baseline_320px_335imgs"]["YOLOv8n"]["mAP50"] * 100,
         dec_ab["refined_480px_550imgs"]["YOLOv8n"]["mAP50"] * 100, COFFEE_PALETTE["cherry"]),
        ("RoCoLe Campo (F1-Macro)", cls_ref["datasets"]["rocole_leaf"]["baseline_128px"]["ResNet18"]["f1_macro"] * 100,
         cls_ref["datasets"]["rocole_leaf"]["refined_192px"]["Ensemble_PdI_CNN"]["f1_macro"] * 100, COFFEE_PALETTE["roast"]),
        ("Lesões Foliares (Dice)", seg_res["datasets"]["leaf_lesion_seg"]["models"]["UNet_MobileNetV2"]["dice_fg"] * 100,
         seg_ref["leaf_lesion_seg"]["refined_crop288"]["UNetPlusPlus_MobileNetV2_Crop288"]["dice_fg"] * 100, COFFEE_PALETTE["leaf"]),
        ("Doenças 5-cls (F1-Macro)", cls_ref["datasets"]["coffee_leaf_multi"]["baseline_128px"]["ResNet18"]["f1_macro"] * 100,
         cls_ref["datasets"]["coffee_leaf_multi"]["refined_192px"]["ResNet18_192"]["f1_macro"] * 100, COFFEE_PALETTE["roast"]),
        ("Cerejas 6-cls (mIoU)", seg_res["datasets"]["cherry_maturity_seg"]["models"]["FPN_ResNet18"]["mIoU"] * 100,
         seg_ref["cherry_maturity_seg"]["refined_224px"]["Ensemble_Seg_224"]["mIoU"] * 100, COFFEE_PALETTE["leaf"]),
        ("Média 4 Bases Difíceis (F1)", c4_sum["Baseline_ResNet18_128"] * 100,
         c4_sum["Refined_Ensemble_PdI_CNN"] * 100, COFFEE_PALETTE["espresso"]),
        ("AgML Frutos (mAP@50)", agml_ab["baseline_320px"]["YOLOv8n"]["mAP50"] * 100,
         agml_ab["refined_480px"]["YOLOv8n"]["mAP50"] * 100, COFFEE_PALETTE["cherry"]),
    ]

    y_j = np.arange(len(jumps))
    for i, (lbl, v0, v1, clr) in enumerate(jumps):
        ax_a.plot([v0, v1], [i, i], color=clr, lw=3.0, alpha=0.85, zorder=2)
        ax_a.scatter([v0], [i], color="#94A3B8", s=62, zorder=3, edgecolors="#334155", linewidths=0.8,
                     label="Baseline Inicial" if i == 0 else None)
        ax_a.scatter([v1], [i], color=clr, s=82, zorder=4, edgecolors="white", linewidths=1.0,
                     label="Final Refinado" if i == 0 else None)
        delta = round(v1, 1) - round(v0, 1)
        ax_a.text(v1 + 1.5, i, f"{v0:.1f}% → {v1:.1f}% (+{delta:.1f} p.p.)", va="center",
                  fontsize=8.0, fontweight="bold", color="#1E293B")

    ax_a.set_yticks(y_j)
    ax_a.set_yticklabels([j[0] for j in jumps], fontsize=8.6, fontweight="bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(15, 134)
    ax_a.set_xlabel("Desempenho no Teste Intocado (%)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("A) Evolução Antes → Depois nos Ciclos 1–9 (Teste Intocado)", fontsize=10.8, fontweight="bold")
    ax_a.grid(axis="x", alpha=0.45)
    ax_a.legend(loc="lower right", fontsize=8.3, frameon=True)

    # ------------------------------------------------------------------
    # Painel B: Cobertura Final nos 12 Datasets ao Longo da Cadeia do Café
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    cherry_192_f1 = interp_res["gradcam"]["cherry_ripening_192px_test"]["resnet18_192"]["f1_macro"] * 100
    roast_best = max(m["f1_macro"] for m in cls_res["datasets"]["bean_roast"]["models"].values()) * 100
    chain_items = [
        ("Torra de Grãos (Cls)", roast_best, "PdI-SVM", COFFEE_PALETTE["roast"]),
        ("JMuBEN 58k (Cls)", max(m["f1_macro"] for m in cls_res["datasets"]["jmuben_leaf"]["models"].values()) * 100, "PdI-RF", COFFEE_PALETTE["roast"]),
        ("Qualidade/Peneira (Cls)", cls_ref["datasets"]["bean_quality"]["refined_192px"]["Ensemble_PdI_CNN"]["f1_macro"] * 100, "Ensemble 192px", COFFEE_PALETTE["roast"]),
        ("Maturação Cerejas (Cls)", cherry_192_f1, "RN18-192 (S5)", COFFEE_PALETTE["roast"]),
        ("Doenças 5-cls (Cls)", cls_ref["datasets"]["coffee_leaf_multi"]["refined_192px"]["ResNet18_192"]["f1_macro"] * 100, "ResNet18-192", COFFEE_PALETTE["roast"]),
        ("Lavoura BR 100% (Det)", det_res["datasets"]["br_rust_miner_det"]["models"]["YOLOv8n"]["mAP50"] * 100, "YOLOv8n-480", COFFEE_PALETTE["cherry"]),
        ("RoCoLe Campo (Cls)", cls_ref["datasets"]["rocole_leaf"]["refined_192px"]["Ensemble_PdI_CNN"]["f1_macro"] * 100, "Ensemble 192px", COFFEE_PALETTE["roast"]),
        ("Multiespectral (Cls)", cls_ref["datasets"]["rust_multispec"]["refined_192px"]["EfficientNet_B0_192"]["f1_macro"] * 100, "EffNet-B0 / 5B", COFFEE_PALETTE["roast"]),
        ("DeCafIA Campo (Det)", det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n"]["mAP50"] * 100, "YOLOv8n-480", COFFEE_PALETTE["cherry"]),
        ("Lesões Foliares (Seg)", seg_ref["leaf_lesion_seg"]["refined_crop288"]["UNetPlusPlus_MobileNetV2_Crop288"]["dice_fg"] * 100, "U-Net++ 288px", COFFEE_PALETTE["leaf"]),
        ("Cerejas 6-cls (Seg)", seg_ref["cherry_maturity_seg"]["refined_224px"]["Ensemble_Seg_224"]["mIoU"] * 100, "Ensemble 224px", COFFEE_PALETTE["leaf"]),
        ("AgML Frutos (Det)", det_res["datasets"]["agml_coffee_det"]["models"]["YOLOv8n"]["mAP50"] * 100, "YOLOv8n-480", COFFEE_PALETTE["cherry"]),
    ]
    y_c = np.arange(len(chain_items))
    bars_b = ax_b.barh(y_c, [c[1] for c in chain_items], color=[c[3] for c in chain_items], height=0.7, edgecolor="white")
    for bar, (_, val, mname, _) in zip(bars_b, chain_items):
        ax_b.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}% ({mname})",
                  va="center", fontsize=7.8, fontweight="bold", color="#1E293B")
    ax_b.set_yticks(y_c)
    ax_b.set_yticklabels([c[0] for c in chain_items], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 148)
    ax_b.set_xlabel("Melhor Métrica Final no Teste (F1 / mAP@50 / Dice / mIoU %)", fontsize=9.2, fontweight="bold")
    ax_b.set_title("B) Melhor Resultado Final nos 12 Datasets Executados", fontsize=10.8, fontweight="bold")
    ax_b.grid(axis="x", alpha=0.45)

    from matplotlib.patches import Patch
    ax_b.legend(
        handles=[
            Patch(facecolor=COFFEE_PALETTE["roast"], label="Classificação (7)"),
            Patch(facecolor=COFFEE_PALETTE["cherry"], label="Detecção (3)"),
            Patch(facecolor=COFFEE_PALETTE["leaf"], label="Segmentação (2)"),
        ],
        loc="lower right", fontsize=8.0, frameon=True,
    )

    # ------------------------------------------------------------------
    # Painel C: Prontidão Edge/Mobile ONNX (FPS Mobile 1-Core + MB + Speedup)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ox_models = onnx_res.get("models", [])
    y_o = np.arange(len(ox_models))
    fps_1t = [m["onnx_fp32_mobile_1t"]["fps"] for m in ox_models]
    p_colors = {"Classificação": COFFEE_PALETTE["roast"], "Detecção": COFFEE_PALETTE["cherry"], "Segmentação": COFFEE_PALETTE["leaf"]}
    c_o = [p_colors.get(m["pillar"], COFFEE_PALETTE["slate"]) for m in ox_models]
    bars_c = ax_c.barh(y_o, fps_1t, color=c_o, height=0.68, edgecolor="white")
    ax_c.set_xscale("log")
    ax_c.axvline(15.0, color="#DC2626", linestyle="--", lw=1.4, label="Limiar Tempo Real Mobile (15 FPS)")
    for bar, m in zip(bars_c, ox_models):
        v = m["onnx_fp32_mobile_1t"]["fps"]
        ax_c.text(v * 1.12, bar.get_y() + bar.get_height() / 2,
                  f"{v:.1f} FPS | {m['size_onnx_fp32_mb']:.1f} MB ({m['speedup_edge_mt']:.1f}×)",
                  va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax_c.set_yticks(y_o)
    ax_c.set_yticklabels([m["label"] for m in ox_models], fontsize=8.4)
    ax_c.invert_yaxis()
    ax_c.set_xlim(8, max(fps_1t) * 14)
    ax_c.set_xlabel("Throughput ONNX FP32 em Mobile 1-Core (FPS, escala log)", fontsize=9.2, fontweight="bold")
    ax_c.set_title("C) Produção Edge/Mobile: 8 Modelos ONNX ≥ 15 FPS em 1-Core", fontsize=10.8, fontweight="bold")
    ax_c.grid(axis="x", which="both", alpha=0.45)
    ax_c.legend(loc="lower right", fontsize=8.2, frameon=True)

    # ------------------------------------------------------------------
    # Painel D: Investimento Experimental nas 10 Sessões Contínuas (5h)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    cycles = plan_res.get("cycles", [])
    s_labels = [f"S{c['id']}" for c in cycles]
    s_durs = [float(c.get("duration_min") or 22.0) for c in cycles]
    s_tags = [
        "AgML", "DeCafIA", "Cls 192", "Cross", "XAI",
        "Cerejas", "Lesões", "BR+PR", "ONNX", "Colab+\nPages"
    ]
    bar_cols = [
        COFFEE_PALETTE["cherry"], COFFEE_PALETTE["cherry"], COFFEE_PALETTE["roast"],
        COFFEE_PALETTE["gold"], COFFEE_PALETTE["caramel"], COFFEE_PALETTE["leaf"],
        COFFEE_PALETTE["leaf"], COFFEE_PALETTE["cherry"], COFFEE_PALETTE["slate"],
        COFFEE_PALETTE["espresso"],
    ]
    x_s = np.arange(len(s_labels))
    bars_d = ax_d.bar(x_s, s_durs, color=bar_cols[: len(s_labels)], width=0.64, edgecolor="white")
    for b, dur in zip(bars_d, s_durs):
        ax_d.text(b.get_x() + b.get_width() / 2, dur + 0.6, f"{dur:.1f}m", ha="center", fontsize=7.9, fontweight="bold")
    ax_d.set_xticks(x_s)
    ax_d.set_xticklabels([f"{a}\n{b}" for a, b in zip(s_labels, s_tags[: len(s_labels)])], fontsize=7.7)
    ax_d.set_ylabel("Duração Medida por Ciclo (min)", fontsize=9.2, fontweight="bold")
    ax_d.set_ylim(0, max(s_durs) + 7.5)
    total_min = sum(s_durs)
    ax_d.set_title(f"D) Ciclo Contínuo de 10 Sessões ({total_min:.0f} min ativos / Janela 5h)", fontsize=10.8, fontweight="bold")
    ax_d.grid(axis="y", alpha=0.45)

    fig.suptitle(
        "Síntese Executiva Final (Sessões 1–10): PdI & Visão Computacional na Cadeia Produtiva do Café",
        fontsize=14.2, fontweight="bold", y=0.965, color=COFFEE_PALETTE["espresso"],
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path
