"""Orquestrador ponta a ponta do projeto de Processamento de Imagens (PdI) para Café.

Uso:
    python -m src.run_all --stage all
    python -m src.run_all --stage classification
    python -m src.run_all --stage detection
    python -m src.run_all --stage segmentation
    python -m src.run_all --stage visualize
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from config import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from src.catalog import save_catalog
from src.data_loader import (
    load_classification_dataset,
    load_detection_dataset,
    load_segmentation_dataset,
)
from src.train_classification import (
    run_multispectral_ablation,
    run_pdi_classical_models,
    save_classification_results,
    train_and_eval_cnn,
)
from src.train_detection import (
    prepare_yolo_dataset,
    render_detection_showcase,
    save_detection_results,
    train_eval_yolo,
)
from src.train_segmentation import (
    eval_pdi_seg_baseline,
    render_segmentation_showcase,
    save_segmentation_results,
    train_eval_seg_model,
)
from src.visualize import (
    plot_classification_ablations,
    plot_classification_comparison,
    plot_classification_latency_tradeoff,
    plot_confusion_matrices_grid,
    plot_dataset_ecosystem,
    plot_detection_comparison,
    plot_final_5h_synthesis,
    plot_pdi_pipeline_demo,
    plot_segmentation_comparison,
)

CLASSIFICATION_KEYS = [
    "rust_multispec",
    "bean_roast",
    "bean_quality",
    "rocole_leaf",
    "cherry_ripening",
    "coffee_leaf_multi",
    "jmuben_leaf",
]

DETECTION_KEYS = [
    "decafia_leaf_det",
    "agml_coffee_det",
    "br_rust_miner_det",
]

SEGMENTATION_KEYS = [
    "cherry_maturity_seg",
    "leaf_lesion_seg",
]


def run_classification_stage(force: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("PILAR 1: CLASSIFICAÇÃO DE IMAGENS DE CAFÉ (8 DATASETS DO HUGGING FACE)")
    print("=" * 72, flush=True)

    res_path = RESULTS_DIR / "classification_results.json"
    if not force and res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
        results.setdefault("datasets", {})
        results.setdefault("ablations", {"multispectral_rust": {}, "clahe_preprocessing": {}})
        print(f">>> Retomando classificação ({len(results['datasets'])} datasets já concluídos).", flush=True)
    else:
        results: Dict[str, Any] = {
            "datasets": {},
            "ablations": {
                "multispectral_rust": {},
                "clahe_preprocessing": {},
            },
        }

    for key in CLASSIFICATION_KEYS:
        if not force and key in results["datasets"]:
            print(f"\n>>> Pulando [{key}] (já concluído e salvo).", flush=True)
            continue
        t_ds = time.perf_counter()
        print(f"\n>>> Carregando dataset [{key}]...", flush=True)
        try:
            bundle = load_classification_dataset(key)
        except Exception as exc:
            print(f"    [AVISO] Falha ao carregar {key}: {exc}", flush=True)
            continue

        tr_imgs, tr_y = bundle["train"]
        va_imgs, va_y = bundle["val"]
        te_imgs, te_y = bundle["test"]
        cnames = bundle["class_names"]
        print(
            f"    {bundle['short_title']} ({bundle['hf_id']}): "
            f"total_HF={bundle['total_hf']} | uso={len(tr_imgs)}/{len(va_imgs)}/{len(te_imgs)} | "
            f"classes({len(cnames)})={cnames}",
            flush=True,
        )

        # Guarda imagem exemplo real de folha/fruto para figura didática de PdI
        if key == "cherry_ripening" and tr_imgs:
            cv2.imwrite(str(DATA_DIR / "sample_cherry.jpg"), cv2.cvtColor(tr_imgs[0], cv2.COLOR_RGB2BGR))

        # 1. Modelos clássicos de PdI (RF + SVM)
        pdi_out = run_pdi_classical_models(tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames, use_clahe=False)
        x_tr_rgb, y_tr_rgb, x_te_rgb, y_te_rgb = pdi_out.pop("_cache")
        print(
            f"    [PdI-RF ] Acc={pdi_out['PdI_RandomForest']['accuracy']:.4f} "
            f"F1={pdi_out['PdI_RandomForest']['f1_macro']:.4f} ({pdi_out['PdI_RandomForest']['train_time_s']}s)",
            flush=True,
        )
        print(
            f"    [PdI-SVM] Acc={pdi_out['PdI_SVM_RBF']['accuracy']:.4f} "
            f"F1={pdi_out['PdI_SVM_RBF']['f1_macro']:.4f} ({pdi_out['PdI_SVM_RBF']['train_time_s']}s)",
            flush=True,
        )

        # 2. Deep Learning: MobileNetV3-Small
        mn_out = train_and_eval_cnn("mobilenet_v3_small", tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames)
        mn_out.pop("predictions", None)
        print(
            f"    [MobileNetV3] Acc={mn_out['accuracy']:.4f} F1={mn_out['f1_macro']:.4f} "
            f"({mn_out['train_time_s']}s | {mn_out['infer_ms_per_img']} ms/img)",
            flush=True,
        )

        # 3. Deep Learning: ResNet18
        rn_out = train_and_eval_cnn("resnet18", tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames)
        rn_out.pop("predictions", None)
        print(
            f"    [ResNet18   ] Acc={rn_out['accuracy']:.4f} F1={rn_out['f1_macro']:.4f} "
            f"({rn_out['train_time_s']}s | {rn_out['infer_ms_per_img']} ms/img)",
            flush=True,
        )

        results["datasets"][key] = {
            "hf_id": bundle["hf_id"],
            "short_title": bundle["short_title"],
            "stage": bundle["stage"],
            "total_hf": bundle["total_hf"],
            "n_train": len(tr_imgs),
            "n_val": len(va_imgs),
            "n_test": len(te_imgs),
            "class_names": cnames,
            "class_distribution_test": {cnames[int(k)]: int(v) for k, v in Counter(te_y.tolist()).items()},
            "pdi_feature_dim": pdi_out["feature_dim"],
            "models": {
                "PdI_RandomForest": pdi_out["PdI_RandomForest"],
                "PdI_SVM_RBF": pdi_out["PdI_SVM_RBF"],
                "MobileNetV3_Small": mn_out,
                "ResNet18": rn_out,
            },
            "elapsed_total_s": round(time.perf_counter() - t_ds, 1),
        }

        # Ablação 1: Multiespectral vs. RGB na ferrugem
        if key == "rust_multispec" and bundle.get("extra"):
            ms_abl = run_multispectral_ablation(
                x_tr_rgb, y_tr_rgb, x_te_rgb, y_te_rgb,
                bundle["extra"]["ms_train"], bundle["extra"]["ms_test"], cnames,
            )
            results["ablations"]["multispectral_rust"] = ms_abl
            print("    [Ablação Multiespectral]", {k: v["f1_macro"] for k, v in ms_abl.items()}, flush=True)

        # Ablação 2: Pré-processamento CLAHE (CIELAB) em Doenças Foliares e Torra
        if key in ("coffee_leaf_multi", "bean_roast"):
            pdi_cl = run_pdi_classical_models(tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames, use_clahe=True)
            pdi_cl.pop("_cache", None)
            mn_cl = train_and_eval_cnn("mobilenet_v3_small", tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames, use_clahe=True)
            mn_cl.pop("predictions", None)
            results["ablations"]["clahe_preprocessing"][f"{key}_pdi_svm"] = {
                "label": f"{bundle['short_title']}\n(PdI-SVM)",
                "raw_f1": pdi_out["PdI_SVM_RBF"]["f1_macro"],
                "clahe_f1": pdi_cl["PdI_SVM_RBF"]["f1_macro"],
                "raw_acc": pdi_out["PdI_SVM_RBF"]["accuracy"],
                "clahe_acc": pdi_cl["PdI_SVM_RBF"]["accuracy"],
            }
            results["ablations"]["clahe_preprocessing"][f"{key}_mobilenet"] = {
                "label": f"{bundle['short_title']}\n(MobileNetV3)",
                "raw_f1": mn_out["f1_macro"],
                "clahe_f1": mn_cl["f1_macro"],
                "raw_acc": mn_out["accuracy"],
                "clahe_acc": mn_cl["accuracy"],
            }
            print(
                f"    [Ablação CLAHE {key}] PdI-SVM: {pdi_out['PdI_SVM_RBF']['f1_macro']:.4f} -> {pdi_cl['PdI_SVM_RBF']['f1_macro']:.4f} | "
                f"MobileNetV3: {mn_out['f1_macro']:.4f} -> {mn_cl['f1_macro']:.4f}",
                flush=True,
            )

        # Salva progresso incremental após cada dataset
        save_classification_results(results)

    print("\n>>> Etapa de Classificação concluída e salva em results/classification_results.json", flush=True)
    return results


def run_detection_stage(force: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("PILAR 2: DETECÇÃO DE OBJETOS EM CAFÉ (3 DATASETS — YOLOv8n vs. YOLO11n)")
    print("=" * 72, flush=True)

    res_path = RESULTS_DIR / "detection_results.json"
    if not force and res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
        results.setdefault("datasets", {})
        results.setdefault("ablation_clahe_decafia", {})
        print(f">>> Retomando detecção ({len(results['datasets'])} datasets já concluídos).", flush=True)
    else:
        results: Dict[str, Any] = {"datasets": {}, "ablation_clahe_decafia": {}}

    for key in DETECTION_KEYS:
        if not force and key in results["datasets"]:
            print(f"\n>>> Pulando [{key}] (já concluído e salvo).", flush=True)
            continue
        print(f"\n>>> Carregando dataset de detecção [{key}]...", flush=True)
        bundle = load_detection_dataset(key)
        cnames = bundle["class_names"]
        samples = bundle["samples"]
        sp_counts = Counter(s["split"] for s in samples)
        n_boxes = sum(len(s["bboxes"]) for s in samples)
        print(
            f"    {bundle['short_title']} ({bundle['hf_id']}): "
            f"uso={len(samples)} imgs ({dict(sp_counts)}), {n_boxes} caixas, classes={cnames}",
            flush=True,
        )

        yaml_path = prepare_yolo_dataset(key, samples, cnames, use_clahe=False)

        v8 = train_eval_yolo(key, yaml_path, "yolov8n.pt", f"{key}_yolov8n", cnames)
        print(
            f"    [YOLOv8n] mAP50={v8['mAP50']:.4f} mAP50-95={v8['mAP50_95']:.4f} "
            f"P={v8['precision']:.4f} R={v8['recall']:.4f} ({v8['train_time_s']}s | {v8['infer_ms_per_img']} ms/img)",
            flush=True,
        )

        v11 = train_eval_yolo(key, yaml_path, "yolo11n.pt", f"{key}_yolo11n", cnames)
        print(
            f"    [YOLO11n] mAP50={v11['mAP50']:.4f} mAP50-95={v11['mAP50_95']:.4f} "
            f"P={v11['precision']:.4f} R={v11['recall']:.4f} ({v11['train_time_s']}s | {v11['infer_ms_per_img']} ms/img)",
            flush=True,
        )

        # Renderiza mosaico visual do melhor modelo entre v8 e v11
        best_model = v11 if v11["mAP50"] >= v8["mAP50"] else v8
        fig_out = FIGURES_DIR / f"fig08_deteccao_{key}.png"
        render_detection_showcase(
            key,
            f"Detecção Real: {bundle['short_title']} ({best_model['model'].upper()} | mAP@50: {best_model['mAP50']*100:.1f}%)",
            yaml_path,
            best_model["best_weights"],
            cnames,
            fig_out,
        )

        results["datasets"][key] = {
            "hf_id": bundle["hf_id"],
            "short_title": bundle["short_title"],
            "total_hf": bundle["total_hf"],
            "n_used": len(samples),
            "splits": dict(sp_counts),
            "total_boxes": n_boxes,
            "class_names": cnames,
            "data_cleaning_note": bundle.get("data_cleaning_note", ""),
            "models": {
                "YOLOv8n": v8,
                "YOLO11n": v11,
            },
            "showcase_figure": str(fig_out.name),
        }

        # Ablação de pré-processamento PdI (CLAHE) no DeCafIA
        if key == "decafia_leaf_det":
            yaml_clahe = prepare_yolo_dataset(key, samples, cnames, use_clahe=True)
            v8_cl = train_eval_yolo(key, yaml_clahe, "yolov8n.pt", f"{key}_yolov8n_clahe", cnames)
            print(
                f"    [Ablação CLAHE DeCafIA YOLOv8n] mAP50: {v8['mAP50']:.4f} -> {v8_cl['mAP50']:.4f}",
                flush=True,
            )
            results["ablation_clahe_decafia"] = {
                "raw_yolov8n": {"mAP50": v8["mAP50"], "mAP50_95": v8["mAP50_95"], "precision": v8["precision"], "recall": v8["recall"]},
                "clahe_yolov8n": {"mAP50": v8_cl["mAP50"], "mAP50_95": v8_cl["mAP50_95"], "precision": v8_cl["precision"], "recall": v8_cl["recall"]},
            }

        save_detection_results(results)

    print("\n>>> Etapa de Detecção concluída e salva em results/detection_results.json", flush=True)
    return results


def run_segmentation_stage(force: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("PILAR 3: SEGMENTAÇÃO SEMÂNTICA EM CAFÉ (2 DATASETS — PdI vs. U-Net vs. FPN)")
    print("=" * 72, flush=True)

    res_path = RESULTS_DIR / "segmentation_results.json"
    if not force and res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
        results.setdefault("datasets", {})
        print(f">>> Retomando segmentação ({len(results['datasets'])} datasets já concluídos).", flush=True)
    else:
        results: Dict[str, Any] = {"datasets": {}}

    for key in SEGMENTATION_KEYS:
        if not force and key in results["datasets"]:
            print(f"\n>>> Pulando [{key}] (já concluído e salvo).", flush=True)
            continue
        print(f"\n>>> Carregando dataset de segmentação [{key}]...", flush=True)
        bundle = load_segmentation_dataset(key)
        tr_i, tr_m = bundle["train"]
        va_i, va_m = bundle["val"]
        te_i, te_m = bundle["test"]
        cnames = bundle["class_names"]
        print(
            f"    {bundle['short_title']} ({bundle['hf_id']}): "
            f"train={len(tr_i)}, val={len(va_i)}, test={len(te_i)}, classes={cnames}",
            flush=True,
        )

        # Guarda imagem exemplo real de folha com lesão para a figura didática de PdI
        if key == "leaf_lesion_seg":
            ranked = sorted(range(len(te_m)), key=lambda i: -float((te_m[i] > 0).mean()))
            if ranked:
                cv2.imwrite(str(DATA_DIR / "sample_leaf_lesion.jpg"), cv2.cvtColor(te_i[ranked[0]], cv2.COLOR_RGB2BGR))

        ds_type = "leaf_lesion" if key == "leaf_lesion_seg" else "cherry"
        pdi_m, pdi_preds = eval_pdi_seg_baseline(ds_type, te_i, te_m)
        print(
            f"    [PdI Clássico] IoU_fg={pdi_m['iou_fg']:.4f} Dice_fg={pdi_m['dice_fg']:.4f} "
            f"MAE_area={pdi_m['area_mae_pct']}% ({pdi_m['infer_ms_per_img']} ms/img)",
            flush=True,
        )

        unet_m, unet_preds = train_eval_seg_model("unet_mobilenetv2", tr_i, tr_m, va_i, va_m, te_i, te_m, cnames)
        print(
            f"    [U-Net-MNv2  ] metrics={ {k: v for k, v in unet_m.items() if k not in ('history', 'per_class_iou', 'per_class_dice')} }",
            flush=True,
        )

        fpn_m, fpn_preds = train_eval_seg_model("fpn_resnet18", tr_i, tr_m, va_i, va_m, te_i, te_m, cnames)
        print(
            f"    [FPN-ResNet18] metrics={ {k: v for k, v in fpn_m.items() if k not in ('history', 'per_class_iou', 'per_class_dice')} }",
            flush=True,
        )

        fig_name = "fig10_segmentacao_cerejas_visuais.png" if key == "cherry_maturity_seg" else "fig11_segmentacao_lesoes_visuais.png"
        render_segmentation_showcase(
            f"Segmentação Semântica Real: {bundle['short_title']}",
            te_i,
            te_m,
            pdi_preds,
            unet_preds,
            fpn_preds,
            FIGURES_DIR / fig_name,
            multiclass=(len(cnames) > 2),
            n_samples=4,
        )

        results["datasets"][key] = {
            "hf_id": bundle["hf_id"],
            "short_title": bundle["short_title"],
            "total_hf": bundle["total_hf"],
            "n_train": len(tr_i),
            "n_val": len(va_i),
            "n_test": len(te_i),
            "class_names": cnames,
            "split_note": bundle.get("split_note", "Splits oficiais do Hugging Face."),
            "models": {
                "PdI_Classic": pdi_m,
                "UNet_MobileNetV2": unet_m,
                "FPN_ResNet18": fpn_m,
            },
            "showcase_figure": fig_name,
        }
        save_segmentation_results(results)

    print("\n>>> Etapa de Segmentação concluída e salva em results/segmentation_results.json", flush=True)
    return results


def run_visualize_stage() -> None:
    print("\n>>> Gerando figuras consolidadas em results/figures/ ...", flush=True)
    cat_path = save_catalog()
    cat_json = json.loads(cat_path.read_text(encoding="utf-8"))
    plot_dataset_ecosystem(cat_json, FIGURES_DIR / "fig01_ecossistema_datasets_cafe.png")

    leaf_p = DATA_DIR / "sample_leaf_lesion.jpg"
    cherry_p = DATA_DIR / "sample_cherry.jpg"
    if leaf_p.exists() and cherry_p.exists():
        leaf_rgb = cv2.cvtColor(cv2.imread(str(leaf_p)), cv2.COLOR_BGR2RGB)
        cherry_rgb = cv2.cvtColor(cv2.imread(str(cherry_p)), cv2.COLOR_BGR2RGB)
        plot_pdi_pipeline_demo(leaf_rgb, cherry_rgb, FIGURES_DIR / "fig02_pipeline_pdi_visual.png")

    cls_p = RESULTS_DIR / "classification_results.json"
    if cls_p.exists():
        cls_res = json.loads(cls_p.read_text(encoding="utf-8"))
        plot_classification_comparison(cls_res, FIGURES_DIR / "fig03_classificacao_comparativo_geral.png")
        plot_classification_ablations(cls_res, FIGURES_DIR / "fig04_classificacao_ablacoes_pdi.png")
        plot_confusion_matrices_grid(cls_res, FIGURES_DIR / "fig05_matrizes_confusao_classificacao.png")
        plot_classification_latency_tradeoff(cls_res, FIGURES_DIR / "fig06_classificacao_tradeoff_latencia.png")

    det_p = RESULTS_DIR / "detection_results.json"
    if det_p.exists():
        det_res = json.loads(det_p.read_text(encoding="utf-8"))
        plot_detection_comparison(det_res, FIGURES_DIR / "fig07_deteccao_comparativo_yolo.png")

    seg_p = RESULTS_DIR / "segmentation_results.json"
    if seg_p.exists():
        seg_res = json.loads(seg_p.read_text(encoding="utf-8"))
        plot_segmentation_comparison(seg_res, FIGURES_DIR / "fig09_segmentacao_comparativo.png")

    required_s10 = [
        RESULTS_DIR / "classification_refined.json",
        RESULTS_DIR / "segmentation_refined.json",
        RESULTS_DIR / "cross_dataset_results.json",
        RESULTS_DIR / "onnx_edge_benchmark.json",
        RESULTS_DIR / "refinement_plan.json",
    ]
    if all(p.exists() for p in required_s10):
        plot_final_5h_synthesis(RESULTS_DIR, FIGURES_DIR / "fig17_evolucao_5h_sintese_final.png")

    print(">>> Figuras geradas com sucesso!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline completo de PdI e Visão Computacional para Café.")
    parser.add_argument(
        "--stage",
        choices=["catalog", "classification", "detection", "segmentation", "visualize", "all"],
        default="all",
    )
    args = parser.parse_args()

    save_catalog()
    if args.stage in ("classification", "all"):
        run_classification_stage()
    if args.stage in ("detection", "all"):
        run_detection_stage()
    if args.stage in ("segmentation", "all"):
        run_segmentation_stage()
    if args.stage in ("visualize", "all"):
        run_visualize_stage()


if __name__ == "__main__":
    main()
