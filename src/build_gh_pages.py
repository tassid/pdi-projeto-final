"""Gera a GitHub Page interativa (docs/index.html) exibindo todos os resultados finais do projeto.

Deve ser executado na Sessão 10 (etapa final das 5h) para publicar em:
https://tassid.github.io/pdi-projeto-final/
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from config import BASE_DIR, FIGURES_DIR, RESULTS_DIR

DOCS_DIR = BASE_DIR / "docs"
DOCS_FIGS = DOCS_DIR / "figures"


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def build_gh_pages() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIGS.mkdir(parents=True, exist_ok=True)

    cat = json.loads((RESULTS_DIR / "catalog_datasets.json").read_text(encoding="utf-8"))
    cls_res = json.loads((RESULTS_DIR / "classification_results.json").read_text(encoding="utf-8"))
    det_res = json.loads((RESULTS_DIR / "detection_results.json").read_text(encoding="utf-8"))
    seg_res = json.loads((RESULTS_DIR / "segmentation_results.json").read_text(encoding="utf-8"))

    # Copia todas as figuras geradas para docs/figures/ para servirem via GitHub Pages
    fig_files = sorted(FIGURES_DIR.glob("*.png"))
    for fp in fig_files:
        shutil.copy2(fp, DOCS_FIGS / fp.name)

    cls_ds = cls_res["datasets"]
    det_ds = det_res["datasets"]
    seg_ds = seg_res["datasets"]
    n_exec = len(cls_ds) + len(det_ds) + len(seg_ds)

    mean_cls = {
        m: float(np.mean([d["models"][m]["f1_macro"] for d in cls_ds.values() if m in d["models"]]))
        for m in ("PdI_RandomForest", "PdI_SVM_RBF", "MobileNetV3_Small", "ResNet18")
    }
    best_det = max(
        (max(d["models"]["YOLOv8n"]["mAP50"], d["models"]["YOLO11n"]["mAP50"]) for d in det_ds.values()),
        default=0.0,
    )
    ch_seg = seg_ds["cherry_maturity_seg"]["models"]
    lf_seg = seg_ds["leaf_lesion_seg"]["models"]

    # Linhas HTML das tabelas
    cls_rows_html = []
    for k, d in cls_ds.items():
        m = d["models"]
        cls_rows_html.append(
            f"<tr><td><strong>{d['short_title']}</strong><br><small>{d['hf_id']}</small></td>"
            f"<td>{len(d['class_names'])}</td>"
            f"<td>{_fmt_pct(m['PdI_RandomForest']['f1_macro'])}</td>"
            f"<td>{_fmt_pct(m['PdI_SVM_RBF']['f1_macro'])}</td>"
            f"<td>{_fmt_pct(m['MobileNetV3_Small']['f1_macro'])}</td>"
            f"<td>{_fmt_pct(m['ResNet18']['f1_macro'])}</td></tr>"
        )
    cls_rows_html.append(
        f"<tr class='summary-row'><td><strong>Média Geral ({len(cls_ds)} datasets)</strong></td><td>—</td>"
        f"<td><strong>{_fmt_pct(mean_cls['PdI_RandomForest'])}</strong></td>"
        f"<td><strong>{_fmt_pct(mean_cls['PdI_SVM_RBF'])}</strong></td>"
        f"<td><strong>{_fmt_pct(mean_cls['MobileNetV3_Small'])}</strong></td>"
        f"<td><strong>{_fmt_pct(mean_cls['ResNet18'])}</strong></td></tr>"
    )

    cls_ref_p = RESULTS_DIR / "classification_refined.json"
    cls_ref_block = ""
    if cls_ref_p.exists():
        cls_ref = json.loads(cls_ref_p.read_text(encoding="utf-8"))
        ref_rows_html = []
        for k, entry in cls_ref.get("datasets", {}).items():
            b = entry["baseline_128px"]
            r = entry["refined_192px"]
            best_r = max(
                r["ResNet18_192"]["f1_macro"],
                r["EfficientNet_B0_192"]["f1_macro"],
                r["Ensemble_PdI_CNN"]["f1_macro"],
            )
            delta_pp = (best_r - b["ResNet18"]["f1_macro"]) * 100.0
            ref_rows_html.append(
                f"<tr><td><strong>{entry['short_title']}</strong></td>"
                f"<td>{_fmt_pct(b['PdI_SVM_RBF']['f1_macro'])}</td>"
                f"<td>{_fmt_pct(b['ResNet18']['f1_macro'])}</td>"
                f"<td>{_fmt_pct(r['ResNet18_192']['f1_macro'])}</td>"
                f"<td>{_fmt_pct(r['EfficientNet_B0_192']['f1_macro'])}</td>"
                f"<td><strong>{_fmt_pct(r['Ensemble_PdI_CNN']['f1_macro'])}</strong></td>"
                f"<td><strong>{delta_pp:+.1f} p.p.</strong></td></tr>"
            )
        s4 = cls_ref.get("summary", {}).get("mean_f1_core4", {})
        if s4:
            d_mean = (
                max(s4["Refined_ResNet18_192"], s4["Refined_EfficientNet_B0_192"], s4["Refined_Ensemble_PdI_CNN"])
                - s4["Baseline_ResNet18_128"]
            ) * 100.0
            ref_rows_html.append(
                f"<tr class='summary-row'><td><strong>Média (4 bases alvo)</strong></td>"
                f"<td><strong>{_fmt_pct(s4['Baseline_PdI_SVM_128'])}</strong></td>"
                f"<td><strong>{_fmt_pct(s4['Baseline_ResNet18_128'])}</strong></td>"
                f"<td><strong>{_fmt_pct(s4['Refined_ResNet18_192'])}</strong></td>"
                f"<td><strong>{_fmt_pct(s4['Refined_EfficientNet_B0_192'])}</strong></td>"
                f"<td><strong>{_fmt_pct(s4['Refined_Ensemble_PdI_CNN'])}</strong></td>"
                f"<td><strong>{d_mean:+.1f} p.p.</strong></td></tr>"
            )
        cls_ref_block = (
            "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
            "Refinamento 192px (12 Épocas): EfficientNet-B0, ResNet18 Estendido e Ensemble PdI+CNN (Sessão 3)</h3>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Dataset</th><th>PdI-SVM (Base)</th><th>ResNet18 (128px)</th>"
            "<th>ResNet18 (192px)</th><th>EfficientNet-B0 (192px)</th><th>Ensemble PdI+CNN</th><th>Δ vs. RN18-128</th>"
            f"</tr></thead><tbody>{''.join(ref_rows_html)}</tbody></table></div>"
        )

    cross_p = RESULTS_DIR / "cross_dataset_results.json"
    cross_block = ""
    if cross_p.exists():
        cd = json.loads(cross_p.read_text(encoding="utf-8"))
        b_sum = cd.get("task_binary_3x3", {}).get("model_summary", {})
        l_sum = cd.get("task_lodo", {}).get("summary", {})
        mc4 = cd.get("task_4cls_arabica", {}).get("summary", {})
        mc3 = cd.get("task_3cls_interspecies", {}).get("summary", {})
        cd_rows_html = []
        for mk, bs in b_sum.items():
            ls = _fmt_pct(l_sum[mk]["lodo_f1_test_mean"]) if mk in l_sum else "—"
            s4_v = _fmt_pct(mc4[mk]["cross_domain_f1_mean"]) if mk in mc4 else "—"
            s3_v = _fmt_pct(mc3[mk]["cross_domain_f1_mean"]) if mk in mc3 else "—"
            cd_rows_html.append(
                f"<tr><td><strong>{mk.replace('_', ' ')}</strong></td>"
                f"<td>{_fmt_pct(bs['in_domain_f1_mean'])}</td>"
                f"<td><strong>{_fmt_pct(bs['cross_domain_f1_mean'])}</strong></td>"
                f"<td>{bs['drop_pp']:+.1f} p.p. ({bs['retention_pct']:.0f}%)</td>"
                f"<td><strong>{ls}</strong></td>"
                f"<td>{s4_v}</td><td>{s3_v}</td></tr>"
            )
        cross_block = (
            "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
            "Generalização Cross-Dataset: Zero-Shot, Multi-Source (LODO) e Few-Shot (Sessão 4)</h3>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Modelo</th><th>In-Domain 2-cls</th><th>Zero-Shot 2-cls</th>"
            "<th>Queda (Retenção)</th><th>Multi-Source LODO</th><th>Zero-Shot 4-cls (Aráb↔Aráb)</th><th>Zero-Shot 3-cls (Aráb↔Rob)</th>"
            f"</tr></thead><tbody>{''.join(cd_rows_html)}</tbody></table></div>"
        )

    interp_p = RESULTS_DIR / "interpretability_results.json"
    interp_block = ""
    if interp_p.exists():
        ir = json.loads(interp_p.read_text(encoding="utf-8"))
        fam_s = ir.get("pdi_importance", {}).get("family_summary", {})
        xai_rows_html = []
        for fn, fv in fam_s.items():
            xai_rows_html.append(
                f"<tr><td><strong>{fn}</strong></td><td>{fv['n_features']}</td>"
                f"<td><strong>{_fmt_pct(fv['mean_solo_f1'])}</strong></td>"
                f"<td>{fv['mean_group_perm_drop']*100:+.1f} p.p.</td>"
                f"<td>{fv['mean_lofo_drop']*100:+.1f} p.p.</td></tr>"
            )
        agg_f = ir.get("gradcam", {}).get("aggregate_faithfulness", {})
        interp_block = (
            "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
            "Interpretabilidade Visual (Grad-CAM) e Ablação de Famílias de PdI (Sessão 5)</h3>"
            f"<p style='font-size:0.88rem;color:var(--muted);margin-bottom:0.6rem;'>"
            f"Fidelidade Grad-CAM média (5 suítes): <strong>ResNet18-192</strong> Ins AUC {agg_f.get('resnet18_gradcam_ins_auc_mean', 0):.3f} / "
            f"Del AUC {agg_f.get('resnet18_gradcam_del_auc_mean', 0):.3f} vs. <strong>Acaso</strong> Ins {agg_f.get('random_baseline_ins_auc_mean', 0):.3f} / "
            f"Del {agg_f.get('random_baseline_del_auc_mean', 0):.3f}.</p>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Família de Atributos PdI</th><th>Nº Atributos</th><th>F1 Isolado Médio</th>"
            "<th>Group Perm. ΔF1</th><th>LOFO Retreino ΔF1</th>"
            f"</tr></thead><tbody>{''.join(xai_rows_html)}</tbody></table></div>"
        )

    det_rows_html = []
    for k, d in det_ds.items():
        v8, v11 = d["models"]["YOLOv8n"], d["models"]["YOLO11n"]
        det_rows_html.append(
            f"<tr><td><strong>{d['short_title']}</strong><br><small>{d['hf_id']}</small></td>"
            f"<td>{d['n_used']} ({d['total_boxes']})</td>"
            f"<td>{_fmt_pct(v8['mAP50'])} / {_fmt_pct(v8['mAP50_95'])}</td>"
            f"<td>{_fmt_pct(v11['mAP50'])} / {_fmt_pct(v11['mAP50_95'])}</td>"
            f"<td>{v8['infer_ms_per_img']:.1f} / {v11['infer_ms_per_img']:.1f} ms</td></tr>"
        )

    s8_pr_block = ""
    s8_d = det_res.get("session8_br_480_and_pr_curves", {})
    if s8_d and s8_d.get("pr_f1_curves_480px"):
        pr_rows_html = []
        for ds_k, ds_lbl in [
            ("decafia_leaf_det", "DeCafIA (480px, 182 imgs teste)"),
            ("agml_coffee_det", "AgML Frutos (480px, 96 imgs teste)"),
            ("br_rust_miner_det", "Lavoura BR 100% (480px, 82 imgs teste)"),
        ]:
            m_map = s8_d["pr_f1_curves_480px"].get(ds_k, {}).get("models", {})
            for m_k in ("YOLOv8n", "YOLO11n", "YOLOv8n_CLAHE"):
                if m_k not in m_map:
                    continue
                mv = m_map[m_k]
                op = mv["optimal_f1_point"]
                pr_rows_html.append(
                    f"<tr><td><strong>{ds_lbl}</strong></td><td>{m_k.replace('_', '+')}</td>"
                    f"<td><strong>{_fmt_pct(mv['mAP50'])}</strong></td><td>{_fmt_pct(mv['mAP50_95'])}</td>"
                    f"<td><strong>{_fmt_pct(op['f1'])}</strong></td><td>{op['conf']:.2f}</td>"
                    f"<td>{_fmt_pct(op['precision'])} / {_fmt_pct(op['recall'])}</td></tr>"
                )
        s8_pr_block = (
            "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
            "Calibração Operacional via Curvas Precision-Recall e F1 × Confiança (Sessão 8 — 480px)</h3>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Dataset</th><th>Modelo</th><th>mAP@50</th><th>mAP@50-95</th>"
            "<th>F1 Ótimo</th><th>conf* Ótimo</th><th>P / R @ conf*</th>"
            f"</tr></thead><tbody>{''.join(pr_rows_html)}</tbody></table></div>"
        )

    onnx_block_html = ""
    onnx_p = RESULTS_DIR / "onnx_edge_benchmark.json"
    if onnx_p.exists():
        ob = json.loads(onnx_p.read_text(encoding="utf-8"))
        os_sum = ob.get("summary", {})
        ox_rows = []
        for r in ob.get("models", []):
            i8 = r.get("onnx_int8", {})
            sz_i8 = f"{i8['size_mb']:.1f} MB (-{i8['compression_vs_fp32_pct']:.0f}%)" if i8.get("supported") else "—"
            ox_rows.append(
                f"<tr><td><strong>{r['label']}</strong></td><td>{r['pillar']}</td>"
                f"<td>{r['size_onnx_fp32_mb']:.1f} MB</td><td>{sz_i8}</td>"
                f"<td>{r['pytorch_edge_mt']['mean_ms']:.1f} ms</td>"
                f"<td><strong>{r['onnx_fp32_edge_mt']['mean_ms']:.1f} ms ({r['onnx_fp32_edge_mt']['fps']:.1f} FPS)</strong></td>"
                f"<td>{r['onnx_fp32_mobile_1t']['mean_ms']:.1f} ms ({r['onnx_fp32_mobile_1t']['fps']:.1f} FPS)</td>"
                f"<td><strong>{r['speedup_edge_mt']:.2f}×</strong></td>"
                f"<td>{r['deployment_tier']}</td></tr>"
            )
        onnx_block_html = (
            f"<p style='font-size:0.9rem;color:var(--muted);margin-bottom:0.8rem;'>"
            f"Exportação verificada (<code>onnx.checker</code> + paridade numérica) de <strong>{os_sum.get('n_models_exported', 8)} modelos reais</strong> "
            f"dos 3 pilares: speedup médio de <strong>{os_sum.get('mean_speedup_edge_mt', 0):.2f}×</strong> em CPU Edge e "
            f"<strong>{os_sum.get('mean_speedup_mobile_1t', 0):.2f}×</strong> em Mobile 1-Core; pacote completo dos 3 pilares "
            f"(EfficientNet-B0 + YOLOv8n + U-Net++) em <strong>{os_sum.get('recommended_mobile_stack', {}).get('total_bundle_fp32_mb', 0):.1f} MB</strong> (FP32).</p>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Modelo</th><th>Pilar</th><th>ONNX FP32</th><th>ONNX INT8</th><th>PyTorch Edge</th>"
            "<th>ONNX Edge (ms / FPS)</th><th>ONNX 1-Core Mobile</th><th>Speedup</th><th>Perfil de Deploy</th>"
            f"</tr></thead><tbody>{''.join(ox_rows)}</tbody></table></div>"
        )

    seg_rows_html = f"""
      <tr><td><strong>Cerejas — Maturação (859 pares)</strong></td><td>IoU / Dice Binário (Fruto)</td>
          <td>{_fmt_pct(ch_seg['PdI_Classic']['iou_fg'])} / {_fmt_pct(ch_seg['PdI_Classic']['dice_fg'])}</td>
          <td>{_fmt_pct(ch_seg['UNet_MobileNetV2']['binary_fg_metrics']['iou_fg'])} / {_fmt_pct(ch_seg['UNet_MobileNetV2']['binary_fg_metrics']['dice_fg'])}</td>
          <td>{_fmt_pct(ch_seg['FPN_ResNet18']['binary_fg_metrics']['iou_fg'])} / {_fmt_pct(ch_seg['FPN_ResNet18']['binary_fg_metrics']['dice_fg'])}</td></tr>
      <tr><td><strong>Cerejas — Maturação (6 classes)</strong></td><td>mIoU / Macro-Dice</td>
          <td>—</td>
          <td>{_fmt_pct(ch_seg['UNet_MobileNetV2']['mIoU'])} / {_fmt_pct(ch_seg['UNet_MobileNetV2']['macro_Dice'])}</td>
          <td>{_fmt_pct(ch_seg['FPN_ResNet18']['mIoU'])} / {_fmt_pct(ch_seg['FPN_ResNet18']['macro_Dice'])}</td></tr>
      <tr><td><strong>Lesões Foliares (100 folhas, split leaf_id)</strong></td><td>IoU / Dice Lesão</td>
          <td>{_fmt_pct(lf_seg['PdI_Classic']['iou_fg'])} / {_fmt_pct(lf_seg['PdI_Classic']['dice_fg'])}</td>
          <td>{_fmt_pct(lf_seg['UNet_MobileNetV2']['iou_fg'])} / {_fmt_pct(lf_seg['UNet_MobileNetV2']['dice_fg'])}</td>
          <td>{_fmt_pct(lf_seg['FPN_ResNet18']['iou_fg'])} / {_fmt_pct(lf_seg['FPN_ResNet18']['dice_fg'])}</td></tr>
      <tr><td><strong>Severidade Foliar (% área lesionada)</strong></td><td>MAE (pontos percentuais)</td>
          <td>{lf_seg['PdI_Classic']['area_mae_pct']:.2f} p.p.</td>
          <td><strong>{lf_seg['UNet_MobileNetV2']['area_mae_pct']:.2f} p.p.</strong></td>
          <td>{lf_seg['FPN_ResNet18']['area_mae_pct']:.2f} p.p.</td></tr>
    """

    seg_ref_p = RESULTS_DIR / "segmentation_refined.json"
    seg_ref_block = ""
    if seg_ref_p.exists():
        sr = json.loads(seg_ref_p.read_text(encoding="utf-8"))
        parts_sr = []
        if "cherry_maturity_seg" in sr:
            rc = sr["cherry_maturity_seg"]["refined_224px"]
            rows_c6 = []
            for lbl, mk in [
                ("U-Net (MobileNetV2) 224px", "UNet_MobileNetV2_224"),
                ("FPN (ResNet18) 224px", "FPN_ResNet18_224"),
                ("DeepLabV3+ (ResNet18) 224px", "DeepLabV3Plus_ResNet18_224"),
                ("Ensemble Soft-Voting 224px", "Ensemble_Seg_224"),
            ]:
                if mk in rc:
                    mv = rc[mk]
                    pc = mv["per_class_iou"]
                    rows_c6.append(
                        f"<tr><td><strong>{lbl}</strong></td>"
                        f"<td><strong>{_fmt_pct(mv['mIoU'])}</strong></td>"
                        f"<td>{_fmt_pct(mv['mIoU_fg_classes'])}</td>"
                        f"<td>{_fmt_pct(mv['binary_fg_metrics']['dice_fg'])}</td>"
                        f"<td>{_fmt_pct(pc.get('Verde', 0))}</td>"
                        f"<td>{_fmt_pct(pc.get('Cana', 0))}</td>"
                        f"<td>{_fmt_pct(pc.get('Cereja', 0))}</td>"
                        f"<td>{_fmt_pct(pc.get('Passa', 0))}</td>"
                        f"<td>{_fmt_pct(pc.get('Seco', 0))}</td></tr>"
                    )
            parts_sr.append(
                "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
                "Refinamento Cerejas 6 Classes (224px, DeepLabV3+, Descongelamento Parcial — Sessão 6)</h3>"
                "<div class='table-wrap'><table><thead><tr>"
                "<th>Modelo (224px)</th><th>mIoU 6-cls</th><th>mIoU FG</th><th>Bin. Dice</th>"
                "<th>Verde</th><th>Cana</th><th>Cereja</th><th>Passa</th><th>Seco</th>"
                f"</tr></thead><tbody>{''.join(rows_c6)}</tbody></table></div>"
            )
        if "leaf_lesion_seg" in sr:
            rl = sr["leaf_lesion_seg"]["refined_crop288"]
            rows_c7 = []
            for lbl, mk in [
                ("PdI Clássico (Pré-Crop 288px)", "PdI_Classic_LeafCrop288"),
                ("U-Net (MNv2, Pré-Crop 288px)", "UNet_MobileNetV2_Crop288"),
                ("U-Net++ (MNv2, Pré-Crop 288px)", "UNetPlusPlus_MobileNetV2_Crop288"),
                ("Ensemble U-Net+U-Net++ (288px)", "Ensemble_UNet_UNetPP_288"),
            ]:
                if mk in rl:
                    mv = rl[mk]
                    sv = mv["severity_test"]
                    rows_c7.append(
                        f"<tr><td><strong>{lbl}</strong></td>"
                        f"<td>{_fmt_pct(mv['iou_fg'])}</td><td><strong>{_fmt_pct(mv['dice_fg'])}</strong></td>"
                        f"<td><strong>{sv['r2']:.3f}</strong></td><td>{sv['pearson_r']:.3f}</td>"
                        f"<td>{sv['spearman_rho']:.3f}</td><td>{sv['mae_leaf_pct']:.2f} p.p.</td>"
                        f"<td>{_fmt_pct(sv['grade_acc_tol1'])}</td></tr>"
                    )
            parts_sr.append(
                "<h3 style='margin:1.3rem 0 0.5rem;color:var(--espresso);font-size:1.05rem;'>"
                "Lesões Foliares (288px + Pré-Crop PdI + U-Net++) e Regressão de Severidade (Sessão 7)</h3>"
                "<div class='table-wrap'><table><thead><tr>"
                "<th>Modelo (288px Pré-Crop)</th><th>IoU Lesão</th><th>Dice Lesão</th>"
                "<th>R² Sev.</th><th>Pearson r</th><th>Spearman ρ</th><th>MAE Foliar</th><th>Escala ±1</th>"
                f"</tr></thead><tbody>{''.join(rows_c7)}</tbody></table></div>"
            )
        seg_ref_block = "".join(parts_sr)

    # Galeria dinâmica de todas as figuras existentes em docs/figures/
    fig_titles = {
        "fig01_ecossistema_datasets_cafe.png": "Ecossistema de Datasets de Café no Hugging Face",
        "fig02_pipeline_pdi_visual.png": "Etapas Clássicas de PdI (CLAHE, CIELAB a*, ExG, Sobel, Otsu)",
        "fig03_classificacao_comparativo_geral.png": "Classificação: PdI Clássico vs. Deep Learning",
        "fig03b_classificacao_192px_efficientnet_ensemble.png": "Classificação Avançada 192px (12 Ép.): EfficientNet-B0, ResNet18 e Ensemble PdI+CNN",
        "fig04_classificacao_ablacoes_pdi.png": "Ablações de PdI: Multiespectral (5 Bandas) e CLAHE",
        "fig05_matrizes_confusao_classificacao.png": "Matrizes de Confusão Reais na Cadeia do Café",
        "fig06_classificacao_tradeoff_latencia.png": "Trade-off: F1-Macro vs. Latência em CPU",
        "fig07_deteccao_comparativo_yolo.png": "Detecção de Objetos: YOLOv8n vs. YOLO11n",
        "fig07b_agml_resolucao_320_vs_480.png": "Refinamento em Alta Resolução (320px vs. 480px — AgML)",
        "fig07c_decafia_480_clahe_por_classe.png": "Refinamento DeCafIA 480px + CLAHE e AP@50 por Doença",
        "fig08_deteccao_decafia_leaf_det.png": "Inspeção Qualitativa — DeCafIA (Doenças em Campo)",
        "fig08_deteccao_agml_coffee_det.png": "Inspeção Qualitativa — AgML Frutos por Maturação",
        "fig08_deteccao_br_rust_miner_det.png": "Inspeção Qualitativa — Lavoura BR (Ferrugem & Bicho-Mineiro)",
        "fig09_segmentacao_comparativo.png": "Segmentação Semântica: PdI Clássico vs. U-Net vs. FPN",
        "fig10b_segmentacao_cerejas_224_deeplab.png": "Segmentação Avançada de Cerejas 224px (DeepLabV3+, FPN, U-Net e Resgate de Classes Raras)",
        "fig10_segmentacao_cerejas_visuais.png": "Segmentação Visual — Maturação de Cerejas (6 Classes)",
        "fig11_segmentacao_lesoes_visuais.png": "Segmentação Visual — Lesões Foliares e Severidade",
        "fig12_cross_dataset.png": "Generalização Cross-Dataset (Zero-Shot, Multi-Source LODO e Few-Shot)",
        "fig12b_domain_shift_diagnostico.png": "Diagnóstico Fotométrico CIELAB e Wasserstein do Domain Shift",
        "fig13_gradcam_e_importancia_pdi.png": "Interpretabilidade Visual (Grad-CAM) e Top-20 Features PdI",
        "fig13b_gradcam_fidelidade_e_arquiteturas.png": "Auditoria XAI: Fidelidade Deletion/Insertion, ResNet18 vs. EfficientNet-B0 e Ablação PdI",
        "fig14_severidade_regressao.png": "Regressão de Severidade Foliar Real vs. Estimada",
        "fig15_curvas_pr_deteccao.png": "Curvas Precision-Recall e F1-Confiança na Detecção",
        "fig16_producao_onnx_edge.png": "Benchmark de Produção ONNX / Edge Mobile",
    }

    gallery_cards = []
    for fp in sorted(DOCS_FIGS.glob("*.png")):
        cap = fig_titles.get(fp.name, fp.stem.replace("_", " ").title())
        gallery_cards.append(
            f"<figure class='fig-card'><a href='figures/{fp.name}' target='_blank'>"
            f"<img src='figures/{fp.name}' alt='{cap}' loading='lazy'></a>"
            f"<figcaption>{cap}</figcaption></figure>"
        )

    # Histórico dos ciclos concluídos (refinement_plan.json)
    plan_p = RESULTS_DIR / "refinement_plan.json"
    cycles_html = ""
    if plan_p.exists():
        plan = json.loads(plan_p.read_text(encoding="utf-8"))
        c_rows = []
        for c in plan.get("cycles", []):
            st_badge = "done" if c.get("status") == "done" else "pending"
            summary = c.get("summary", c.get("details", ""))
            c_rows.append(
                f"<tr><td><strong>Sessão {c['id']}</strong></td>"
                f"<td><span class='badge badge-{st_badge}'>{c.get('status','pending').upper()}</span></td>"
                f"<td>{c['title']}</td><td>{summary}</td></tr>"
            )
        cycles_html = "\n".join(c_rows)

    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PdI & Visão Computacional na Cadeia Produtiva do Café — Resultados</title>
  <style>
    :root {{
      --espresso: #3B2314; --roast: #6F4E37; --caramel: #B67332;
      --cream: #FAF6F0; --leaf: #2E7D32; --cherry: #B91C1C;
      --slate: #1E293B; --muted: #64748B; --border: #E5DCD0;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: var(--cream); color: var(--slate); line-height: 1.6; }}
    header {{
      background: linear-gradient(135deg, var(--espresso) 0%, var(--roast) 100%);
      color: #fff; padding: 3.2rem 1.5rem 2.6rem; border-bottom: 6px solid var(--caramel);
    }}
    .container {{ max-width: 1180px; margin: 0 auto; padding: 0 1.2rem; }}
    .tag {{ display: inline-block; background: rgba(255,255,255,0.14); padding: 0.3rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600; letter-spacing: 0.04em; margin-bottom: 0.9rem; }}
    h1 {{ font-size: clamp(1.7rem, 3.2vw, 2.55rem); line-height: 1.2; margin-bottom: 0.7rem; }}
    header p {{ max-width: 820px; color: #EFE5D8; font-size: 1.05rem; margin-bottom: 1.4rem; }}
    .cta-row {{ display: flex; flex-wrap: wrap; gap: 0.7rem; }}
    .btn {{ display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.62rem 1.1rem; border-radius: 8px; text-decoration: none; font-weight: 600; font-size: 0.92rem; transition: transform .15s ease, opacity .15s ease; }}
    .btn:hover {{ transform: translateY(-1px); opacity: 0.94; }}
    .btn-primary {{ background: var(--caramel); color: #fff; }}
    .btn-colab {{ background: #F9AB00; color: #1E293B; }}
    .btn-outline {{ background: rgba(255,255,255,0.12); color: #fff; border: 1px solid rgba(255,255,255,0.3); }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin: -1.6rem auto 2rem; position: relative; z-index: 2; }}
    .kpi {{ background: #fff; border: 1px solid var(--border); border-left: 5px solid var(--roast); border-radius: 12px; padding: 1.1rem 1.2rem; box-shadow: 0 6px 18px rgba(59,35,20,0.06); }}
    .kpi.leaf {{ border-left-color: var(--leaf); }}
    .kpi.cherry {{ border-left-color: var(--cherry); }}
    .kpi.caramel {{ border-left-color: var(--caramel); }}
    .kpi-lbl {{ font-size: 0.78rem; text-transform: uppercase; font-weight: 700; color: var(--muted); letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 1.85rem; font-weight: 800; color: var(--espresso); margin: 0.2rem 0; }}
    .kpi-sub {{ font-size: 0.85rem; color: var(--muted); }}
    section {{ background: #fff; border: 1px solid var(--border); border-radius: 14px; padding: 1.6rem; margin-bottom: 1.5rem; box-shadow: 0 3px 12px rgba(59,35,20,0.04); }}
    h2 {{ color: var(--espresso); font-size: 1.38rem; margin-bottom: 0.35rem; border-bottom: 2px solid var(--cream); padding-bottom: 0.45rem; }}
    .sec-sub {{ color: var(--muted); font-size: 0.93rem; margin-bottom: 1.1rem; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.1rem; }}
    .tab-btn {{ border: 1px solid var(--border); background: var(--cream); color: var(--espresso); padding: 0.5rem 1rem; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.9rem; }}
    .tab-btn.active {{ background: var(--espresso); color: #fff; border-color: var(--espresso); }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th {{ background: var(--espresso); color: #fff; text-align: left; padding: 0.65rem 0.75rem; font-weight: 600; }}
    td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); vertical-align: top; }}
    tr:nth-child(even) td {{ background: #FCF9F5; }}
    tr.summary-row td {{ background: #F1E8DD !important; color: var(--espresso); }}
    small {{ color: var(--muted); font-size: 0.78rem; }}
    .gallery {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.1rem; }}
    .fig-card {{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #fff; display: flex; flex-direction: column; }}
    .fig-card img {{ width: 100%; height: auto; display: block; background: #fff; }}
    .fig-card figcaption {{ padding: 0.65rem 0.85rem; font-size: 0.86rem; font-weight: 600; color: var(--espresso); background: var(--cream); border-top: 1px solid var(--border); }}
    .badge {{ display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
    .badge-done {{ background: #DCFCE7; color: #166534; }}
    .badge-pending {{ background: #FEF3C7; color: #92400E; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.86rem; padding: 1.5rem 1rem 2.5rem; }}
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="tag">PROCESSAMENTO DE IMAGENS (PdI) • PROF. PEDRO • HUGGING FACE HUB</div>
      <h1>Visão Computacional e PdI na Cadeia Produtiva do Café</h1>
      <p>Benchmark experimental multi-tarefa cobrindo <strong>Classificação ({len(cls_ds)} datasets)</strong>, <strong>Detecção de Objetos ({len(det_ds)} datasets)</strong> e <strong>Segmentação Semântica ({len(seg_ds)} datasets)</strong> com {n_exec} bases públicas reais do Hugging Face (de {cat['total_cataloged']} catalogadas), comparando PdI Clássico contra Aprendizado Profundo.</p>
      <div class="cta-row">
        <a class="btn btn-colab" href="https://colab.research.google.com/github/tassid/pdi-projeto-final/blob/main/notebooks/Cafe_PdI_Colab_Demo.ipynb" target="_blank">▶ Abrir no Google Colab</a>
        <a class="btn btn-primary" href="https://github.com/tassid/pdi-projeto-final" target="_blank">GitHub (Fontes &amp; PRs)</a>
        <a class="btn btn-outline" href="https://github.com/tassid/pdi-projeto-final/blob/main/deliverables/Artigo_Visao_Computacional_Cafe_PdI.md" target="_blank">Artigo (.md)</a>
        <a class="btn btn-outline" href="https://github.com/tassid/pdi-projeto-final/raw/main/deliverables/Artigo_Visao_Computacional_Cafe_PdI.docx" target="_blank">Baixar Artigo (.docx)</a>
        <a class="btn btn-outline" href="https://github.com/tassid/pdi-projeto-final/raw/main/deliverables/Apresentacao_Visao_Computacional_Cafe_PdI.pptx" target="_blank">Baixar Slides (.pptx)</a>
        <a class="btn btn-outline" href="https://github.com/tassid/pdi-projeto-final/blob/main/LISTA_DE_PROCESSOS.md" target="_blank">Lista de Processos</a>
      </div>
    </div>
  </header>

  <main class="container">
    <div class="kpis">
      <div class="kpi caramel"><div class="kpi-lbl">Bases Executadas</div><div class="kpi-val">{n_exec} / {cat['total_cataloged']}</div><div class="kpi-sub">Folha → Lavoura → Cereja → Grão → Torra</div></div>
      <div class="kpi"><div class="kpi-lbl">Classificação (Média F1)</div><div class="kpi-val">{_fmt_pct(max(mean_cls.values()))}</div><div class="kpi-sub">PdI-SVM {_fmt_pct(mean_cls['PdI_SVM_RBF'])} vs. ResNet18 {_fmt_pct(mean_cls['ResNet18'])}</div></div>
      <div class="kpi cherry"><div class="kpi-lbl">Detecção (Melhor mAP@50)</div><div class="kpi-val">{_fmt_pct(best_det)}</div><div class="kpi-sub">YOLOv8n / YOLO11n em Lavoura BR</div></div>
      <div class="kpi leaf"><div class="kpi-lbl">Segmentação (Dice / MAE)</div><div class="kpi-val">{_fmt_pct(ch_seg['UNet_MobileNetV2']['binary_fg_metrics']['dice_fg'])}</div><div class="kpi-sub">Cerejas binário | MAE Lesão {lf_seg['UNet_MobileNetV2']['area_mae_pct']:.2f} p.p.</div></div>
    </div>

    <section>
      <h2>Resultados Quantitativos por Pilar</h2>
      <p class="sec-sub">Todos os valores abaixo foram mensurados diretamente nos conjuntos de teste intocados e extraídos automaticamente dos arquivos JSON em <code>results/</code>.</p>
      <div class="tabs">
        <button class="tab-btn active" onclick="openTab('tab-cls', this)">Pilar 1: Classificação ({len(cls_ds)})</button>
        <button class="tab-btn" onclick="openTab('tab-det', this)">Pilar 2: Detecção ({len(det_ds)})</button>
        <button class="tab-btn" onclick="openTab('tab-seg', this)">Pilar 3: Segmentação ({len(seg_ds)})</button>
        <button class="tab-btn" onclick="openTab('tab-edge', this)">Produção ONNX / Edge</button>
        <button class="tab-btn" onclick="openTab('tab-loop', this)">Evolução Contínua (5h)</button>
      </div>

      <div id="tab-cls" class="tab-panel active">
        <div class="table-wrap"><table>
          <thead><tr><th>Dataset (Hugging Face)</th><th>Classes</th><th>PdI-RF (F1)</th><th>PdI-SVM (F1)</th><th>MobileNetV3 (F1)</th><th>ResNet18 (F1)</th></tr></thead>
          <tbody>{''.join(cls_rows_html)}</tbody>
        </table></div>
        {cls_ref_block}
        {cross_block}
        {interp_block}
      </div>

      <div id="tab-det" class="tab-panel">
        <div class="table-wrap"><table>
          <thead><tr><th>Dataset (Hugging Face)</th><th>Imgs (Caixas)</th><th>YOLOv8n (mAP50 / 50-95)</th><th>YOLO11n (mAP50 / 50-95)</th><th>Latência v8 / v11</th></tr></thead>
          <tbody>{''.join(det_rows_html)}</tbody>
        </table></div>
        {s8_pr_block}
      </div>

      <div id="tab-seg" class="tab-panel">
        <div class="table-wrap"><table>
          <thead><tr><th>Dataset</th><th>Métrica</th><th>PdI Clássico (Otsu/Lab)</th><th>U-Net (MobileNetV2)</th><th>FPN (ResNet18)</th></tr></thead>
          <tbody>{seg_rows_html}</tbody>
        </table></div>
        {seg_ref_block}
      </div>

      <div id="tab-edge" class="tab-panel">
        {onnx_block_html or '<p>Benchmark ONNX pendente.</p>'}
      </div>

      <div id="tab-loop" class="tab-panel">
        <div class="table-wrap"><table>
          <thead><tr><th>Sessão</th><th>Status</th><th>Escopo do Refinamento</th><th>Resumo</th></tr></thead>
          <tbody>{cycles_html}</tbody>
        </table></div>
      </div>
    </section>

    <section>
      <h2>Galeria de Figuras Científicas e Inspeção Visual ({len(gallery_cards)} Figuras)</h2>
      <p class="sec-sub">Clique em qualquer imagem para abrir em alta resolução (240 DPI).</p>
      <div class="gallery">
        {''.join(gallery_cards)}
      </div>
    </section>
  </main>

  <footer>
    Projeto PdI — Cadeia Produtiva do Café • Atualizado em {now_str} • Repositório: <a href="https://github.com/tassid/pdi-projeto-final" target="_blank">tassid/pdi-projeto-final</a>
  </footer>

  <script>
    function openTab(id, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
    }}
  </script>
</body>
</html>
"""

    out_html = DOCS_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")
    # Garante .nojekyll para GitHub Pages servir arquivos sem filtro Jekyll
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    print(f"GitHub Page gerada em {out_html} ({len(gallery_cards)} figuras copiadas para docs/figures/).")
    return out_html


if __name__ == "__main__":
    build_gh_pages()
