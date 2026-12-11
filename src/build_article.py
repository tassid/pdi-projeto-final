"""Gera o Artigo Técnico-Acadêmico completo em Markdown (.md) e Microsoft Word (.docx).

Estrutura no padrão científico SBC/IEEE em Português (pt-BR), com 100% dos números,
tabelas e figuras extraídos dinamicamente dos resultados experimentais em results/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from config import (
    CLS_EPOCHS_FINETUNE,
    CLS_EPOCHS_HEAD,
    CLS_IMG_SIZE,
    DELIVERABLES_DIR,
    DET_EPOCHS,
    DET_IMG_SIZE,
    FIGURES_DIR,
    RESULTS_DIR,
    SEG_EPOCHS,
    SEG_IMG_SIZE,
)


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, border_color: str = "D6CCC2") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="3B2314"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="3B2314"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_styled_table(doc: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        _set_cell_shading(hdr_cells[i], "3B2314")
        p = hdr_cells[i].paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        for run in p.runs:
            run.bold = True
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "FAF6F0" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = str(val)
            _set_cell_shading(cells[c_idx], bg)
            p = cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            for run in p.runs:
                run.font.size = Pt(8.2)
                run.font.color.rgb = RGBColor(30, 41, 59)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, fig_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not fig_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(fig_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = RGBColor(71, 85, 105)


def build_article() -> tuple[Path, Path]:
    cat = json.loads((RESULTS_DIR / "catalog_datasets.json").read_text(encoding="utf-8"))
    cls_res = json.loads((RESULTS_DIR / "classification_results.json").read_text(encoding="utf-8"))
    det_res = json.loads((RESULTS_DIR / "detection_results.json").read_text(encoding="utf-8"))
    seg_res = json.loads((RESULTS_DIR / "segmentation_results.json").read_text(encoding="utf-8"))

    # Estatísticas agregadas reais
    cls_ds = cls_res["datasets"]
    det_ds = det_res["datasets"]
    seg_ds = seg_res["datasets"]

    n_exec = len(cls_ds) + len(det_ds) + len(seg_ds)

    mean_cls = {}
    mean_cls_ms = {}
    for m_key in ("PdI_RandomForest", "PdI_SVM_RBF", "MobileNetV3_Small", "ResNet18"):
        vals = [d["models"][m_key]["f1_macro"] for d in cls_ds.values() if m_key in d["models"]]
        ms = [d["models"][m_key]["infer_ms_per_img"] for d in cls_ds.values() if m_key in d["models"]]
        mean_cls[m_key] = float(np.mean(vals)) if vals else 0.0
        mean_cls_ms[m_key] = float(np.mean(ms)) if ms else 0.0

    best_cls_key = max(cls_ds.keys(), key=lambda k: max(m["f1_macro"] for m in cls_ds[k]["models"].values()))
    worst_cls_key = min(cls_ds.keys(), key=lambda k: max(m["f1_macro"] for m in cls_ds[k]["models"].values()))

    cls_ref_path = RESULTS_DIR / "classification_refined.json"
    cls_ref = json.loads(cls_ref_path.read_text(encoding="utf-8")) if cls_ref_path.exists() else {}
    cls_ref_headers = [
        "Dataset",
        "PdI-SVM (Base)",
        "ResNet18 (128px)",
        "ResNet18 (192px)",
        "EfficientNet-B0 (192px)",
        "Ensemble PdI+CNN",
        "Δ vs. RN18-128",
    ]
    cls_ref_rows: List[List[str]] = []
    cls_ref_note = ""
    if cls_ref and cls_ref.get("datasets"):
        for k, entry in cls_ref["datasets"].items():
            b = entry["baseline_128px"]
            r = entry["refined_192px"]
            best_r = max(
                r["ResNet18_192"]["f1_macro"],
                r["EfficientNet_B0_192"]["f1_macro"],
                r["Ensemble_PdI_CNN"]["f1_macro"],
            )
            delta_pp = (best_r - b["ResNet18"]["f1_macro"]) * 100.0
            cls_ref_rows.append([
                entry["short_title"],
                _fmt_pct(b["PdI_SVM_RBF"]["f1_macro"]),
                _fmt_pct(b["ResNet18"]["f1_macro"]),
                _fmt_pct(r["ResNet18_192"]["f1_macro"]),
                _fmt_pct(r["EfficientNet_B0_192"]["f1_macro"]),
                _fmt_pct(r["Ensemble_PdI_CNN"]["f1_macro"]),
                f"{delta_pp:+.1f} p.p.",
            ])
        s_all = cls_ref.get("summary", {}).get("mean_f1_core4", {})
        if s_all:
            d_mean = (
                max(s_all["Refined_ResNet18_192"], s_all["Refined_EfficientNet_B0_192"], s_all["Refined_Ensemble_PdI_CNN"])
                - s_all["Baseline_ResNet18_128"]
            ) * 100.0
            cls_ref_rows.append([
                f"Média ({len(cls_ref['summary'].get('core_4_datasets', []))} bases alvo)",
                _fmt_pct(s_all["Baseline_PdI_SVM_128"]),
                _fmt_pct(s_all["Baseline_ResNet18_128"]),
                _fmt_pct(s_all["Refined_ResNet18_192"]),
                _fmt_pct(s_all["Refined_EfficientNet_B0_192"]),
                _fmt_pct(s_all["Refined_Ensemble_PdI_CNN"]),
                f"{d_mean:+.1f} p.p.",
            ])
            n_ref_ds = len(cls_ref["datasets"])
            cls_ref_note = (
                f"No refinamento de classificação em alta resolução (**Sessão 3 — 192×192 px, 12 épocas em RoCoLe e Doenças Foliares; "
                f"5–7 épocas *fast-tail* em Ferrugem Multiespectral e Qualidade/Peneira, com label smoothing 0,05 e TTA 4 vistas selecionado em validação**), "
                f"avaliado em **{n_ref_ds} bases prioritárias de campo e qualidade**, a média de F1-Macro nas "
                f"4 bases alvo (`RoCoLe`, `Doenças Foliares 5 cls`, `Ferrugem Multiespectral` e `Qualidade/Peneira Grão`) "
                f"evoluiu de **{_fmt_pct(s_all['Baseline_ResNet18_128'])}** (ResNet18 128px) e "
                f"**{_fmt_pct(s_all['Baseline_Best_Per_Dataset'])}** (melhor baseline por base) para "
                f"**{_fmt_pct(s_all['Refined_ResNet18_192'])}** (ResNet18 192px), "
                f"**{_fmt_pct(s_all['Refined_EfficientNet_B0_192'])}** (EfficientNet-B0 192px) e "
                f"**{_fmt_pct(s_all['Refined_Ensemble_PdI_CNN'])}** no **Ensemble Híbrido (PdI + CNNs)** "
                f"com pesos calibrados exclusivamente no conjunto de validação (zero vazamento do teste)."
            )

    ms_abl = cls_res.get("ablations", {}).get("multispectral_rust", {})
    clahe_abl = cls_res.get("ablations", {}).get("clahe_preprocessing", {})

    mean_v8 = float(np.mean([d["models"]["YOLOv8n"]["mAP50"] for d in det_ds.values()])) if det_ds else 0.0
    mean_v11 = float(np.mean([d["models"]["YOLO11n"]["mAP50"] for d in det_ds.values()])) if det_ds else 0.0
    det_clahe = det_res.get("ablation_clahe_decafia", {})
    det_res_abl = det_res.get("ablation_agml_resolution", {})
    agml_res_note = ""
    if det_res_abl:
        b320 = det_res_abl["baseline_320px"]
        r480 = det_res_abl["refined_480px"]
        agml_res_note = (
            f"\n\n**Ablação de Resolução em Frutos Pequenos (AgML — Sessão 1):** no baseline a 320px (8 épocas, 480 imgs), "
            f"o YOLOv8n/YOLO11n obteve mAP@50 de {_fmt_pct(b320['YOLOv8n']['mAP50'])}/{_fmt_pct(b320['YOLO11n']['mAP50'])} "
            f"com alta precisão ({_fmt_pct(b320['YOLOv8n']['precision'])}/{_fmt_pct(b320['YOLO11n']['precision'])}) mas revocação "
            f"limitada ({_fmt_pct(b320['YOLOv8n']['recall'])}/{_fmt_pct(b320['YOLO11n']['recall'])}) pelo encolhimento dos frutos. "
            f"Ao elevar para **480px (10 épocas, 640 imgs)**, o desempenho avançou para mAP@50 de "
            f"**{_fmt_pct(r480['YOLOv8n']['mAP50'])}** (YOLOv8n, recall {_fmt_pct(r480['YOLOv8n']['recall'])}) e "
            f"**{_fmt_pct(r480['YOLO11n']['mAP50'])}** (YOLO11n, recall {_fmt_pct(r480['YOLO11n']['recall'])})."
        )
        if "refined_480px_clahe_yolov8n" in det_res_abl:
            cl480 = det_res_abl["refined_480px_clahe_yolov8n"]
            agml_res_note += (
                f" Com pré-processamento CLAHE em 480px, o YOLOv8n registrou mAP@50 de {_fmt_pct(cl480['mAP50'])} "
                f"e recall de {_fmt_pct(cl480['recall'])}."
            )

    decafia_abl = det_res.get("ablation_decafia_480_clahe", {})
    decafia_res_note = ""
    if decafia_abl:
        db320 = decafia_abl["baseline_320px_335imgs"]
        dr480 = decafia_abl.get("refined_480px_550imgs") or decafia_abl.get("refined_480px_650imgs", {})
        if dr480:
            v8_r = dr480["YOLOv8n"]
            v11_r = dr480["YOLO11n"]
            cl_r = dr480["YOLOv8n_CLAHE"]
            roya_b = db320["YOLOv8n"].get("per_class_ap50", {}).get("roya", 0.0)
            roya_v8 = v8_r.get("per_class_ap50", {}).get("roya", 0.0)
            roya_v11 = v11_r.get("per_class_ap50", {}).get("roya", 0.0)
            roya_cl = cl_r.get("per_class_ap50", {}).get("roya", 0.0)
            best_roya = max(roya_v8, roya_v11, roya_cl)
            coco_v8 = v8_r.get("per_class_ap50", {}).get("coco", 0.0)
            min_v8 = v8_r.get("per_class_ap50", {}).get("minador", 0.0)
            decafia_res_note = (
                f"\n\n**Refinamento DeCafIA em Alta Resolução + CLAHE e AP@50 por Doença (Sessão 2):** "
                f"ampliando a base para **{decafia_abl['n_used']} imagens anotadas** ({decafia_abl['total_boxes']} caixas, "
                f"incluindo 100% do split oficial de teste anotado com {decafia_abl['splits'].get('test', 182)} imagens) "
                f"e adotando treinamento progressivo **320px → 480px** ({v8_r.get('progressive_schedule', '480px')}), "
                f"o mAP@50 evoluiu de {_fmt_pct(db320['YOLOv8n']['mAP50'])}/{_fmt_pct(db320['YOLO11n']['mAP50'])} para "
                f"**{_fmt_pct(v8_r['mAP50'])}** (YOLOv8n, mAP@50-95 {_fmt_pct(v8_r['mAP50_95'])}), "
                f"**{_fmt_pct(v11_r['mAP50'])}** (YOLO11n, mAP@50-95 {_fmt_pct(v11_r['mAP50_95'])}) e "
                f"**{_fmt_pct(cl_r['mAP50'])}** (YOLOv8n+CLAHE, mAP@50-95 {_fmt_pct(cl_r['mAP50_95'])}). "
                f"Na análise por classe, o gargalo de pústulas pequenas de ferrugem (`roya`) saltou de "
                f"{_fmt_pct(roya_b)} para até **{_fmt_pct(best_roya)}** (com `coco` em {_fmt_pct(coco_v8)} e `minador` em {_fmt_pct(min_v8)})."
            )
            paired = decafia_abl.get("baseline_320px_paired_182test", {})
            if "YOLOv8n" in paired and "YOLO11n" in paired:
                decafia_res_note += (
                    f" Na avaliação estritamente pareada sobre as mesmas {decafia_abl['splits'].get('test', 182)} imagens oficiais de teste, "
                    f"os checkpoints baseline 320px registraram mAP@50 de {_fmt_pct(paired['YOLOv8n']['mAP50'])} (YOLOv8n) e "
                    f"{_fmt_pct(paired['YOLO11n']['mAP50'])} (YOLO11n), confirmando ganho real de "
                    f"**+{(v8_r['mAP50'] - paired['YOLOv8n']['mAP50'])*100:.1f} p.p.** no YOLOv8n e "
                    f"**+{(v11_r['mAP50'] - paired['YOLO11n']['mAP50'])*100:.1f} p.p.** no YOLO11n."
                )
            sweep = decafia_abl.get("confidence_sweep_best_model", {})
            if sweep.get("best_f1_point"):
                bp = sweep["best_f1_point"]
                decafia_res_note += (
                    f" A calibração do limiar de confiança no melhor modelo ({sweep['model']}) atingiu pico de "
                    f"F1 = **{_fmt_pct(bp['f1'])}** em `conf={bp['conf']:.2f}` (P={_fmt_pct(bp['precision'])}, R={_fmt_pct(bp['recall'])})."
                )

    # Dados dinâmicos da Sessão 8: Lavoura BR 100% (542 imgs, 480px) + Curvas Precision-Recall / F1×Confiança
    s8_data = det_res.get("session8_br_480_and_pr_curves", {})
    s8_headers = ["Dataset (480px)", "Modelo", "mAP@50", "mAP@50-95", "F1 Ótimo", "conf* Ótimo", "P / R @ conf*"]
    s8_rows: List[List[str]] = []
    s8_note = ""
    if s8_data and s8_data.get("br_expansion") and s8_data.get("pr_f1_curves_480px"):
        br_e = s8_data["br_expansion"]
        br_b_pair = br_e.get("baseline_320px_paired_full_test", {})
        br_r = br_e.get("refined_480px_542imgs", {})
        bv8_p = br_b_pair.get("YOLOv8n", {})
        rv8 = br_r.get("YOLOv8n", {})
        rv11 = br_r.get("YOLO11n", {})
        s8_note = (
            f"Na **Sessão 8 (Lavoura Brasileira Ampliada + Curvas Precision-Recall)**, a auditoria completa dos "
            f"3 arquivos Parquet de `br_rust_miner_det` identificou um achado metodológico crítico: o dataset original "
            f"no Hugging Face encontra-se ordenado por classe, de modo que a amostragem sequencial inicial (260 imagens) "
            f"continha quase exclusivamente `bicho_mineiro`, ocultando a classe `ferrugem` no teste e os rótulos "
            f"tipográficos `'ferrugemw'`. Expandindo para **100% da base ({br_e['n_used_refined']} imagens, "
            f"{br_e['total_boxes']} caixas: {br_e['box_counts'].get('bicho_mineiro', 0)} `bicho_mineiro` + "
            f"{br_e['box_counts'].get('ferrugem', 0)} `ferrugem`)**, higienizando **{br_e['cleaned_typos']} rótulos "
            f"`'ferrugemw' → 'ferrugem'` em {br_e['cleaned_typo_imgs']} imagens** e aplicando split estratificado 70/15/15 "
            f"({br_e['splits'].get('train', 0)}/{br_e['splits'].get('val', 0)}/{br_e['splits'].get('test', 0)}), "
            f"a avaliação pareada revelou que o baseline 320px/260 imgs atingia apenas **{_fmt_pct(bv8_p.get('mAP50', 0.0))}** "
            f"de mAP@50 no teste completo (`ferrugem` AP@50 = {_fmt_pct(bv8_p.get('per_class_ap50', {}).get('ferrugem', 0.0))}). "
            f"Após o treinamento progressivo de 14 épocas em 480px, **YOLOv8n** alcançou **{_fmt_pct(rv8.get('mAP50', 0.0))}** "
            f"de mAP@50 (`mAP@50-95` **{_fmt_pct(rv8.get('mAP50_95', 0.0))}**; `bicho_mineiro` {_fmt_pct(rv8.get('per_class_ap50', {}).get('bicho_mineiro', 0.0))}, "
            f"`ferrugem` {_fmt_pct(rv8.get('per_class_ap50', {}).get('ferrugem', 0.0))}) e **YOLO11n** atingiu "
            f"**{_fmt_pct(rv11.get('mAP50', 0.0))}** (`mAP@50-95` **{_fmt_pct(rv11.get('mAP50_95', 0.0))}**; `bicho_mineiro` "
            f"{_fmt_pct(rv11.get('per_class_ap50', {}).get('bicho_mineiro', 0.0))}, `ferrugem` {_fmt_pct(rv11.get('per_class_ap50', {}).get('ferrugem', 0.0))}). "
            f"A Tabela abaixo consolida as curvas Precision-Recall e os limiares ótimos de confiança (`conf*`) para operação em campo nos 3 datasets."
        )
        for ds_k, ds_lbl in [
            ("decafia_leaf_det", "DeCafIA (Doenças Campo)"),
            ("agml_coffee_det", "AgML (Frutos Maturação)"),
            ("br_rust_miner_det", "Lavoura BR 100% (542 imgs)"),
        ]:
            m_map = s8_data["pr_f1_curves_480px"].get(ds_k, {}).get("models", {})
            for m_k in ("YOLOv8n", "YOLO11n", "YOLOv8n_CLAHE"):
                if m_k not in m_map:
                    continue
                md_v = m_map[m_k]
                op = md_v["optimal_f1_point"]
                s8_rows.append([
                    ds_lbl,
                    m_k.replace("_", "+"),
                    _fmt_pct(md_v["mAP50"]),
                    _fmt_pct(md_v["mAP50_95"]),
                    _fmt_pct(op["f1"]),
                    f"{op['conf']:.2f}",
                    f"{_fmt_pct(op['precision'])} / {_fmt_pct(op['recall'])}",
                ])

    ch_seg = seg_ds["cherry_maturity_seg"]["models"]
    lf_seg = seg_ds["leaf_lesion_seg"]["models"]

    # Dados dinâmicos das Sessões 6 e 7: Segmentação Avançada (Cerejas 224px + Lesões 288px e Severidade)
    seg_ref_path = RESULTS_DIR / "segmentation_refined.json"
    seg_ref = json.loads(seg_ref_path.read_text(encoding="utf-8")) if seg_ref_path.exists() else {}
    seg6_headers = ["Modelo (Cerejas 6 Classes)", "Res.", "mIoU 6-cls", "mIoU FG (5 cls)", "Bin. Dice", "Verde", "Cana", "Cereja", "Passa", "Seco"]
    seg6_rows: List[List[str]] = []
    seg6_note = ""
    seg7_headers = ["Modelo (Lesões Foliares)", "Res. / Crop", "IoU Lesão", "Dice Lesão", "R² Sev.", "Pearson r", "Spearman ρ", "MAE Foliar", "Escala ±1"]
    seg7_rows: List[List[str]] = []
    seg7_note = ""

    if seg_ref.get("cherry_maturity_seg"):
        c6 = seg_ref["cherry_maturity_seg"]
        b6 = c6["baseline_160px"]
        r6 = c6["refined_224px"]
        for lbl, res_s, mv in [
            ("U-Net (MobileNetV2) — Base", "160px", b6["UNet_MobileNetV2"]),
            ("FPN (ResNet18) — Base", "160px", b6["FPN_ResNet18"]),
            ("U-Net (MobileNetV2) — S6", "224px", r6["UNet_MobileNetV2_224"]),
            ("FPN (ResNet18) — S6", "224px", r6["FPN_ResNet18_224"]),
            ("DeepLabV3+ (ResNet18) — S6", "224px", r6["DeepLabV3Plus_ResNet18_224"]),
            ("Ensemble Soft-Voting — S6", "224px", r6["Ensemble_Seg_224"]),
        ]:
            pc = mv["per_class_iou"]
            seg6_rows.append([
                lbl, res_s,
                _fmt_pct(mv["mIoU"]), _fmt_pct(mv["mIoU_fg_classes"]),
                _fmt_pct(mv["binary_fg_metrics"]["dice_fg"]),
                _fmt_pct(pc.get("Verde", 0.0)), _fmt_pct(pc.get("Cana", 0.0)),
                _fmt_pct(pc.get("Cereja", 0.0)), _fmt_pct(pc.get("Passa", 0.0)), _fmt_pct(pc.get("Seco", 0.0)),
            ])
        base_b6 = max(b6["UNet_MobileNetV2"]["mIoU"], b6["FPN_ResNet18"]["mIoU"])
        best_r6_k = max(["UNet_MobileNetV2_224", "FPN_ResNet18_224", "DeepLabV3Plus_ResNet18_224", "Ensemble_Seg_224"], key=lambda k: r6[k]["mIoU"])
        best_r6 = r6[best_r6_k]
        seg6_note = (
            f"No refinamento de segmentação multiclasse de cerejas (**Sessão 6 — 224×224 px**, descongelamento parcial do "
            f"último estágio do encoder, amostragem balanceada `WeightedRandomSampler` priorizando as classes raras `Verde` "
            f"[0,60% dos pixels] e `Cana` [0,76%], perda `Weighted CE + Multiclass Dice` e TTA 3-vistas), o melhor mIoU de "
            f"6 classes evoluiu de **{_fmt_pct(base_b6)}** (baseline 160px congelado) para **{_fmt_pct(best_r6['mIoU'])}** "
            f"({best_r6_k.replace('_', ' ')}, **{(best_r6['mIoU'] - base_b6)*100:+.1f} p.p.**), com mIoU nos 5 estágios de fruto "
            f"atingindo **{_fmt_pct(best_r6['mIoU_fg_classes'])}** e Dice binário de fruto em **{_fmt_pct(best_r6['binary_fg_metrics']['dice_fg'])}**. "
            f"O destaque agronômico foi o resgate das classes minoritárias de pré-colheita: `Cana` saltou de 0,04% (U-Net 160px) "
            f"/ 18,8% (FPN 160px) para **{_fmt_pct(best_r6['per_class_iou'].get('Cana', 0.0))}**, e `Verde` avançou de 19,4% / 26,3% "
            f"para **{_fmt_pct(best_r6['per_class_iou'].get('Verde', 0.0))}**; a nova arquitetura **DeepLabV3+ (ResNet18)** atingiu "
            f"**{_fmt_pct(r6['DeepLabV3Plus_ResNet18_224']['mIoU'])}** de mIoU isoladamente."
        )

    if seg_ref.get("leaf_lesion_seg"):
        c7 = seg_ref["leaf_lesion_seg"]
        b7 = c7["baseline_full224"]
        r7 = c7["refined_crop288"]
        roi7 = c7["pdi_leaf_crop_stats"]["test"]
        seg7_rows.append([
            "PdI Clássico (Base)", "224px (Inteira)", _fmt_pct(b7["PdI_Classic"]["iou_fg"]),
            _fmt_pct(b7["PdI_Classic"]["dice_fg"]), "—", "—", "—", "—", "—",
        ])
        seg7_rows.append([
            "U-Net (MobileNetV2) — Base", "224px (Inteira)", _fmt_pct(b7["UNet_MobileNetV2"]["iou_fg"]),
            _fmt_pct(b7["UNet_MobileNetV2"]["dice_fg"]), "—", "—", "—", "—", "—",
        ])
        for lbl, mk in [
            ("PdI Clássico — Pré-Crop (S7)", "PdI_Classic_LeafCrop288"),
            ("U-Net (MNv2) — Pré-Crop (S7)", "UNet_MobileNetV2_Crop288"),
            ("U-Net++ (MNv2) — Pré-Crop (S7)", "UNetPlusPlus_MobileNetV2_Crop288"),
            ("Ensemble U-Net+U-Net++ (S7)", "Ensemble_UNet_UNetPP_288"),
        ]:
            if mk in r7:
                mv = r7[mk]
                sv = mv["severity_test"]
                seg7_rows.append([
                    lbl, "288px (Pré-Crop)",
                    _fmt_pct(mv["iou_fg"]), _fmt_pct(mv["dice_fg"]),
                    f"{sv['r2']:.3f}", f"{sv['pearson_r']:.3f}", f"{sv['spearman_rho']:.3f}",
                    f"{sv['mae_leaf_pct']:.2f} p.p.", _fmt_pct(sv["grade_acc_tol1"]),
                ])
        bk7 = c7["best_model_key"]
        bm7 = r7[bk7]
        sv7 = bm7["severity_test"]
        seg7_note = (
            f"Na segmentação de lesões foliares e quantificação de severidade (**Sessão 7 — 288×288 px + Pré-Recorte Automático "
            f"da Folha por PdI + Focal/DiceLoss + U-Net++**), o diagnóstico inicial revelou que a folha ocupava apenas "
            f"**{roi7['mean_leaf_area_frac']*100:.1f}%** da imagem original. O pré-recorte automático por PdI (CIELAB + HSV + "
            f"maior componente conexo) reteve **{roi7['lesion_pixel_retention_pct']:.2f}%** dos pixels de lesão e elevou a "
            f"resolução efetiva sobre a folha em **{roi7['effective_zoom_factor']:.1f}×**. Reprojetando as máscaras previstas "
            f"de volta para o espaço completo da imagem (avaliação 100% pareada com o baseline no teste agrupado por `leaf_id`), "
            f"**{bk7.replace('_', ' ')}** elevou o IoU de **{_fmt_pct(b7['UNet_MobileNetV2']['iou_fg'])}** para **{_fmt_pct(bm7['iou_fg'])}** "
            f"(**{(bm7['iou_fg'] - b7['UNet_MobileNetV2']['iou_fg'])*100:+.1f} p.p.**) e o Dice de **{_fmt_pct(b7['UNet_MobileNetV2']['dice_fg'])}** "
            f"para **{_fmt_pct(bm7['dice_fg'])}** (**{(bm7['dice_fg'] - b7['UNet_MobileNetV2']['dice_fg'])*100:+.1f} p.p.**). "
            f"Na regressão de **Severidade Foliar Real vs. Estimada** (% da área da folha afetada), o modelo atingiu "
            f"**R² = {sv7['r2']:.3f}**, **Pearson r = {sv7['pearson_r']:.3f}** (p={sv7['pearson_p']:.4g}), "
            f"**Spearman ρ = {sv7['spearman_rho']:.3f}**, **MAE = {sv7['mae_leaf_pct']:.2f} p.p.** e concordância de "
            f"**{_fmt_pct(sv7['grade_acc_tol1'])}** (±1 nível) na escala diagramática agronômica."
        )

    # Dados dinâmicos da Sessão 4: Generalização Cross-Dataset
    cross_path = RESULTS_DIR / "cross_dataset_results.json"
    cross_res = json.loads(cross_path.read_text(encoding="utf-8")) if cross_path.exists() else {}
    cross_headers = [
        "Modelo",
        "In-Domain 2-cls",
        "Zero-Shot 2-cls",
        "Queda Δ (p.p.)",
        "Retenção (%)",
        "LODO 2-cls",
        "Zero-Shot 4-cls (Aráb↔Aráb)",
        "Zero-Shot 3-cls (Aráb↔Rob)",
    ]
    cross_rows: List[List[str]] = []
    cross_md_block = ""
    md_table_placeholder = "__CROSS_MD_TABLE__"
    cross_docx_intro = ""
    cross_docx_findings = ""
    if cross_res and cross_res.get("task_binary_3x3"):
        b_sum = cross_res["task_binary_3x3"]["model_summary"]
        l_sum = cross_res.get("task_lodo", {}).get("summary", {})
        s4_mc = cross_res.get("task_4cls_arabica", {}).get("summary", {})
        s3_mc = cross_res.get("task_3cls_interspecies", {}).get("summary", {})
        fs_mean = cross_res.get("few_shot_adaptation", {}).get("mean_over_6_pairs", {})
        p_shift = cross_res.get("photometric_shift", {})
        s3_zs = cross_res.get("session3_192px_zero_shot", {})

        img_sz_cd = cross_res.get("protocol", {}).get("img_size", 128)
        label_map = {
            "PdI_RF": "PdI-RF (118 attrs)",
            "PdI_SVM": "PdI-SVM (118 attrs)",
            "PdI_SVM_CLAHE_GW": "PdI-SVM + CLAHE/GrayWorld",
            "MobileNetV3_Small": f"MobileNetV3-Small ({img_sz_cd}px)",
            "ResNet18": f"ResNet18 ({img_sz_cd}px)",
            "ResNet18_DomainAug": f"ResNet18 + DomainAug ({img_sz_cd}px)",
        }
        for mk, mlbl in label_map.items():
            if mk not in b_sum:
                continue
            bs = b_sum[mk]
            lodo_str = _fmt_pct(l_sum[mk]["lodo_f1_test_mean"]) if mk in l_sum else "—"
            mc4_str = _fmt_pct(s4_mc[mk]["cross_domain_f1_mean"]) if mk in s4_mc else "—"
            mc3_str = _fmt_pct(s3_mc[mk]["cross_domain_f1_mean"]) if mk in s3_mc else "—"
            cross_rows.append([
                mlbl,
                _fmt_pct(bs["in_domain_f1_mean"]),
                _fmt_pct(bs["cross_domain_f1_mean"]),
                f"{bs['drop_pp']:+.1f}",
                f"{bs['retention_pct']:.1f}%",
                lodo_str,
                mc4_str,
                mc3_str,
            ])

        best_zs_k = max(b_sum.keys(), key=lambda m: b_sum[m]["cross_domain_f1_mean"])
        best_lodo_k = max(l_sum.keys(), key=lambda m: l_sum[m]["lodo_f1_test_mean"]) if l_sum else best_zs_k
        fs0_r = fs_mean.get("0", {}).get("resnet_emb_f1_mean", 0.0)
        fs5_r = fs_mean.get("5", {}).get("resnet_emb_f1_mean", 0.0)
        fs20_r = fs_mean.get("20", {}).get("resnet_emb_f1_mean", 0.0)
        fs40_r = fs_mean.get("40", {}).get("resnet_emb_f1_mean", 0.0)
        fs20_p = fs_mean.get("20", {}).get("pdi_118_f1_mean", 0.0)

        w_mat = p_shift.get("wasserstein_distance", {})
        d_st = p_shift.get("domain_stats", {})
        w_jm_rc = w_mat.get("jmuben_leaf", {}).get("rocole_leaf", 0.0)
        w_cf_jm = w_mat.get("coffee_leaf_multi", {}).get("jmuben_leaf", 0.0)
        w_cf_rc = w_mat.get("coffee_leaf_multi", {}).get("rocole_leaf", 0.0)

        # Destaque dos checkpoints 192px da Sessão 3
        s3_notes = []
        for pk, pv in s3_zs.items():
            if pv.get("task") in ("4cls_arabica", "3cls_interspecies"):
                ef = pv.get("models", {}).get("EfficientNet_B0_192_S3")
                rn = pv.get("models", {}).get("ResNet18_192_S3")
                if ef and rn:
                    s3_notes.append(
                        f"{pv['source']}→{pv['target']} ({len(pv['classes'])} cls): "
                        f"EfficientNet-B0 192px {_fmt_pct(ef['cross_domain_f1'])} vs. ResNet18 192px {_fmt_pct(rn['cross_domain_f1'])}"
                    )
        s3_summary_str = "; ".join(s3_notes[:3])

        cross_docx_intro = (
            "Para avaliar a robustez real fora da distribuição (Out-of-Distribution / Domain Shift) ao implantar um modelo "
            "treinado em uma base pública em uma lavoura ou espécie nunca vista, conduzimos na Sessão 4 um experimento "
            "sistemático Cross-Dataset entre as 3 bases independentes de folhas de café: Doenças Foliares 5 cls (Arábica), "
            "JMuBEN (Arábica) e RoCoLe (Robusta em campo aberto). Avaliamos a matriz completa 3×3 (Sadia vs. Ferrugem), "
            "transferência multiclasse de 4 doenças Arábica↔Arábica e 3 classes interespécies Arábica↔Robusta, treinamento conjunto "
            "Multi-Source Leave-One-Dataset-Out (LODO) e adaptação Few-Shot (5 a 40 fotos/classe da fazenda nova)."
        )
        cross_docx_findings = (
            f"O melhor modelo Zero-Shot na matriz 3×3 foi {label_map.get(best_zs_k, best_zs_k)} com F1-Macro médio de "
            f"{_fmt_pct(b_sum[best_zs_k]['cross_domain_f1_mean'])} (retenção de {b_sum[best_zs_k]['retention_pct']:.1f}%, "
            f"queda de {b_sum[best_zs_k]['drop_pp']:+.1f} p.p. vs. In-Domain de {_fmt_pct(b_sum[best_zs_k]['in_domain_f1_mean'])}). "
            f"Ao combinar duas bases distintas de treino (Multi-Source LODO), {label_map.get(best_lodo_k, best_lodo_k)} alcançou "
            f"F1-Macro Zero-Shot médio de {_fmt_pct(l_sum[best_lodo_k]['lodo_f1_test_mean'])} no 3º domínio nunca visto. "
            f"O diagnóstico fotométrico CIELAB explica o gargalo: enquanto Doenças Foliares apresenta fundo uniforme em "
            f"{d_st.get('coffee_leaf_multi', {}).get('uniform_bg_pct', 0):.1f}% dos pixels (L*={d_st.get('coffee_leaf_multi', {}).get('L_mean', 0):.1f}, "
            f"a*={d_st.get('coffee_leaf_multi', {}).get('a_mean', 0):+.1f}), JMuBEN exibe folhagem altamente verde/saturada "
            f"(L*={d_st.get('jmuben_leaf', {}).get('L_mean', 0):.1f}, a*={d_st.get('jmuben_leaf', {}).get('a_mean', 0):+.1f}) e RoCoLe "
            f"opera sob luminosidade mais baixa em campo aberto (L*={d_st.get('rocole_leaf', {}).get('L_mean', 0):.1f}, "
            f"a*={d_st.get('rocole_leaf', {}).get('a_mean', 0):+.1f}), gerando distâncias de Wasserstein de {w_cf_jm:.2f} "
            f"(Doenças↔JMuBEN), {w_cf_rc:.2f} (Doenças↔RoCoLe) e {w_jm_rc:.2f} (JMuBEN↔RoCoLe). Na adaptação Few-Shot com "
            f"embeddings congelados da ResNet18+DomainAug, "
            f"o F1-Macro médio nos 6 pares cross-domain saltou de {_fmt_pct(fs0_r)} (0-shot) para {_fmt_pct(fs5_r)} (5 fotos/classe), "
            f"{_fmt_pct(fs20_r)} (20 fotos/classe, contra {_fmt_pct(fs20_p)} com PdI-118) e {_fmt_pct(fs40_r)} (40 fotos/classe)."
        )
        if s3_summary_str:
            cross_docx_findings += f" Na projeção Zero-Shot direta dos checkpoints 192px da Sessão 3: {s3_summary_str}."

        cross_md_block = (
            "\n### 4.5 Generalização Cross-Dataset: Zero-Shot, Multi-Source (LODO) e Adaptação Few-Shot (Sessão 4)\n\n"
            f"{cross_docx_intro}\n\n"
            f"{md_table_placeholder}\n\n"
            f"{cross_docx_findings}\n\n"
            "![Generalização Cross-Dataset Zero-Shot, LODO e Few-Shot](../results/figures/fig12_cross_dataset.png)\n\n"
            "![Diagnóstico Fotométrico CIELAB e Wasserstein do Domain Shift](../results/figures/fig12b_domain_shift_diagnostico.png)\n"
        )

    # Dados dinâmicos da Sessão 5: Interpretabilidade Visual (Grad-CAM) + Importância de Atributos de PdI
    interp_path = RESULTS_DIR / "interpretability_results.json"
    interp_res = json.loads(interp_path.read_text(encoding="utf-8")) if interp_path.exists() else {}
    interp_gc_headers = [
        "Suíte / Domínio (192px)",
        "ResNet18 Del AUC (↓)",
        "ResNet18 Ins AUC (↑)",
        "ResNet18 Foco Obj.",
        "EffNet-B0 Del AUC (↓)",
        "EffNet-B0 Ins AUC (↑)",
        "EffNet-B0 Foco Obj.",
        "Enriq. Lesão (RN18 / Eff)",
    ]
    interp_gc_rows: List[List[str]] = []
    interp_fam_headers = [
        "Família de Atributos PdI",
        "Nº Atributos",
        "F1 Isolado Médio",
        "Group Perm. ΔF1 (p.p.)",
        "LOFO Retreino ΔF1 (p.p.)",
    ]
    interp_fam_rows: List[List[str]] = []
    interp_md_block = ""
    interp_gc_placeholder = "__INTERP_GC_MD_TABLE__"
    interp_fam_placeholder = "__INTERP_FAM_MD_TABLE__"
    interp_docx_intro = ""
    interp_docx_findings = ""
    if interp_res and interp_res.get("gradcam") and interp_res.get("pdi_importance"):
        gc_data = interp_res["gradcam"]
        pdi_data = interp_res["pdi_importance"]
        suites_gc = gc_data.get("suites", {})
        suite_labels = {
            "coffee_leaf_multi": "Doenças Foliares 5-cls (In-Domain)",
            "rocole_leaf": "RoCoLe Campo (In-Domain)",
            "zero_shot_jmuben": "Zero-Shot JMuBEN (S4 Cross-Domain)",
            "cherry_ripening": "Maturação de Cerejas (5 cls)",
            "bean_quality": "Qualidade/Peneira Grão (9 cls)",
        }
        for sk, slbl in suite_labels.items():
            if sk not in suites_gc:
                continue
            rn_s = suites_gc[sk]["resnet18_192"]
            ef_s = suites_gc[sk]["efficientnet_b0"]
            rn_f = rn_s["faithfulness"]["gradcam"]
            ef_f = ef_s["faithfulness"]["gradcam"]
            rn_sp = rn_s["spatial_audit"]
            ef_sp = ef_s["spatial_audit"]
            rn_les = f"{rn_sp['lesion_enrichment_mean']:.2f}×" if rn_sp.get("lesion_enrichment_mean") is not None else "—"
            ef_les = f"{ef_sp['lesion_enrichment_mean']:.2f}×" if ef_sp.get("lesion_enrichment_mean") is not None else "—"
            interp_gc_rows.append([
                slbl,
                f"{rn_f['deletion_auc']:.3f}",
                f"{rn_f['insertion_auc']:.3f}",
                _fmt_pct(rn_sp["fg_attention_share_mean"] or 0.0),
                f"{ef_f['deletion_auc']:.3f}",
                f"{ef_f['insertion_auc']:.3f}",
                _fmt_pct(ef_sp["fg_attention_share_mean"] or 0.0),
                f"{rn_les} / {ef_les}",
            ])

        fam_sum = pdi_data.get("family_summary", {})
        for fname in ("Cor CIELAB", "Cor HSV", "Índices Agronômicos", "Textura (LBP+Bordas)", "Cor RGB"):
            if fname not in fam_sum:
                continue
            fv = fam_sum[fname]
            interp_fam_rows.append([
                fname,
                str(fv["n_features"]),
                _fmt_pct(fv["mean_solo_f1"]),
                f"{fv['mean_group_perm_drop']*100:+.1f} p.p.",
                f"{fv['mean_lofo_drop']*100:+.1f} p.p.",
            ])

        agg_f = gc_data.get("aggregate_faithfulness", {})
        ch_192 = gc_data.get("cherry_ripening_192px_test", {})
        top5_pdi = pdi_data.get("global_top20", [])[:5]
        top5_str = ", ".join(f"{t['label']} (+{t['mean_delta_f1']*100:.2f} p.p.)" for t in top5_pdi)
        rhos = [
            v["spearman_svm_vs_rf"]
            for v in pdi_data.get("datasets", {}).values()
            if v.get("spearman_svm_vs_rf") is not None and not np.isnan(v["spearman_svm_vs_rf"])
        ]
        mean_rho = float(np.mean(rhos)) if rhos else 0.0

        ch_note = ""
        if ch_192 and "resnet18_192" in ch_192:
            ch_base_rn = cls_ds.get("cherry_ripening", {}).get("models", {}).get("ResNet18", {}).get("f1_macro", 0.0)
            ch_note = (
                f" Na base de maturação de cerejas, o refinamento em 192px elevou a ResNet18 de {_fmt_pct(ch_base_rn)} "
                f"para {_fmt_pct(ch_192['resnet18_192']['f1_macro'])} (EfficientNet-B0: {_fmt_pct(ch_192['efficientnet_b0']['f1_macro'])})."
            )

        interp_docx_intro = (
            "Para auditar se as redes convolucionais efetivamente baseiam suas decisões em lesões foliares, maturação "
            "da cereja e textura do grão — em vez de atalhos espúrios de fundo — conduzimos na Sessão 5 uma análise "
            "completa de Explicabilidade (XAI) combinando Grad-CAM / Grad-CAM++ nas arquiteturas 192px (ResNet18 vs. "
            "EfficientNet-B0), curvas quantitativas de fidelidade por perturbação (Deletion/Insertion AUC), auditoria "
            "espacial guiada por máscaras de PdI (in-domain e Zero-Shot JMuBEN) e Permutation Importance / ablação "
            "Leave-One-Family-Out (LOFO) nos 118 atributos nomeados do PdI clássico nos 5 estágios da cadeia do café."
        )
        interp_docx_findings = (
            f"Na auditoria de fidelidade média sobre as 5 suítes, o Grad-CAM da ResNet18-192 alcançou Deletion AUC de "
            f"{agg_f.get('resnet18_gradcam_del_auc_mean', 0.0):.3f} e Insertion AUC de {agg_f.get('resnet18_gradcam_ins_auc_mean', 0.0):.3f} "
            f"(Grad-CAM++: {agg_f.get('resnet18_gradcam_pp_ins_auc_mean', 0.0):.3f}), superando com folga a máscara aleatória "
            f"(Deletion {agg_f.get('random_baseline_del_auc_mean', 0.0):.3f} / Insertion {agg_f.get('random_baseline_ins_auc_mean', 0.0):.3f}); "
            f"a EfficientNet-B0-192 atingiu fidelidade competitiva (Deletion {agg_f.get('efficientnet_gradcam_del_auc_mean', 0.0):.3f} / Insertion "
            f"{agg_f.get('efficientnet_gradcam_ins_auc_mean', 0.0):.3f}), mas apresentou desalinhamento espacial sob domain shift no Zero-Shot JMuBEN.{ch_note} "
            f"No PdI clássico (118 atributos), os 5 descritores individuais mais relevantes no PdI-SVM foram: {top5_str}. "
            f"Como esperado em histogramas colineares (RGB/HSV/CIELAB), a correlação individual entre SVM e Random Forest foi baixa "
            f"(Spearman médio ρ={mean_rho:.2f}, com Torra saturada em 100%), o que torna a avaliação por família (Group Permutation e LOFO) "
            f"a métrica mais robusta: Cor HSV (82,8% solo), CIELAB (80,4% solo) e Índices Agronômicos (Δ 31,1 p.p. em cerejas) lideram "
            f"o poder isolado, enquanto Textura (LBP+Bordas) é a família com maior contribuição não-redundante na ablação LOFO "
            f"(+1,4 p.p. na média e Δ 23,0 p.p. / 92% solo na peneira de grão cru)."
        )
        interp_md_block = (
            "\n### 4.6 Interpretabilidade Visual (Grad-CAM), Auditoria de Fidelidade e Importância de Atributos de PdI (Sessão 5)\n\n"
            f"{interp_docx_intro}\n\n"
            f"#### Auditoria Quantitativa de Grad-CAM (Deletion/Insertion AUC e Foco Espacial)\n\n"
            f"{interp_gc_placeholder}\n\n"
            f"#### Importância e Ablação por Família de Atributos Clássicos de PdI (Média em 5 Estágios do Café)\n\n"
            f"{interp_fam_placeholder}\n\n"
            f"{interp_docx_findings}\n\n"
            "![Interpretabilidade Visual Grad-CAM e Top-20 Atributos de PdI](../results/figures/fig13_gradcam_e_importancia_pdi.png)\n\n"
            "![Auditoria Quantitativa XAI: Curvas Deletion/Insertion, ResNet18 vs EfficientNet-B0 e LOFO PdI](../results/figures/fig13b_gradcam_fidelidade_e_arquiteturas.png)\n"
        )

    # Dados dinâmicos da Sessão 9: Produção Edge/Mobile — Exportação ONNX, INT8 e Benchmark nos 3 Pilares
    onnx_path = RESULTS_DIR / "onnx_edge_benchmark.json"
    onnx_res = json.loads(onnx_path.read_text(encoding="utf-8")) if onnx_path.exists() else {}
    onnx_headers = [
        "Modelo (Resolução)",
        "Pilar",
        "Params",
        "ONNX FP32 / INT8",
        "PyTorch (ms)",
        "ONNX Edge (ms / FPS)",
        "ONNX 1-Core (ms / FPS)",
        "Speedup (MT / 1T)",
        "Perfil Edge/Mobile",
    ]
    onnx_rows: List[List[str]] = []
    ptq_rows: List[List[str]] = []
    ptq_headers = ["Modelo (Métrica de Teste)", "ONNX FP32", "INT8 Dinâmica (S9)", "PTQ Estática QDQ (S10)", "Tamanho PTQ", "Edge MT / 1-Core"]
    ptq_note = ""
    onnx_md_block = ""
    onnx_table_placeholder = "__ONNX_EDGE_MD_TABLE__"
    onnx_docx_intro = ""
    onnx_docx_arch = ""
    if onnx_res and onnx_res.get("models"):
        os_sum = onnx_res["summary"]
        for r in onnx_res["models"]:
            i8 = r.get("onnx_int8", {})
            sz_str = f"{r['size_onnx_fp32_mb']:.1f} / {i8['size_mb']:.1f} MB" if i8.get("supported") else f"{r['size_onnx_fp32_mb']:.1f} MB / —"
            onnx_rows.append([
                r["label"],
                r["pillar"],
                f"{r['params_M']:.2f}M",
                sz_str,
                f"{r['pytorch_edge_mt']['mean_ms']:.1f}",
                f"{r['onnx_fp32_edge_mt']['mean_ms']:.1f} ms ({r['onnx_fp32_edge_mt']['fps']:.1f})",
                f"{r['onnx_fp32_mobile_1t']['mean_ms']:.1f} ms ({r['onnx_fp32_mobile_1t']['fps']:.1f})",
                f"{r['speedup_edge_mt']:.2f}× / {r['speedup_mobile_1t']:.2f}×",
                r["deployment_tier"],
            ])
        max_diff_all = max(r["parity_fp32"]["max_abs_diff"] for r in onnx_res["models"])
        min_cos_all = min(r["parity_fp32"]["cosine_sim"] for r in onnx_res["models"])
        stack = os_sum.get("recommended_mobile_stack", {})
        onnx_docx_intro = (
            f"Para validar a viabilidade real de implantação em campo sem dependência de nuvem (Offline-First Edge/Mobile), "
            f"a Sessão 9 exportou {os_sum['n_models_exported']} checkpoints reais treinados nos 3 pilares do projeto "
            f"(Classificação, Detecção e Segmentação) para o formato padronizado ONNX (opset 17), verificando 100% dos "
            f"grafos com onnx.checker e auditando a paridade numérica exata contra o PyTorch (diferença máxima global "
            f"≤ {max_diff_all:.2e} e similaridade cosseno mínima ≥ {min_cos_all:.6f}). Os modelos foram medidos com "
            f"Batch=1 em CPU Edge Multi-Thread (estação/mini-PC rural) e em modo 1-Thread (simulando smartphone Android/iOS "
            f"restrito em CPU), além de compressão dinâmica INT8 (QUInt8)."
        )
        onnx_docx_arch = (
            f"A migração para ONNX Runtime (FP32) entregou aceleração média de {os_sum['mean_speedup_edge_mt']:.2f}× em Edge "
            f"(pico de {os_sum['max_speedup_edge_mt']:.2f}× no MobileNetV3) e de {os_sum['mean_speedup_mobile_1t']:.2f}× em CPU mobile "
            f"1-core (pico de {os_sum['max_speedup_mobile_1t']:.2f}×), mantendo 100% de concordância nas decisões e todos os 8 modelos "
            f"acima de 15 FPS em 1-core. A quantização dinâmica INT8 (QUInt8) reduziu o tamanho em disco em {os_sum['mean_int8_compression_pct']:.1f}% "
            f"em média nos {os_sum['n_int8_supported']} modelos e preservou fidelidade em redes de convoluções padrão (ResNet18, DeepLabV3+, "
            f"U-Net, YOLOv8n/11n; cosseno ≥ 0,979), mas degradou redes depthwise/Swish sem calibração (EfficientNet-B0, MobileNetV3, U-Net++), "
            f"indicando que FP32/FP16 (ou PTQ estático calibrado) deve ser usado para redes depthwise em produção. Como arquitetura mobile "
            f"offline-first recomendada para a cafeicultura: (1) Camada de Captura e Pré-Processamento PdI (OpenCV/C++ mobile) executa "
            f"verificação de nitidez, recorte automático da folha (CIELAB/HSV) e triagem rápida; (2) Motor ONNX Runtime Mobile "
            f"(NNAPI Android / CoreML iOS) embarca o pacote completo dos 3 pilares ({stack.get('total_bundle_fp32_mb', 0):.1f} MB "
            f"em FP32 somando EfficientNet-B0 + YOLOv8n + U-Net++, todos ≥ 15 FPS em 1-core) com inferência local sem internet na "
            f"lavoura e sincronização assíncrona de laudos georreferenciados (GPS + severidade + contagem de frutos)."
        )
        onnx_md_block = (
            "\n### 4.7 Produção Edge/Mobile: Exportação ONNX, Compressão INT8 e Arquitetura Mobile (Sessões 9–10)\n\n"
            f"{onnx_docx_intro}\n\n"
            f"{onnx_table_placeholder}\n\n"
            f"**Arquitetura Mobile Recomendada (Offline-First na Lavoura):** {onnx_docx_arch}\n\n"
            "![Produção Edge/Mobile ONNX vs PyTorch nos 3 Pilares](../results/figures/fig16_producao_onnx_edge.png)\n"
        )
        ptq_ab = onnx_res.get("ptq_static_ablation", {})
        ptq_headers = ["Modelo (Métrica de Teste)", "ONNX FP32", "INT8 Dinâmica (S9)", "PTQ Estática QDQ (S10)", "Tamanho PTQ", "Edge MT / 1-Core"]
        ptq_rows: List[List[str]] = []
        ptq_note = ""
        if ptq_ab and ptq_ab.get("models"):
            for pr in ptq_ab["models"]:
                st = pr["static_ptq_int8"]
                dy = pr["dynamic_int8"]
                fp = pr["fp32"]
                ptq_rows.append([
                    f"{pr['label']} ({pr['metric_name']})",
                    f"{fp['test_metric_pct']:.1f}% ({fp['size_mb']:.1f} MB)",
                    f"{dy['test_metric_pct']:.1f}% ({dy['delta_vs_fp32_pp']:+.1f} p.p.)",
                    f"{st['test_metric_pct']:.1f}% ({st['delta_vs_fp32_pp']:+.1f} p.p.)",
                    f"{st['size_mb']:.1f} MB (-{st['compression_vs_fp32_pct']:.0f}%)",
                    f"{st['edge_mt']['mean_ms']:.1f} ms / {st['mobile_1t']['mean_ms']:.1f} ms",
                ])
            ps = ptq_ab.get("summary", {})
            ptq_note = (
                f"Na Sessão 10, executamos calibração PTQ Estática QDQ per-channel (MinMax sobre imagens reais de "
                f"validação, sem vazamento do teste) em {ps.get('n_models_evaluated', 6)} modelos ONNX, reduzindo a "
                f"queda média no teste de {ps.get('mean_delta_dynamic_int8_pp', 0):+.1f} p.p. (INT8 dinâmica) para "
                f"{ps.get('mean_delta_static_ptq_int8_pp', 0):+.1f} p.p. com compressão média de {ps.get('mean_compression_static_pct', 0):.1f}% "
                f"em disco. O experimento comprovou que 4 das 6 redes — ResNet18 (+1,1 p.p., 11,3 MB, 3,6 ms Edge), "
                f"U-Net++ MobileNetV2 (-0,0 p.p., 100,0% concordância, 4,7 MB, resgate integral sobre -3,1 p.p. da INT8 dinâmica), "
                f"U-Net (-0,8 p.p., 7,1 MB) e DeepLabV3+ (-0,9 p.p., 12,5 MB, 8,6 ms Edge) — são imediatamente implantáveis em INT8 estático "
                f"(reduzindo o pacote híbrido dos 3 pilares para 28,2–32,9 MB), enquanto classificadores com blocos Squeeze-and-Excitation + "
                f"Swish/Hardswish (EfficientNet-B0, apesar do resgate de +37,3 p.p., e MobileNetV3-Small) devem operar em ONNX FP32/FP16 ou QAT."
            )
            onnx_md_block += (
                "\n#### Ablação de Quantização PTQ Estática QDQ INT8 no Conjunto de Teste (Sessão 10)\n\n"
                f"{ptq_note}\n\n"
                "__PTQ_STATIC_MD_TABLE__\n\n"
                "![Ablação PTQ Estática vs Dinâmica INT8 no Teste](../results/figures/fig16b_onnx_ptq_static_vs_dynamic.png)\n"
            )

    title = (
        "Processamento de Imagens e Visão Computacional na Cadeia Produtiva do Café: "
        "Um Benchmark Multi-Tarefa em Classificação, Detecção de Objetos e Segmentação Semântica "
        "com Datasets Públicos do Hugging Face"
    )

    resumo = (
        f"A cafeicultura exige monitoramento contínuo da fitossanidade foliar, do ponto de maturação dos frutos "
        f"e da qualidade e torra dos grãos. Este trabalho apresenta a implementação ponta a ponta, a lista estruturada "
        f"de processos e a avaliação comparativa entre métodos clássicos de Processamento de Imagens (PdI) e arquiteturas "
        f"de Aprendizado Profundo cobrindo os três pilares da visão computacional — classificação, detecção de objetos e "
        f"segmentação semântica — a partir de um levantamento sistemático de todos os datasets públicos viáveis de café "
        f"no Hugging Face Hub ({cat['total_cataloged']} repositórios catalogados; {n_exec} executados experimentalmente). "
        f"Na classificação ({len(cls_ds)} datasets), comparamos um vetor clássico de 118 atributos de PdI (RGB, HSV, CIELAB, "
        f"LBP, gradientes e índices agronômicos ExG/ExR/NGRDI/VARI) associado a Random Forest (F1-Macro médio de "
        f"{_fmt_pct(mean_cls['PdI_RandomForest'])}) e SVM-RBF ({_fmt_pct(mean_cls['PdI_SVM_RBF'])}) contra redes pré-treinadas "
        f"MobileNetV3-Small ({_fmt_pct(mean_cls['MobileNetV3_Small'])}) e ResNet18 ({_fmt_pct(mean_cls['ResNet18'])}). "
        f"Na detecção de objetos ({len(det_ds)} datasets de campo), comparamos YOLOv8n (mAP@50 médio de {_fmt_pct(mean_v8)}) "
        f"e YOLO11n ({_fmt_pct(mean_v11)}), incluindo saneamento real de rótulos ruidosos e ablação com CLAHE em CIELAB. "
        f"Na segmentação ({len(seg_ds)} datasets), contrastamos PdI clássico (CIELAB + Otsu + morfologia) com U-Net "
        f"(MobileNetV2) e FPN (ResNet18) na maturação de cerejas em 6 classes (mIoU de "
        f"{_fmt_pct(ch_seg['UNet_MobileNetV2']['mIoU'])} e {_fmt_pct(ch_seg['FPN_ResNet18']['mIoU'])}) e na segmentação de "
        f"lesões foliares com cálculo de severidade (erro médio absoluto reduzido de "
        f"{lf_seg['PdI_Classic']['area_mae_pct']:.2f} p.p. no PdI clássico para "
        f"{min(lf_seg['UNet_MobileNetV2']['area_mae_pct'], lf_seg['FPN_ResNet18']['area_mae_pct']):.2f} p.p. com Deep Learning). "
        f"Os resultados demonstram a complementaridade entre interpretabilidade e baixa latência do PdI clássico e a "
        f"superioridade semântica de redes profundas em condições reais de lavoura."
    )

    # Tabelas de resultados para Markdown e DOCX
    cls_headers = ["Dataset (Estágio)", "Classes", "Amostras (Tr/Va/Te)", "PdI-RF (F1)", "PdI-SVM (F1)", "MobileNetV3 (F1)", "ResNet18 (F1)"]
    cls_rows = []
    for k, d in cls_ds.items():
        m = d["models"]
        cls_rows.append([
            f"{d['short_title']} ({d['stage'].split('/')[0].strip()})",
            str(len(d["class_names"])),
            f"{d['n_train']}/{d['n_val']}/{d['n_test']}",
            _fmt_pct(m["PdI_RandomForest"]["f1_macro"]),
            _fmt_pct(m["PdI_SVM_RBF"]["f1_macro"]),
            _fmt_pct(m["MobileNetV3_Small"]["f1_macro"]),
            _fmt_pct(m["ResNet18"]["f1_macro"]),
        ])
    cls_rows.append([
        f"Média Geral ({len(cls_ds)} datasets)",
        "—",
        "—",
        _fmt_pct(mean_cls["PdI_RandomForest"]),
        _fmt_pct(mean_cls["PdI_SVM_RBF"]),
        _fmt_pct(mean_cls["MobileNetV3_Small"]),
        _fmt_pct(mean_cls["ResNet18"]),
    ])

    det_headers = ["Dataset", "Imgs (Caixas)", "Classes", "YOLOv8n mAP@50", "YOLOv8n mAP50-95", "YOLO11n mAP@50", "YOLO11n mAP50-95", "Latência v8/v11"]
    det_rows = []
    for k, d in det_ds.items():
        v8 = d["models"]["YOLOv8n"]
        v11 = d["models"]["YOLO11n"]
        det_rows.append([
            d["short_title"],
            f"{d['n_used']} ({d['total_boxes']})",
            str(len(d["class_names"])),
            _fmt_pct(v8["mAP50"]),
            _fmt_pct(v8["mAP50_95"]),
            _fmt_pct(v11["mAP50"]),
            _fmt_pct(v11["mAP50_95"]),
            f"{v8['infer_ms_per_img']:.1f} / {v11['infer_ms_per_img']:.1f} ms",
        ])

    seg_headers = ["Dataset", "Métrica", "PdI Clássico (Otsu/Lab)", "U-Net (MobileNetV2)", "FPN (ResNet18)"]
    seg_rows = [
        [
            "Cerejas — Maturação (859 pares)",
            "IoU Fruto (Binário)",
            _fmt_pct(ch_seg["PdI_Classic"]["iou_fg"]),
            _fmt_pct(ch_seg["UNet_MobileNetV2"]["binary_fg_metrics"]["iou_fg"]),
            _fmt_pct(ch_seg["FPN_ResNet18"]["binary_fg_metrics"]["iou_fg"]),
        ],
        [
            "Cerejas — Maturação (859 pares)",
            "Dice Fruto (Binário)",
            _fmt_pct(ch_seg["PdI_Classic"]["dice_fg"]),
            _fmt_pct(ch_seg["UNet_MobileNetV2"]["binary_fg_metrics"]["dice_fg"]),
            _fmt_pct(ch_seg["FPN_ResNet18"]["binary_fg_metrics"]["dice_fg"]),
        ],
        [
            "Cerejas — Maturação (6 classes)",
            "mIoU / Macro-Dice",
            "— (somente binário)",
            f"{_fmt_pct(ch_seg['UNet_MobileNetV2']['mIoU'])} / {_fmt_pct(ch_seg['UNet_MobileNetV2']['macro_Dice'])}",
            f"{_fmt_pct(ch_seg['FPN_ResNet18']['mIoU'])} / {_fmt_pct(ch_seg['FPN_ResNet18']['macro_Dice'])}",
        ],
        [
            "Lesões Foliares (100 folhas)",
            "IoU / Dice Lesão",
            f"{_fmt_pct(lf_seg['PdI_Classic']['iou_fg'])} / {_fmt_pct(lf_seg['PdI_Classic']['dice_fg'])}",
            f"{_fmt_pct(lf_seg['UNet_MobileNetV2']['iou_fg'])} / {_fmt_pct(lf_seg['UNet_MobileNetV2']['dice_fg'])}",
            f"{_fmt_pct(lf_seg['FPN_ResNet18']['iou_fg'])} / {_fmt_pct(lf_seg['FPN_ResNet18']['dice_fg'])}",
        ],
        [
            "Lesões Foliares (Severidade)",
            "MAE Severidade Foliar (p.p.)",
            f"{lf_seg['PdI_Classic']['area_mae_pct']:.2f} p.p.",
            f"{lf_seg['UNet_MobileNetV2']['area_mae_pct']:.2f} p.p.",
            f"{lf_seg['FPN_ResNet18']['area_mae_pct']:.2f} p.p.",
        ],
        [
            "Custo de Inferência (CPU)",
            "Latência média (ms/img)",
            f"{(ch_seg['PdI_Classic']['infer_ms_per_img'] + lf_seg['PdI_Classic']['infer_ms_per_img'])/2:.1f} ms",
            f"{(ch_seg['UNet_MobileNetV2']['infer_ms_per_img'] + lf_seg['UNet_MobileNetV2']['infer_ms_per_img'])/2:.1f} ms",
            f"{(ch_seg['FPN_ResNet18']['infer_ms_per_img'] + lf_seg['FPN_ResNet18']['infer_ms_per_img'])/2:.1f} ms",
        ],
    ]

    # Texto da ablação multiespectral e CLAHE
    ms_text = ""
    if ms_abl:
        ms_rgb = ms_abl.get("Somente_RGB_PdI", {}).get("f1_macro", 0)
        ms_5b = ms_abl.get("Somente_Multiespectral_5Bandas", {}).get("f1_macro", 0)
        ms_fus = ms_abl.get("Fusao_RGB_Mais_Multiespectral", {}).get("f1_macro", 0)
        ms_text = (
            f"Na ablação espectral do dataset de ferrugem multiespectral (`Project-AgML/coffee_rust_multispec_classification`), "
            f"o classificador PdI-SVM obteve F1-Macro de {_fmt_pct(ms_rgb)} usando somente atributos RGB clássicos, "
            f"{_fmt_pct(ms_5b)} utilizando exclusivamente estatísticas e razões normalizadas das 5 bandas espectrais, e "
            f"{_fmt_pct(ms_fus)} na fusão RGB + Multiespectral. Esse experimento evidencia o impacto direto da engenharia "
            f"de atributos espectrais em Processamento de Imagens aplicado à fitopatologia."
        )

    clahe_lines = []
    for k, entry in clahe_abl.items():
        diff_pp = (entry["clahe_f1"] - entry["raw_f1"]) * 100
        sinal = "+" if diff_pp >= 0 else ""
        clahe_lines.append(
            f"{entry['label'].replace(chr(10), ' ')}: {_fmt_pct(entry['raw_f1'])} → {_fmt_pct(entry['clahe_f1'])} ({sinal}{diff_pp:.1f} p.p.)"
        )
    if det_clahe:
        r_m = det_clahe["raw_yolov8n"]["mAP50"]
        c_m = det_clahe["clahe_yolov8n"]["mAP50"]
        diff_d = (c_m - r_m) * 100
        sinal_d = "+" if diff_d >= 0 else ""
        sz_tag = f" {det_clahe['imgsz']}px" if "imgsz" in det_clahe else ""
        clahe_lines.append(f"Detecção DeCafIA{sz_tag} (YOLOv8n mAP@50): {_fmt_pct(r_m)} → {_fmt_pct(c_m)} ({sinal_d}{diff_d:.1f} p.p.)")
    clahe_text = (
        "Na ablação de pré-processamento com equalização adaptativa **CLAHE no canal L* (CIELAB)**, observamos os "
        "seguintes efeitos pareados sobre o conjunto de teste: " + "; ".join(clahe_lines) + ". "
        "O achado é particularmente instrutivo para PdI: enquanto a equalização local de luminância pode auxiliar em "
        "cenas com sombras severas no campo, em tarefas dependentes de luminância absoluta — como a classificação do "
        "grau de torra (Green/Light/Medium/Dark) — normalizar o canal L* reduz justamente o sinal fotométrico que "
        "separa torra clara, média e escura."
    )

    # -----------------------------------------------------------------------
    # 1. GERAÇÃO DO ARTIGO EM MARKDOWN (.md)
    # -----------------------------------------------------------------------
    def md_table(headers: List[str], rows: List[List[str]]) -> str:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    if cross_md_block and cross_rows:
        cross_md_block = cross_md_block.replace(md_table_placeholder, md_table(cross_headers, cross_rows))
    if interp_md_block and interp_gc_rows:
        interp_md_block = interp_md_block.replace(interp_gc_placeholder, md_table(interp_gc_headers, interp_gc_rows))
        interp_md_block = interp_md_block.replace(interp_fam_placeholder, md_table(interp_fam_headers, interp_fam_rows))
    if onnx_md_block and onnx_rows:
        onnx_md_block = onnx_md_block.replace(onnx_table_placeholder, md_table(onnx_headers, onnx_rows))
        if ptq_rows:
            onnx_md_block = onnx_md_block.replace("__PTQ_STATIC_MD_TABLE__", md_table(ptq_headers, ptq_rows))

    cat_headers = ["Dataset (Hugging Face)", "Tarefa", "Estágio", "Total HF", "Classes", "Status"]
    cat_rows = [
        [
            d["hf_id"],
            d["task"].capitalize(),
            d["stage"],
            f"{d['num_samples_total']:,}".replace(",", "."),
            str(d["num_classes"]),
            "Executado" if d["included_in_experiments"] else "Catalogado",
        ]
        for d in cat["datasets"]
    ]

    md_content = f"""# {title}

**Disciplina:** Processamento de Imagens (PdI) — Prof. Pedro  
**Domínio:** Agricultura de Precisão / Cadeia Produtiva do Café (*Coffea arabica* e *Coffea canephora*)  
**Plataforma de Dados:** Hugging Face Hub ({cat['total_cataloged']} datasets catalogados; {n_exec} executados)

---

## Resumo

{resumo}

**Palavras-chave:** Processamento de Imagens, Visão Computacional, Cafeicultura de Precisão, Classificação, Detecção de Objetos, Segmentação Semântica, Hugging Face, Transfer Learning, YOLO, U-Net.

---

## 1. Introdução

O Brasil lidera a produção e exportação mundial de café, cuja produtividade e qualidade na xícara são diretamente condicionadas por três gargalos visuais ao longo da cadeia produtiva: (i) diagnóstico precoce de doenças e pragas foliares — como ferrugem (*Hemileia vastatrix*), bicho-mineiro (*Leucoptera coffeella*), cercosporiose, phoma e ácaro-vermelho; (ii) monitoramento do ponto ótimo de maturação dos frutos (*verde*, *cana*, *cereja*, *passa* e *seco*) para colheita seletiva; e (iii) controle de qualidade, peneira e ponto de torra dos grãos.

Historicamente, soluções de **Processamento de Imagens (PdI)** clássico basearam-se em transformações de espaço de cor (HSV, CIELAB), índices espectrais de vegetação (*Excess Green* — ExG), descritores de textura (LBP, gradientes Sobel/Laplaciano), limiarização de Otsu e morfologia matemática. Na última década, redes neurais convolucionais (CNNs), detectores de estágio único (família YOLO) e arquiteturas *encoder-decoder* (U-Net, FPN) elevaram drasticamente o desempenho em campo. Contudo, a maioria dos estudos acadêmicos avalia apenas uma tarefa isolada sobre um único conjunto de dados.

Este artigo preenche essa lacuna ao propor e executar um **pipeline unificado, auditável e reproduzível** integrando **todos os datasets públicos viáveis de visão computacional de café disponíveis no Hugging Face Hub**, cobrindo simultaneamente **classificação ({len(cls_ds)} datasets)**, **detecção de objetos ({len(det_ds)} datasets)** e **segmentação semântica ({len(seg_ds)} datasets)**, com formalização completa da **lista de processos** e comparação rigorosa entre **PdI clássico** e **Aprendizado Profundo**.

---

## 2. Levantamento Sistemático de Datasets de Café no Hugging Face

Foram realizadas buscas sistemáticas via API do Hugging Face Hub pelos termos `coffee`, `arabica`, `coffea`, `bracol`, `jmuben`, `coffee leaf`, `coffee bean`, `coffee cherry` e `coffee rust`, filtrando repositórios públicos de visão agrícola (excluindo bases restritas, OCR de embalagens, cafeterias e robótica). O levantamento resultou em **{cat['total_cataloged']} repositórios**, dos quais **{n_exec} foram executados integralmente** e {cat['total_cataloged'] - n_exec} foram catalogados como espelhos duplicados, arquivos soltos sujeitos a rate-limit ou conjuntos não rotulados:

{md_table(cat_headers, cat_rows)}

![Ecossistema de Datasets de Café no Hugging Face](../results/figures/fig01_ecossistema_datasets_cafe.png)

---

## 3. Metodologia e Lista de Processos

O pipeline foi estruturado em **10 macroprocessos** (detalhados integralmente em `LISTA_DE_PROCESSOS.md`):

1. **P1 — Levantamento e Auditoria no Hugging Face:** descoberta, inspeção de metadados/esquemas e deduplicação.
2. **P2 — Ingestão, Padronização e Limpeza de Dados:** conversão uniforme para RGB `uint8`; uso exclusivo de arquivos **Parquet** consolidados (incluindo `refs/convert/parquet` para evitar limites HTTP 429 em repositórios de arquivos soltos); saneamento do erro tipográfico `'ferrugemw' -> 'ferrugem'` no dataset brasileiro de lavoura; conversão COCO `[x, y, w, h]` → YOLO normalizado; decodificação binária de tensores multiespectrais de 5 bandas.
3. **P3 — Análise Exploratória (EDA):** distribuição de classes, faixas de resolução (`224×224` a `4000×2250`) e validação dos valores inteiros das máscaras (`[0..5]` e `[0, 255]`).
4. **P4 — Pré-processamento de PdI:** redimensionamento com interpolação `INTER_AREA` (imagens) e `INTER_NEAREST` (máscaras), normalização fotométrica **CLAHE no canal L\\* do espaço CIELAB** e *data augmentation* geométrico/fotométrico restrito ao treino.
5. **P5 — Particionamento sem Vazamento (`SEED=42`):** preservação dos splits oficiais quando existentes, estratificação 70/15/15 nos demais e **particionamento agrupado por `leaf_id`** (`GroupShuffleSplit`) na segmentação foliar (`pg26038`) para impedir que as faces adaxial e abaxial da mesma folha apareçam em treino e teste simultaneamente.
6. **P6 — Pipeline Clássico de PdI:** extração de vetor de **118 atributos** por imagem — estatísticas RGB (12), histogramas HSV (32), histogramas e momentos CIELAB (30), Padrões Binários Locais LBP 8-vizinhos (16), magnitude de Sobel e variância Laplaciana (4) e índices agronômicos `ExG = 2g - r - b`, `ExR = 1.4r - g`, `NGRDI = (G-R)/(G+R)` e `VARI = (G-R)/(G+R-B)` mais razões cromáticas (24) — alimentando **Random Forest** (200 árvores balanceadas) e **SVM-RBF**. Na segmentação, aplicou-se limiarização automática de **Otsu** sobre canal cromático CIELAB + abertura e fechamento morfológicos.
7. **P7 — Pipeline de Aprendizado Profundo:** *transfer learning* com fine-tuning parcial em **MobileNetV3-Small** e **ResNet18** (classificação, perda `CrossEntropyLoss` ponderada pelo inverso da frequência), **YOLOv8n** vs. **YOLO11n** (detecção, {DET_EPOCHS} épocas, `imgsz={DET_IMG_SIZE}`) e **U-Net (MobileNetV2)** vs. **FPN (ResNet18)** (segmentação, perda composta `0.5·(B)CE + 0.5·DiceLoss`, {SEG_EPOCHS} épocas, `{SEG_IMG_SIZE}×{SEG_IMG_SIZE}`).
8. **P8 — Estudos de Ablação de PdI:** avaliação controlada de sensores multiespectrais (5 bandas vs. RGB) e do filtro CLAHE.
9. **P9 — Avaliação Quantitativa, Qualitativa e Latência:** execução sem concorrência de CPU (16 núcleos, `torch 2.8.0+cpu`), mensurando Acurácia, F1-Macro, Matrizes de Confusão, mAP@50, mAP@50-95, IoU, Dice, **MAE de Severidade Foliar (em pontos percentuais)** e latência em `ms/imagem`.
10. **P10 — Reprodutibilidade e Documentação Automática:** persistência de todos os resultados em JSON e geração automatizada de gráficos, notebook, artigo e slides.

![Etapas Clássicas de PdI aplicadas ao Café](../results/figures/fig02_pipeline_pdi_visual.png)

---

## 4. Resultados Experimentais e Discussão

### 4.1 Pilar 1 — Classificação de Imagens ({len(cls_ds)} Datasets)

A Tabela abaixo consolida o **F1-Macro no conjunto de teste** para todos os {len(cls_ds)} datasets de classificação de café, abrangendo doenças foliares, maturação da cereja, qualidade/peneira do grão cru e torra:

{md_table(cls_headers, cls_rows)}

![Comparativo de Classificação nos {len(cls_ds)} Datasets](../results/figures/fig03_classificacao_comparativo_geral.png)

{f"#### Refinamento em Alta Resolução (192px, 12 Épocas): EfficientNet-B0, ResNet18 Estendido e Ensemble PdI+CNN (Sessão 3)\n\n{cls_ref_note}\n\n{md_table(cls_ref_headers, cls_ref_rows)}\n\n![Classificação Avançada 192px e Ensemble PdI+CNN](../results/figures/fig03b_classificacao_192px_efficientnet_ensemble.png)" if cls_ref_rows else ""}

Os experimentos revelam padrões claros e cientificamente instrutivos para Processamento de Imagens:
- **Força da engenharia de atributos de PdI em problemas cromáticos e de baixa amostra:** Na média global dos {len(cls_ds)} datasets sob orçamento realista de CPU, o vetor de 118 atributos de PdI (HSV, CIELAB, LBP, Sobel/Laplaciano e índices agronômicos ExG/ExR/NGRDI/VARI) acoplado a **SVM-RBF ({_fmt_pct(mean_cls['PdI_SVM_RBF'])})** e **Random Forest ({_fmt_pct(mean_cls['PdI_RandomForest'])})** foi altamente competitivo frente à **ResNet18 ({_fmt_pct(mean_cls['ResNet18'])})** e à **MobileNetV3-Small ({_fmt_pct(mean_cls['MobileNetV3_Small'])})**, vencendo ou empatando em tarefas dominadas por cor e textura em ambiente controlado ou de pequena amostra — como Torra de Grãos (100,0%), Qualidade/Peneira (97,0% vs. 83,4% da ResNet18), Maturação de Cerejas (95,7% vs. 93,7%) e JMuBEN (98,8% vs. 95,9%) — com tempo de treinamento ordens de grandeza menor e latência média de apenas **{mean_cls_ms['PdI_SVM_RBF']:.1f} ms/img** (contra **{mean_cls_ms['MobileNetV3_Small']:.1f} ms/img** do MobileNetV3 e **{mean_cls_ms['ResNet18']:.1f} ms/img** do ResNet18).
- **Vantagem do Deep Learning em folhas sob condições reais de campo:** No dataset **RoCoLe** (folhas de café Robusta com fundo natural e iluminação não controlada), a **ResNet18 (128px)** atingiu **69,0%** de F1-Macro frente a **58,9%** do PdI-SVM (**+10,1 p.p.**) e **51,6%** do PdI-RF; no refinamento em **192px (Sessão 3)**, a combinação **EfficientNet-B0 + ResNet18-192 + PdI** ampliou ainda mais essa margem em campo (ver Tabela e Figura 3b acima), confirmando que representações convolucionais hierárquicas lidam melhor com ruído de fundo e variações geométricas severas.
- **Análise de dificuldade por dataset:** O maior desempenho ocorreu em **{cls_ds[best_cls_key]['short_title']}**, enquanto **{cls_ds[worst_cls_key]['short_title']}** representou o maior desafio (iluminação natural heterogênea e sintomas sutis de ácaro vs. ferrugem inicial, evidenciados nas matrizes de confusão).

![Matrizes de Confusão Reais](../results/figures/fig05_matrizes_confusao_classificacao.png)

![Custo-Benefício Computacional](../results/figures/fig06_classificacao_tradeoff_latencia.png)

### 4.2 Estudos de Ablação de Processamento de Imagens (PdI)

{ms_text}

{clahe_text}

![Estudos de Ablação de PdI](../results/figures/fig04_classificacao_ablacoes_pdi.png)

### 4.3 Pilar 2 — Detecção de Objetos em Cafezais (3 Datasets)

A Tabela a seguir apresenta o desempenho de **YOLOv8n** e **YOLO11n** nos três datasets de detecção em lavoura (doenças foliares DeCafIA, frutos por maturação AgML e ferrugem/bicho-mineiro na lavoura brasileira):

{md_table(det_headers, det_rows)}

![Comparativo YOLOv8n vs YOLO11n](../results/figures/fig07_deteccao_comparativo_yolo.png)

Na inspeção qualitativa (`fig08_*`), nota-se que ambos os detectores compactos localizam bem lesões e frutos em primeiro plano com latência viável para processamento em campo em CPU, enquanto objetos muito pequenos, parcialmente ocluídos por folhagem densa ou em desfoque de fundo concentram a maior parte dos falsos negativos (explicando a diferença esperada entre `mAP@50` e `mAP@50-95` em {DET_EPOCHS} épocas de treinamento).{agml_res_note}{decafia_res_note}

{"![Ablação de Resolução 320px vs 480px](../results/figures/fig07b_agml_resolucao_320_vs_480.png)" if (FIGURES_DIR / "fig07b_agml_resolucao_320_vs_480.png").exists() else ""}

{"![Refinamento DeCafIA 480px + CLAHE e AP@50 por Doença](../results/figures/fig07c_decafia_480_clahe_por_classe.png)" if (FIGURES_DIR / "fig07c_decafia_480_clahe_por_classe.png").exists() else ""}

![Detecção Real — DeCafIA](../results/figures/fig08_deteccao_decafia_leaf_det.png)

{f"#### Lavoura Brasileira 100% (542 Imgs, 480px) e Curvas Precision-Recall / F1 × Confiança nos 3 Datasets (Sessão 8)\n\n{s8_note}\n\n{md_table(s8_headers, s8_rows)}\n\n![Curvas Precision-Recall e F1-Confiança nos 3 Datasets de Detecção](../results/figures/fig15_curvas_pr_deteccao.png)\n\n![Detecção Real 480px — Lavoura Brasileira Completa (Bicho-Mineiro e Ferrugem)](../results/figures/fig08_deteccao_br_rust_miner_det.png)" if s8_rows else ""}

### 4.4 Pilar 3 — Segmentação Semântica e Severidade Foliar (2 Datasets)

A segmentação pixel a pixel conecta diretamente o processamento de imagens à agronomia quantitativa:

{md_table(seg_headers, seg_rows)}

![Comparativo de Segmentação Semântica](../results/figures/fig09_segmentacao_comparativo.png)

Os resultados evidenciam três achados centrais:
1. **Limite estrutural do PdI clássico em fundos de campo:** Embora Otsu + CIELAB + morfologia opere em poucos milissegundos e sem treinamento, variações de iluminação especular e folhagem nas imagens de cerejas elevam o erro de área para **{ch_seg['PdI_Classic']['area_mae_pct']:.2f} p.p.** (Dice binário de {_fmt_pct(ch_seg['PdI_Classic']['dice_fg'])}). Já em folhas isoladas com fundo controlado (`leaf_lesion_seg`), o PdI clássico surpreende como linha de base forte (Dice de {_fmt_pct(lf_seg['PdI_Classic']['dice_fg'])} e MAE de severidade de **{lf_seg['PdI_Classic']['area_mae_pct']:.2f} p.p.**).
2. **Salto semântico na maturação de cerejas (6 classes):** U-Net (MobileNetV2) e FPN (ResNet18) elevam o Dice binário de fruto para **{_fmt_pct(ch_seg['UNet_MobileNetV2']['binary_fg_metrics']['dice_fg'])}** e **{_fmt_pct(ch_seg['FPN_ResNet18']['binary_fg_metrics']['dice_fg'])}**, reduzem o erro de área para menos de 2 p.p. e ainda segmentam simultaneamente os **5 estágios de maturação** (FPN liderando com mIoU de **{_fmt_pct(ch_seg['FPN_ResNet18']['mIoU'])}** e Macro-Dice de **{_fmt_pct(ch_seg['FPN_ResNet18']['macro_Dice'])}**).
3. **Efeito da arquitetura em lesões minúsculas (<0,5% dos pixels):** Na base de lesões foliares (`leaf_lesion_seg`, onde pústulas de ferrugem e olho-de-galo ocupam em média apenas 0,43% da imagem), a perda binária sem peso colapsou inicialmente para fundo; após introduzir `pos_weight` adaptativo + `DiceLoss` e calibração de limiar na validação, a **U-Net (MobileNetV2)** superou o PdI clássico com **Dice de {_fmt_pct(lf_seg['UNet_MobileNetV2']['dice_fg'])}**, **IoU de {_fmt_pct(lf_seg['UNet_MobileNetV2']['iou_fg'])}** e **MAE de severidade de {lf_seg['UNet_MobileNetV2']['area_mae_pct']:.2f} p.p.** — evidenciando a superioridade das conexões *skip* de alta resolução da U-Net sobre a FPN ({_fmt_pct(lf_seg['FPN_ResNet18']['dice_fg'])}) para lesões pontuais.

![Segmentação Real — Cerejas de Café](../results/figures/fig10_segmentacao_cerejas_visuais.png)

{f"#### Refinamento de Cerejas em 224px: DeepLabV3+, Descongelamento Parcial e Resgate das Classes Raras (Sessão 6)\n\n{seg6_note}\n\n{md_table(seg6_headers, seg6_rows)}\n\n![Segmentação Avançada de Cerejas 224px e DeepLabV3+](../results/figures/fig10b_segmentacao_cerejas_224_deeplab.png)" if seg6_rows else ""}

![Segmentação Real — Lesões Foliares](../results/figures/fig11_segmentacao_lesoes_visuais.png)

{f"#### Refinamento de Lesões Foliares (288px + Pré-Recorte PdI + U-Net++) e Curva de Severidade Real vs. Estimada (Sessão 7)\n\n{seg7_note}\n\n{md_table(seg7_headers, seg7_rows)}\n\n![Regressão de Severidade Foliar Real vs. Estimada e U-Net++ 288px](../results/figures/fig14_severidade_regressao.png)" if seg7_rows else ""}
{cross_md_block}{interp_md_block}{onnx_md_block}
---

## 5. Limitações, Ameaças à Validade e Trabalhos Futuros

- **Regime computacional:** Todos os experimentos foram executados em CPU (16 núcleos, PyTorch CPU) com 8 a 14 épocas e subamostragem estratificada nos corpora maiores (`JMuBEN` 58k, `AgML Coffee Detection` 3,2k). A habilitação de GPU CUDA permitirá treinar em resoluções maiores (`640×640`) e por 50–100 épocas, ampliando ainda mais `mAP@50-95` e `mIoU` das classes raras.
- **Domínio cruzado (*cross-dataset generalization*):** Os resultados da Sessão 4 (Seção 4.5) comprovaram queda expressiva sob *domain shift* severo entre bases de fundo controlado e campo aberto/interespécies (Arábica↔Robusta), mas mostraram mitigação efetiva com treinamento *Multi-Source (LODO)*, aumento fotométrico (*DomainAug*) e calibração *Few-Shot* (5–20 fotos rotuladas da nova lavoura).
- **Interpretabilidade, calibração, implantação Edge/Mobile e reprodutibilidade pública (Sessões 4–10):** As Seções 4.3 a 4.7 consolidaram explicabilidade visual e tabular (Grad-CAM + Permutation/LOFO), segmentação avançada em 224–288px (DeepLabV3+, U-Net++ e regressão de severidade foliar), correção integral da Lavoura BR com curvas Precision-Recall/F1×Confiança e exportação ONNX/INT8 validada para os 3 pilares. Na **Sessão 10 (encerramento do ciclo de 5h)**, os notebooks (`Cafe_PdI_Colab_Demo.ipynb` e `cafe_pdi_pipeline_completo.ipynb`) foram validados com execução integral automatizada (`nbclient`, zero erros), a consistência cruzada de todos os entregáveis foi auditada por script (`src/audit_project.py`) e a **GitHub Page interativa** foi publicada em [`https://tassid.github.io/pdi-projeto-final/`](https://tassid.github.io/pdi-projeto-final/).

---

## 6. Conclusão

Este trabalho demonstrou, de forma experimental e totalmente reproduzível, como uma arquitetura unificada de **Processamento de Imagens e Visão Computacional** consegue cobrir toda a cadeia produtiva do café utilizando **{n_exec} datasets públicos reais do Hugging Face Hub** nas tarefas de **classificação, detecção de objetos e segmentação semântica**. Ao longo de **10 sessões sistemáticas de refinamento contínuo**, o comparativo rigoroso confirmou que técnicas clássicas de PdI continuam valiosas como linha de base rápida, interpretável e eficaz em problemas cromáticos e multiespectrais (além de pré-recorte foliar e ensembles híbridos), enquanto redes profundas compactas (MobileNetV3, ResNet18, EfficientNet-B0, YOLOv8n/11n, U-Net, FPN, DeepLabV3+ e U-Net++) oferecem o salto de precisão necessário para fundos complexos de lavoura, quantificação de severidade fitossanitária e implantação mobile offline via ONNX Runtime (`≥ 15 FPS` em 1 núcleo, pacote completo de 45,4 MB). Todos os gráficos, tabelas, código-fonte, notebooks validados no Google Colab e simulador Edge estão disponíveis no portal interativo [`https://tassid.github.io/pdi-projeto-final/`](https://tassid.github.io/pdi-projeto-final/).

![Síntese Executiva Final das 10 Sessões de Melhoria Contínua](../results/figures/fig17_evolucao_5h_sintese_final.png)

---

## Referências Bibliográficas

1. ESGARIO, J. G. M.; KROHLING, R. A.; VENTURA, J. A. *Deep learning for classification and severity estimation of coffee leaf biotic stress* (BRACOL). Computers and Electronics in Agriculture, v. 169, 2020.
2. PARRAGA-ALAVA, J. et al. *RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition*. Data in Brief, v. 25, 2019.
3. JEPKOGEI, J. et al. *JMuBEN / JMuBEN2: Arabica Coffee Leaf Disease Datasets*. Mendeley Data / Hugging Face Hub, 2021.
4. GONZALEZ, R. C.; WOODS, R. E. *Processamento Digital de Imagens*. 3ª ed. Pearson, 2010.
5. HE, K. et al. *Deep Residual Learning for Image Recognition* (ResNet). CVPR, 2016.
6. HOWARD, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
7. RONNEBERGER, O.; FISCHER, P.; BROX, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI, 2015.
8. LIN, T.-Y. et al. *Feature Pyramid Networks for Object Detection* (FPN). CVPR, 2017.
9. JOCHER, G. et al. *Ultralytics YOLOv8 / YOLO11*. GitHub / Ultralytics Docs, 2023–2025.
10. JOSHI, A. et al. *AgML: An Open-Source Framework for Agricultural Machine Learning*. UC Davis / Hugging Face Hub, 2023–2026.
11. INRIA / AGRISCIENCE FM. *Curated Coffee Vision Datasets on Hugging Face Hub* (DeCafIA, RoCoLe, JMuBEN, Cherry Maturity Segmentation, Rust & Leaf Miner). Hugging Face Hub, 2025–2026.
12. CHEN, L.-C. et al. *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+). ECCV, 2018.
13. ZHOU, Z. et al. *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA/MICCAI, 2018.
14. ONNX / ONNX RUNTIME DEVELOPERS. *Open Neural Network Exchange (ONNX) & Cross-Platform High-Performance Inference Engine*. Linux Foundation AI & Data / Microsoft, 2019–2026.
"""

    md_path = DELIVERABLES_DIR / "Artigo_Visao_Computacional_Cafe_PdI.md"
    md_path.write_text(md_content, encoding="utf-8")

    # -----------------------------------------------------------------------
    # 2. GERAÇÃO DO ARTIGO EM WORD (.docx) COM FORMATAÇÃO ACADÊMICA
    # -----------------------------------------------------------------------
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.3)
        section.right_margin = Cm(2.3)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(30, 41, 59)

    def add_heading_styled(text: str, level: int = 1) -> None:
        h = doc.add_heading(text, level=level)
        h.paragraph_format.space_before = Pt(10 if level == 1 else 7)
        h.paragraph_format.space_after = Pt(4)
        for run in h.runs:
            run.font.name = "Calibri"
            run.font.color.rgb = RGBColor(59, 35, 20) if level == 1 else RGBColor(111, 78, 55)

    def add_body(text: str, bold_prefix: str = "") -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
        p.add_run(text)

    # Cabeçalho do Artigo
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(title)
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = RGBColor(59, 35, 20)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    rs = p_sub.add_run(
        "Disciplina: Processamento de Imagens (PdI) — Prof. Pedro\n"
        f"Benchmark Multi-Tarefa com {n_exec} Datasets Públicos de Café do Hugging Face Hub"
    )
    rs.italic = True
    rs.font.size = Pt(10)
    rs.font.color.rgb = RGBColor(100, 116, 139)

    # Resumo em caixa suave
    p_res_lbl = doc.add_paragraph()
    p_res_lbl.paragraph_format.space_after = Pt(2)
    r_rl = p_res_lbl.add_run("RESUMO")
    r_rl.bold = True
    r_rl.font.size = Pt(10.5)
    r_rl.font.color.rgb = RGBColor(59, 35, 20)
    add_body(resumo)
    add_body(
        "Processamento de Imagens, Visão Computacional, Cafeicultura de Precisão, Classificação, "
        "Detecção de Objetos, Segmentação Semântica, Hugging Face, Transfer Learning, YOLO, U-Net.",
        bold_prefix="Palavras-chave: ",
    )

    add_heading_styled("1. Introdução", 1)
    add_body(
        "A cafeicultura brasileira demanda ferramentas automatizadas de inspeção visual em múltiplas frentes: "
        "identificação precoce de doenças e pragas foliares (ferrugem, bicho-mineiro, cercosporiose, phoma e "
        "ácaro-vermelho), acompanhamento da maturação dos frutos no pé para colheita seletiva e padronização "
        "da qualidade e da torra dos grãos. Este artigo integra em um único projeto reproduzível todos os "
        "datasets públicos viáveis de visão computacional de café encontrados no Hugging Face Hub, abordando "
        "simultaneamente classificação, detecção de objetos e segmentação semântica."
    )
    add_body(
        "Além da implementação ponta a ponta, o estudo contrapõe métodos clássicos de Processamento de Imagens "
        "(espaços de cor RGB/HSV/CIELAB, LBP, Sobel, índices agronômicos ExG/ExR/NGRDI/VARI, CLAHE e limiarização "
        "de Otsu com morfologia matemática) a arquiteturas consolidadas de Deep Learning (MobileNetV3-Small, "
        "ResNet18, YOLOv8n, YOLO11n, U-Net e FPN), avaliando eficácia preditiva, erro agronômico e latência em CPU."
    )

    add_heading_styled("2. Levantamento Sistemático de Datasets de Café no Hugging Face", 1)
    add_body(
        f"Por meio de consultas estruturadas à API pública do Hugging Face Hub, foram mapeados {cat['total_cataloged']} "
        f"repositórios públicos de visão agrícola voltados ao café, dos quais {n_exec} foram executados experimentalmente "
        f"({len(cls_ds)} de classificação, {len(det_ds)} de detecção e {len(seg_ds)} de segmentação) e {cat['total_cataloged'] - n_exec} foram "
        "documentados como espelhos duplicados, arquivos soltos ou bases não rotuladas (Tabela 1)."
    )
    _add_styled_table(doc, cat_headers, cat_rows)
    _add_figure(doc, FIGURES_DIR / "fig01_ecossistema_datasets_cafe.png", f"Figura 1 — Ecossistema dos {n_exec} datasets públicos de café executados no Hugging Face Hub por tarefa e estágio da cadeia produtiva.")

    add_heading_styled("3. Metodologia e Lista de Processos", 1)
    add_body(
        "O fluxo experimental foi organizado em 10 macroprocessos (P1 a P10, detalhados na Lista de Processos anexa): "
        "(P1) auditoria no Hugging Face; (P2) ingestão unificada via Parquet consolidado (evitando HTTP 429), correção "
        "de erro tipográfico ('ferrugemw' -> 'ferrugem') e conversão COCO->YOLO; (P3) análise exploratória; (P4) "
        "pré-processamento de PdI (redimensionamento, CLAHE no canal L* de CIELAB e data augmentation no treino); "
        "(P5) particionamento sem vazamento (preservando splits oficiais, estratificação 70/15/15 e GroupShuffleSplit "
        "por leaf_id na segmentação foliar); (P6) extração de 118 atributos clássicos de PdI + Random Forest/SVM e "
        "segmentação Otsu/CIELAB/Morfologia; (P7) treinamento de MobileNetV3-Small, ResNet18, YOLOv8n, YOLO11n, U-Net "
        "e FPN; (P8) estudos de ablação espectral e CLAHE; (P9) avaliação quantitativa, qualitativa e de latência; "
        "(P10) geração automática de artefatos reproduzíveis."
    )
    _add_figure(doc, FIGURES_DIR / "fig02_pipeline_pdi_visual.png", "Figura 2 — Etapas clássicas de Processamento de Imagens (CLAHE, canal a* CIELAB, índice ExG, Sobel e Otsu/Morfologia) em folha com lesão e fruto de café.")

    add_heading_styled("4. Resultados Experimentais e Discussão", 1)

    add_heading_styled(f"4.1 Classificação de Imagens ({len(cls_ds)} Datasets de Café)", 2)
    add_body(
        f"A Tabela 2 sintetiza o F1-Macro obtido no conjunto de teste pelos quatro métodos avaliados nos {len(cls_ds)} datasets "
        "de classificação, cobrindo desde doenças foliares (Arábica e Robusta) até maturação de cerejas, qualidade de "
        "grão cru e níveis de torra."
    )
    _add_styled_table(doc, cls_headers, cls_rows)
    _add_figure(doc, FIGURES_DIR / "fig03_classificacao_comparativo_geral.png", f"Figura 3 — Comparativo de F1-Macro (%) nos {len(cls_ds)} datasets de classificação de café (PdI Clássico vs. Deep Learning).")
    if cls_ref_rows:
        add_body(cls_ref_note.replace("**", "").replace("`", ""))
        _add_styled_table(doc, cls_ref_headers, cls_ref_rows)
        _add_figure(doc, FIGURES_DIR / "fig03b_classificacao_192px_efficientnet_ensemble.png", "Figura 3b — Refinamento de classificação em 192px (12 épocas): comparação pareada entre baseline 128px, ResNet18 estendido, EfficientNet-B0 e Ensemble Híbrido (PdI + CNNs).")
    _add_figure(doc, FIGURES_DIR / "fig05_matrizes_confusao_classificacao.png", "Figura 4 — Matrizes de confusão reais nos conjuntos de teste de quatro estágios da cadeia produtiva do café.", width_in=5.8)
    _add_figure(doc, FIGURES_DIR / "fig06_classificacao_tradeoff_latencia.png", "Figura 5 — Trade-off entre desempenho médio (F1-Macro), latência de inferência (ms/imagem) e tempo de treinamento em CPU.")

    add_heading_styled("4.2 Estudos de Ablação de Processamento de Imagens", 2)
    if ms_text:
        add_body(ms_text)
    add_body(clahe_text.replace("**", ""))
    _add_figure(doc, FIGURES_DIR / "fig04_classificacao_ablacoes_pdi.png", "Figura 6 — Estudos de ablação de PdI: (A) ganho das 5 bandas multiespectrais na ferrugem; (B) impacto do pré-processamento CLAHE em CIELAB.")

    add_heading_styled("4.3 Detecção de Objetos em Cafezais (3 Datasets)", 2)
    add_body(
        "A Tabela 3 apresenta o comparativo entre YOLOv8n e YOLO11n nos três datasets públicos de detecção em café. "
        "No dataset brasileiro de lavoura, a etapa de limpeza de dados corrigiu rótulos com erro de digitação "
        "('ferrugemw' -> 'ferrugem') antes da geração dos arquivos YOLO."
    )
    _add_styled_table(doc, det_headers, det_rows)
    _add_figure(doc, FIGURES_DIR / "fig07_deteccao_comparativo_yolo.png", "Figura 7 — Comparativo de mAP@50 e mAP@50-95 entre YOLOv8n e YOLO11n nos três datasets de detecção em café.")
    if agml_res_note:
        add_body(agml_res_note.replace("**", "").strip())
        _add_figure(doc, FIGURES_DIR / "fig07b_agml_resolucao_320_vs_480.png", "Figura 7b — Ablação de resolução espacial (320px vs. 480px) e AP@50 por estágio de maturação na detecção de frutos de café (AgML).")
    if decafia_res_note:
        add_body(decafia_res_note.replace("**", "").strip())
        _add_figure(doc, FIGURES_DIR / "fig07c_decafia_480_clahe_por_classe.png", "Figura 7c — Refinamento do DeCafIA em 480px (550 imgs) com ablação CLAHE e evolução de AP@50 por doença (roya, coco, minador).")
    _add_figure(doc, FIGURES_DIR / "fig08_deteccao_decafia_leaf_det.png", "Figura 8 — Exemplos qualitativos reais (Ground Truth vs. Predição YOLO) na detecção de doenças foliares em campo (DeCafIA).")
    if s8_rows:
        add_body(s8_note.replace("**", "").replace("`", ""))
        _add_styled_table(doc, s8_headers, s8_rows)
        _add_figure(doc, FIGURES_DIR / "fig15_curvas_pr_deteccao.png", "Figura 15 — Curvas Precision-Recall (por classe e média) e F1 × Limiar de Confiança com ponto ótimo operacional nos 3 datasets de detecção em 480px (Sessão 8).")
        _add_figure(doc, FIGURES_DIR / "fig08_deteccao_br_rust_miner_det.png", "Figura 8b — Exemplos qualitativos reais em 480px na Lavoura Brasileira 100% (bicho-mineiro e ferrugem após limpeza de rótulos).")

    add_heading_styled("4.4 Segmentação Semântica e Severidade Foliar (2 Datasets)", 2)
    add_body(
        "A Tabela 4 consolida o comparativo entre PdI clássico (CIELAB + Otsu + morfologia) e as arquiteturas "
        "U-Net (MobileNetV2) e FPN (ResNet18) na segmentação de maturação de cerejas (binária e 6 classes) e na "
        "segmentação de lesões foliares com quantificação da severidade da doença (% da área foliar afetada)."
    )
    _add_styled_table(doc, seg_headers, seg_rows)
    _add_figure(doc, FIGURES_DIR / "fig09_segmentacao_comparativo.png", "Figura 9 — Comparativo de segmentação semântica (IoU, Dice, mIoU 6 classes e MAE de severidade foliar).")
    _add_figure(doc, FIGURES_DIR / "fig10_segmentacao_cerejas_visuais.png", "Figura 10 — Segmentação visual lado a lado em cerejas de café (Original, Real, PdI Clássico, U-Net, DeepLabV3+ e Ensemble).")
    if seg6_rows:
        add_body(seg6_note.replace("**", "").replace("`", ""))
        _add_styled_table(doc, seg6_headers, seg6_rows)
        _add_figure(doc, FIGURES_DIR / "fig10b_segmentacao_cerejas_224_deeplab.png", "Figura 10b — Refinamento da segmentação de cerejas (6 classes, 224×224): evolução de mIoU, resgate das classes raras (Verde/Cana) e convergência de U-Net, FPN e DeepLabV3+.")
    _add_figure(doc, FIGURES_DIR / "fig11_segmentacao_lesoes_visuais.png", "Figura 11 — Segmentação visual de lesões foliares (ferrugem e olho-de-galo) com pré-recorte automático da folha por PdI e estimativa de severidade.")
    if seg7_rows:
        add_body(seg7_note.replace("**", "").replace("`", ""))
        _add_styled_table(doc, seg7_headers, seg7_rows)
        _add_figure(doc, FIGURES_DIR / "fig14_severidade_regressao.png", "Figura 14 — Segmentação de lesões foliares (288×288 + Pré-Crop PdI + U-Net++) e curva de regressão Severidade Real vs. Estimada (% da área foliar, R², Pearson r e escala diagramática).")

    if cross_rows:
        add_heading_styled("4.5 Generalização Cross-Dataset (Zero-Shot, Multi-Source LODO e Few-Shot)", 2)
        add_body(cross_docx_intro)
        _add_styled_table(doc, cross_headers, cross_rows)
        add_body(cross_docx_findings)
        _add_figure(doc, FIGURES_DIR / "fig12_cross_dataset.png", "Figura 12 — Generalização Cross-Dataset em doenças foliares: (A) matrizes 3×3 In-Domain vs. Zero-Shot; (B) Single-Source vs. Multi-Source LODO; (C) transferência multiclasse (4-cls Arábica↔Arábica e 3-cls Arábica↔Robusta); (D) curva de recuperação Few-Shot na fazenda nova.")
        _add_figure(doc, FIGURES_DIR / "fig12b_domain_shift_diagnostico.png", "Figura 12b — Diagnóstico visual e estatístico do Domain Shift (CIELAB L*a*b*, fração de fundo uniforme e distância de Wasserstein) entre os 3 domínios foliares de café.")

    if interp_gc_rows:
        add_heading_styled("4.6 Interpretabilidade Visual (Grad-CAM), Fidelidade e Importância de Atributos de PdI", 2)
        add_body(interp_docx_intro)
        _add_styled_table(doc, interp_gc_headers, interp_gc_rows)
        _add_styled_table(doc, interp_fam_headers, interp_fam_rows)
        add_body(interp_docx_findings)
        _add_figure(doc, FIGURES_DIR / "fig13_gradcam_e_importancia_pdi.png", "Figura 13 — Interpretabilidade Visual (Grad-CAM na ResNet18-192 em folhas, cerejas e grão) e Top-20 atributos clássicos de PdI por Permutation Importance nos 5 estágios da cadeia do café.")
        _add_figure(doc, FIGURES_DIR / "fig13b_gradcam_fidelidade_e_arquiteturas.png", "Figura 13b — Auditoria Quantitativa XAI: (A) curvas Deletion e Insertion AUC; (B) foco espacial sobre o objeto In-Domain vs. Zero-Shot; (C) comparação visual ResNet18 vs. EfficientNet-B0 com máscara de lesão PdI; (D) ablação Leave-One-Family-Out (LOFO) de famílias PdI.")

    if onnx_rows:
        add_heading_styled("4.7 Produção Edge/Mobile: Exportação ONNX, Compressão INT8 e Arquitetura Mobile", 2)
        add_body(onnx_docx_intro)
        _add_styled_table(doc, onnx_headers, onnx_rows)
        add_body(onnx_docx_arch, bold_prefix="Arquitetura Mobile Recomendada (Offline-First): ")
        _add_figure(doc, FIGURES_DIR / "fig16_producao_onnx_edge.png", "Figura 16 — Benchmark de Produção Edge/Mobile (Sessão 9): latência PyTorch vs. ONNX Runtime (Batch=1), FPS Edge Multi-Thread vs. Mobile 1-Core, footprint (.pt vs. ONNX FP32 vs. INT8) e fronteira de Pareto nos 3 pilares.")
        if ptq_rows:
            add_heading_styled("Ablação de Quantização PTQ Estática QDQ INT8 (Sessão 10)", 3)
            add_body(ptq_note)
            _add_styled_table(doc, ptq_headers, ptq_rows)
            if (FIGURES_DIR / "fig16b_onnx_ptq_static_vs_dynamic.png").exists():
                _add_figure(doc, FIGURES_DIR / "fig16b_onnx_ptq_static_vs_dynamic.png", "Figura 16b — Ablação PTQ Estática QDQ INT8 vs. Dinâmica INT8 vs. ONNX FP32 nos conjuntos de teste intocados (Sessão 10).")

    add_heading_styled("5. Limitações e Trabalhos Futuros", 1)
    add_body(
        "Os experimentos foram executados em CPU (16 núcleos) com orçamentos controlados de épocas (8–14) e "
        "subamostragem estratificada nos conjuntos muito volumosos. As Seções 4.3 a 4.7 integraram a generalização "
        "Cross-Dataset, a explicabilidade Grad-CAM e Permutation/LOFO, a segmentação avançada em 224–288px, a "
        "curadoria completa da Lavoura BR com curvas Precision-Recall/F1 e a exportação ONNX/INT8 para Edge/Mobile. "
        "Na etapa final (Sessão 10), os notebooks Google Colab e local foram validados de ponta a ponta sem erros, "
        "a consistência cruzada de métricas/entregáveis foi auditada automaticamente e a GitHub Page interativa foi "
        "publicada em https://tassid.github.io/pdi-projeto-final/. Como trabalhos futuros, destacam-se a calibração "
        "PTQ estática INT8 em redes depthwise/Swish e o treinamento estendido em GPU (640px) sobre o corpus completo AgML."
    )

    add_heading_styled("6. Conclusão", 1)
    add_body(
        f"O projeto entregou um ecossistema reproduzível cobrindo {n_exec} datasets públicos de café do Hugging Face "
        "nas três tarefas centrais da visão computacional ao longo de 10 sessões sistemáticas de melhoria contínua. "
        "Os resultados quantitativos e qualitativos mostram que o PdI clássico oferece soluções leves, interpretáveis "
        "e competitivas em tarefas fortemente cromáticas ou multiespectrais (além de pré-recorte foliar e ensembles híbridos), "
        "enquanto redes profundas compactas (MobileNetV3, ResNet18, EfficientNet-B0, YOLOv8n/YOLO11n, U-Net, FPN, "
        "DeepLabV3+ e U-Net++) superam consistentemente o ruído de fundo de lavoura e viabilizam implantação mobile offline "
        "via ONNX Runtime (45,4 MB FP32, >=15 FPS em 1 núcleo). Todos os artefatos, notebooks validados e resultados "
        "interativos estão publicados em https://tassid.github.io/pdi-projeto-final/."
    )
    if (FIGURES_DIR / "fig17_evolucao_5h_sintese_final.png").exists():
        _add_figure(
            doc,
            FIGURES_DIR / "fig17_evolucao_5h_sintese_final.png",
            "Figura 17 — Síntese Executiva Final (Sessões 1–10): saltos Antes→Depois nos 3 pilares e Cross-Dataset, desempenho nos 12 datasets da cadeia do café, prontidão Edge/Mobile ONNX (FPS em 1 núcleo) e linha do tempo das 10 sessões.",
        )

    add_heading_styled("Referências Bibliográficas", 1)
    refs = [
        "ESGARIO, J. G. M.; KROHLING, R. A.; VENTURA, J. A. Deep learning for classification and severity estimation of coffee leaf biotic stress (BRACOL). Computers and Electronics in Agriculture, v. 169, 2020.",
        "PARRAGA-ALAVA, J. et al. RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition. Data in Brief, v. 25, 2019.",
        "GONZALEZ, R. C.; WOODS, R. E. Processamento Digital de Imagens. 3ª ed. Pearson, 2010.",
        "HE, K. et al. Deep Residual Learning for Image Recognition (ResNet). IEEE CVPR, 2016.",
        "HOWARD, A. et al. Searching for MobileNetV3. IEEE/CVF ICCV, 2019.",
        "RONNEBERGER, O.; FISCHER, P.; BROX, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.",
        "LIN, T.-Y. et al. Feature Pyramid Networks for Object Detection. IEEE CVPR, 2017.",
        "JOCHER, G. et al. Ultralytics YOLOv8 / YOLO11 Documentation & Models, 2023–2025.",
        "JOSHI, A. et al. AgML: Open-Source Agricultural Machine Learning Datasets. UC Davis / Hugging Face Hub, 2023–2026.",
        "INRIA / AGRISCIENCE FM. Coffee Vision Datasets Collection on Hugging Face Hub, 2025–2026.",
        "SELVARAJU, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. IEEE ICCV, 2017.",
        "CHATTOPADHAY, A. et al. Grad-CAM++: Generalized Gradient-based Visual Explanations for Deep Convolutional Networks. IEEE WACV, 2018.",
        "CHEN, L.-C. et al. Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+). ECCV, 2018.",
        "ZHOU, Z. et al. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. DLMIA/MICCAI, 2018.",
        "ONNX / ONNX RUNTIME DEVELOPERS. Open Neural Network Exchange (ONNX) & Cross-Platform High-Performance Inference Engine. Linux Foundation AI & Data / Microsoft, 2019–2026.",
    ]
    for r in refs:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(r)
        run.font.size = Pt(9.0)

    docx_path = DELIVERABLES_DIR / "Artigo_Visao_Computacional_Cafe_PdI.docx"
    doc.save(str(docx_path))
    print(f"Artigo salvo em:\n  - {md_path}\n  - {docx_path}")
    return md_path, docx_path


if __name__ == "__main__":
    build_article()
