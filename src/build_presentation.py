"""Gera apresentação PowerPoint (.pptx) profissional em formato Widescreen 16:9 com dados e figuras reais."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from config import DELIVERABLES_DIR, DET_EPOCHS, DET_IMG_SIZE, FIGURES_DIR, RESULTS_DIR

# Paleta de cores inspirada no café e na agronomia
C_ESPRESSO = RGBColor(59, 35, 20)
C_ROAST = RGBColor(111, 78, 55)
C_CARAMEL = RGBColor(182, 115, 50)
C_CREAM = RGBColor(250, 246, 240)
C_WHITE = RGBColor(255, 255, 255)
C_LEAF = RGBColor(46, 125, 50)
C_CHERRY = RGBColor(185, 28, 28)
C_DARK = RGBColor(30, 41, 59)
C_MUTED = RGBColor(100, 116, 139)
C_BORDER = RGBColor(226, 217, 206)


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str = "", page_num: int = 0) -> None:
    # Calcula número real do slide automaticamente quando disponível
    try:
        actual_num = list(slide.part.package.presentation_part.presentation.slides).index(slide) + 1
    except Exception:
        actual_num = page_num
    # Faixa superior fina
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_ESPRESSO
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.26), Inches(11.6), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = C_ESPRESSO

    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle
        r2.font.name = "Calibri"
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_MUTED

    # Rodapé discreto
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = f"Processamento de Imagens (PdI) — Cadeia Produtiva do Café (Hugging Face Hub)   |   Slide {actual_num}"
    fr.font.name = "Calibri"
    fr.font.size = Pt(9.5)
    fr.font.color.rgb = C_MUTED
    fp.alignment = PP_ALIGN.RIGHT


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    value: str,
    desc: str = "",
    accent: RGBColor = C_ROAST,
    fill_color: RGBColor = C_WHITE,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(1.0)

    # Barra lateral de acento
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.09), Inches(height - 0.16))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.10), Inches(width - 0.3), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title.upper()
    r0.font.name = "Calibri"
    r0.font.size = Pt(10)
    r0.font.bold = True
    r0.font.color.rgb = C_MUTED

    p1 = tf.add_paragraph()
    p1.space_before = Pt(3)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = "Calibri"
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = accent

    if desc:
        p2 = tf.add_paragraph()
        p2.space_before = Pt(3)
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = "Calibri"
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = C_DARK


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: List[Tuple[str, str]], font_size: float = 12.5) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, (bold_part, normal_part) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        rb = p.add_run()
        rb.text = f"• {bold_part}: " if bold_part else "• "
        rb.font.name = "Calibri"
        rb.font.size = Pt(font_size)
        rb.font.bold = True
        rb.font.color.rgb = C_ESPRESSO

        rn = p.add_run()
        rn.text = normal_part
        rn.font.name = "Calibri"
        rn.font.size = Pt(font_size)
        rn.font.color.rgb = C_DARK


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.exists():
        return
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(slide, left: float, top: float, width: float, height: float, headers: List[str], rows: List[List[str]], font_size: float = 10.0) -> None:
    shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_ESPRESSO
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, row_vals in enumerate(rows):
        bg = C_CREAM if r_idx % 2 == 1 else C_WHITE
        is_last_summary = (r_idx == len(rows) - 1) and ("Média" in row_vals[0])
        if is_last_summary:
            bg = RGBColor(238, 229, 218)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Calibri"
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = is_last_summary or (c_idx == 0)
            r.font.color.rgb = C_ESPRESSO if is_last_summary else C_DARK


def build_presentation() -> Path:
    cat = json.loads((RESULTS_DIR / "catalog_datasets.json").read_text(encoding="utf-8"))
    cls_res = json.loads((RESULTS_DIR / "classification_results.json").read_text(encoding="utf-8"))
    det_res = json.loads((RESULTS_DIR / "detection_results.json").read_text(encoding="utf-8"))
    seg_res = json.loads((RESULTS_DIR / "segmentation_results.json").read_text(encoding="utf-8"))

    cls_ds = cls_res["datasets"]
    det_ds = det_res["datasets"]
    seg_ds = seg_res["datasets"]
    n_exec = len(cls_ds) + len(det_ds) + len(seg_ds)

    mean_cls = {
        m: float(np.mean([d["models"][m]["f1_macro"] for d in cls_ds.values() if m in d["models"]]))
        for m in ("PdI_RandomForest", "PdI_SVM_RBF", "MobileNetV3_Small", "ResNet18")
    }
    mean_v8 = float(np.mean([d["models"]["YOLOv8n"]["mAP50"] for d in det_ds.values()]))
    mean_v11 = float(np.mean([d["models"]["YOLO11n"]["mAP50"] for d in det_ds.values()]))
    ch_seg = seg_ds["cherry_maturity_seg"]["models"]
    lf_seg = seg_ds["leaf_lesion_seg"]["models"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: CAPA
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, C_ESPRESSO)

    # Faixa decorativa lateral
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = C_CARAMEL
    accent_bar.line.fill.background()

    # Tag superior
    tag = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(1.05), Inches(5.3), Inches(0.45))
    tag.fill.solid()
    tag.fill.fore_color.rgb = C_ROAST
    tag.line.fill.background()
    tp = tag.text_frame.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = "PROCESSAMENTO DE IMAGENS (PdI) • PROF. PEDRO"
    tr.font.name = "Calibri"
    tr.font.size = Pt(12)
    tr.font.bold = True
    tr.font.color.rgb = C_CREAM

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.85), Inches(11.4), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Visão Computacional e PdI na\nCadeia Produtiva do Café"
    r.font.name = "Calibri"
    r.font.size = Pt(42)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(16)
    r2 = p2.add_run()
    r2.text = (
        f"Benchmark multi-tarefa em Classificação, Detecção de Objetos e Segmentação Semântica\n"
        f"utilizando {n_exec} datasets públicos do Hugging Face Hub (PdI Clássico vs. Deep Learning)"
    )
    r2.font.name = "Calibri"
    r2.font.size = Pt(18)
    r2.font.color.rgb = RGBColor(235, 224, 210)

    # 3 cartões de resumo na capa
    cover_cards = [
        ("CLASSIFICAÇÃO", f"{len(cls_ds)} Datasets", "Folhas, cerejas, grão cru e torra", C_CARAMEL),
        ("DETECÇÃO", f"{len(det_ds)} Datasets", "YOLOv8n vs. YOLO11n em lavoura", C_CHERRY),
        ("SEGMENTAÇÃO", f"{len(seg_ds)} Datasets", "Maturação 6 cls + Severidade foliar", C_LEAF),
    ]
    for i, (ct, cv, cd, col) in enumerate(cover_cards):
        _add_card(s1, 0.95 + i * 3.95, 5.15, 3.65, 1.45, ct, cv, cd, accent=col, fill_color=C_CREAM)

    # =========================================================================
    # SLIDE 2: CONTEXTO E OBJETIVOS
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_slide_bg(s2, C_CREAM)
    _add_header(s2, "Contexto e Objetivos na Cafeicultura de Precisão", "Por que integrar PdI clássico e Deep Learning em toda a cadeia do café?", 2)

    _add_card(s2, 0.55, 1.15, 3.9, 1.85, "1. Folha e Fitossanidade", "Diagnóstico Precoce", "Ferrugem, bicho-mineiro, phoma, cercosporiose, ácaro-vermelho e olho-de-galo.", C_LEAF)
    _add_card(s2, 4.72, 1.15, 3.9, 1.85, "2. Fruto / Cereja na Lavoura", "Ponto de Colheita", "Detecção e segmentação dos 5 estágios (verde, cana, cereja, passa e seco).", C_CHERRY)
    _add_card(s2, 8.88, 1.15, 3.9, 1.85, "3. Grão Cru e Torra", "Padronização Comercial", "Classificação por peneira/defeitos, espécie (Arábica vs. Robusta) e grau de torra.", C_ESPRESSO)

    _add_bullets(s2, 0.65, 3.35, 12.0, 3.5, [
        ("Cobertura máxima no Hugging Face", f"Levantamento sistemático de {cat['total_cataloged']} repositórios públicos de café, com execução ponta a ponta de {n_exec} datasets distintos."),
        ("Três pilares da Visão Computacional", f"Classificação ({len(cls_ds)} datasets), Detecção de Objetos ({len(det_ds)} datasets) e Segmentação Semântica ({len(seg_ds)} datasets) no mesmo repositório."),
        ("Comparativo científico justo", "PdI clássico (118 atributos RGB/HSV/CIELAB/LBP/ExG + RF/SVM; Otsu+Morfologia) contra MobileNetV3, ResNet18, YOLOv8n/11n, U-Net e FPN."),
        ("Rigor metodológico de PdI", "Limpeza real de rótulos ruidosos, split agrupado por leaf_id sem vazamento e estudos de ablação (multiespectral 5 bandas e CLAHE)."),
    ], font_size=13.5)

    # =========================================================================
    # SLIDE 3: ECOSSISTEMA DE DATASETS NO HUGGING FACE
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_slide_bg(s3, C_WHITE)
    _add_header(s3, "Inventário Sistemático de Datasets de Café no Hugging Face", f"{cat['total_cataloged']} bases mapeadas → {n_exec} executadas em 4 estágios da cadeia cafeeira", 3)
    _add_picture_fit(s3, FIGURES_DIR / "fig01_ecossistema_datasets_cafe.png", 0.45, 1.05, 12.4, 5.85)

    # =========================================================================
    # SLIDE 4: LISTA DE PROCESSOS (P1 a P10)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_slide_bg(s4, C_CREAM)
    _add_header(s4, "Lista de Processos — Pipeline Unificado (P1 a P10)", "38 subprocessos auditáveis formalizados em LISTA_DE_PROCESSOS.md", 4)

    procs = [
        ("P1 • Levantamento HF", "Busca API, validação de esquemas e deduplicação (17→13 bases).", C_ESPRESSO),
        ("P2 • Ingestão e Limpeza", "Parquet consolidado (zero HTTP 429), RGB padronizado, fix 'ferrugemw'→'ferrugem'.", C_ROAST),
        ("P3 • EDA e Auditoria", "Volumetria, resoluções (224px–4000px) e verificação de máscaras [0..5].", C_CARAMEL),
        ("P4 • Pré-processamento PdI", "INTER_AREA / INTER_NEAREST, CLAHE em CIELAB (L*) e data augmentation.", C_LEAF),
        ("P5 • Split sem Vazamento", "Splits oficiais, estratificação 70/15/15 e GroupShuffleSplit por leaf_id.", C_LEAF),
        ("P6 • PdI Clássico", "118 atributos (HSV/Lab/LBP/Sobel/ExG) + RF/SVM; Otsu + Morfologia.", C_CARAMEL),
        ("P7 • Deep Learning", "MobileNetV3, ResNet18, YOLOv8n vs. YOLO11n, U-Net e FPN.", C_CHERRY),
        ("P8 • Ablações de PdI", "RGB vs. 5 bandas multiespectrais e efeito pareado do CLAHE.", C_ROAST),
        ("P9 • Avaliação Completa", "F1-Macro, Matrizes, mAP@50/95, IoU/Dice, MAE Severidade e latência CPU.", C_ESPRESSO),
        ("P10 • Entregáveis", "JSONs reais, figuras 240 DPI, Notebook, Artigo (.docx/.md) e Slides (.pptx).", C_ESPRESSO),
    ]
    for idx, (pt, pd_txt, col) in enumerate(procs):
        col_i = idx % 2
        row_i = idx // 2
        left = 0.55 + col_i * 6.25
        top = 1.12 + row_i * 1.16
        box = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(5.95), Inches(1.02))
        box.fill.solid()
        box.fill.fore_color.rgb = C_WHITE
        box.line.color.rgb = C_BORDER
        strip = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.10), Inches(0.86))
        strip.fill.solid()
        strip.fill.fore_color.rgb = col
        strip.line.fill.background()
        tb = s4.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.08), Inches(5.6), Inches(0.86))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = pt
        r0.font.name = "Calibri"
        r0.font.size = Pt(12.5)
        r0.font.bold = True
        r0.font.color.rgb = col
        p1 = tf.add_paragraph()
        r1 = p1.add_run()
        r1.text = pd_txt
        r1.font.name = "Calibri"
        r1.font.size = Pt(10.8)
        r1.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 5: DEMONSTRAÇÃO VISUAL DE PdI CLÁSSICO
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _set_slide_bg(s5, C_WHITE)
    _add_header(s5, "Processamento de Imagens (PdI) Clássico Aplicado ao Café", "Vetor interpretável de 118 atributos: Cor (RGB/HSV/CIELAB) + Textura (LBP/Sobel) + Índices Agronômicos", 5)
    _add_picture_fit(s5, FIGURES_DIR / "fig02_pipeline_pdi_visual.png", 0.45, 1.05, 12.4, 4.95)
    _add_bullets(s5, 0.65, 6.08, 12.0, 0.95, [
        ("Índices espectrais", "ExG = 2g−r−b (vigor foliar), ExR = 1,4r−g (maturação/lesão), NGRDI e VARI + razões cromáticas para ferrugem e torra."),
    ], font_size=11.5)

    # =========================================================================
    # SLIDE 6: PILAR 1 — TABELA DE CLASSIFICAÇÃO (7 DATASETS)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _set_slide_bg(s6, C_CREAM)
    _add_header(s6, f"Pilar 1 — Classificação de Imagens ({len(cls_ds)} Datasets de Café)", "Comparativo de F1-Macro (%) no conjunto de teste entre 2 métodos de PdI e 2 CNNs pré-treinadas", 6)

    cls_headers = ["Dataset (Estágio)", "Cls", "PdI-RF", "PdI-SVM", "MobileNetV3", "ResNet18"]
    cls_rows = []
    for k, d in cls_ds.items():
        m = d["models"]
        cls_rows.append([
            d["short_title"],
            str(len(d["class_names"])),
            _fmt_pct(m["PdI_RandomForest"]["f1_macro"]),
            _fmt_pct(m["PdI_SVM_RBF"]["f1_macro"]),
            _fmt_pct(m["MobileNetV3_Small"]["f1_macro"]),
            _fmt_pct(m["ResNet18"]["f1_macro"]),
        ])
    cls_rows.append([
        f"Média Geral ({len(cls_ds)} datasets)",
        "—",
        _fmt_pct(mean_cls["PdI_RandomForest"]),
        _fmt_pct(mean_cls["PdI_SVM_RBF"]),
        _fmt_pct(mean_cls["MobileNetV3_Small"]),
        _fmt_pct(mean_cls["ResNet18"]),
    ])
    _add_table(s6, 0.55, 1.15, 12.2, 4.3, cls_headers, cls_rows, font_size=11.0)

    _add_card(s6, 0.55, 5.68, 2.9, 1.25, "PdI Random Forest", _fmt_pct(mean_cls["PdI_RandomForest"]), "F1-Macro médio (118 feat.)", C_CARAMEL)
    _add_card(s6, 3.65, 5.68, 2.9, 1.25, "PdI SVM (RBF)", _fmt_pct(mean_cls["PdI_SVM_RBF"]), "Líder na média geral (rápido)", C_ROAST)
    _add_card(s6, 6.75, 5.68, 2.9, 1.25, "MobileNetV3-Small", _fmt_pct(mean_cls["MobileNetV3_Small"]), "Leve para campo/mobile", C_LEAF)
    _add_card(s6, 9.85, 5.68, 2.9, 1.25, "ResNet18 (TL)", _fmt_pct(mean_cls["ResNet18"]), "Líder em campo natural (RoCoLe)", C_ESPRESSO)

    # =========================================================================
    # SLIDE 7: PILAR 1 — GRÁFICO COMPARATIVO DE CLASSIFICAÇÃO
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _set_slide_bg(s7, C_WHITE)
    _add_header(s7, "Classificação: PdI Clássico vs. Deep Learning por Dataset", "F1-Macro no teste em todas as etapas da cadeia cafeeira", 7)
    _add_picture_fit(s7, FIGURES_DIR / "fig03_classificacao_comparativo_geral.png", 0.4, 1.05, 12.5, 5.95)

    # Slide extra condicional: Refinamento 192px + EfficientNet-B0 + Ensemble PdI+CNN (Sessão 3)
    fig_cls_192 = FIGURES_DIR / "fig03b_classificacao_192px_efficientnet_ensemble.png"
    cls_ref_p = RESULTS_DIR / "classification_refined.json"
    if fig_cls_192.exists() and cls_ref_p.exists():
        cls_ref = json.loads(cls_ref_p.read_text(encoding="utf-8"))
        s4 = cls_ref.get("summary", {}).get("mean_f1_core4", {})
        s7b = prs.slides.add_slide(blank)
        _set_slide_bg(s7b, C_WHITE)
        _add_header(
            s7b,
            "Classificação Avançada (192px, 12 Épocas) + Ensemble PdI+CNN",
            "EfficientNet-B0, ResNet18 estendido e fusão híbrida calibrada em validação (zero vazamento) — Sessão 3",
            8,
        )
        _add_picture_fit(s7b, fig_cls_192, 0.35, 1.02, 12.6, 4.75)
        if s4:
            _add_card(s7b, 0.55, 5.88, 2.9, 1.12, "Baseline ResNet18 (128px)", _fmt_pct(s4["Baseline_ResNet18_128"]), "Média nas 4 bases alvo", C_MUTED, C_CREAM)
            _add_card(s7b, 3.65, 5.88, 2.9, 1.12, "ResNet18 (192px, 12 ép.)", _fmt_pct(s4["Refined_ResNet18_192"]), f"{(s4['Refined_ResNet18_192'] - s4['Baseline_ResNet18_128'])*100:+.1f} p.p. vs. 128px", C_ROAST, C_CREAM)
            _add_card(s7b, 6.75, 5.88, 2.9, 1.12, "EfficientNet-B0 (192px)", _fmt_pct(s4["Refined_EfficientNet_B0_192"]), f"{(s4['Refined_EfficientNet_B0_192'] - s4['Baseline_ResNet18_128'])*100:+.1f} p.p. vs. 128px", C_LEAF, C_CREAM)
            _add_card(s7b, 9.85, 5.88, 2.9, 1.12, "Ensemble Híbrido PdI+CNN", _fmt_pct(s4["Refined_Ensemble_PdI_CNN"]), f"{(s4['Refined_Ensemble_PdI_CNN'] - s4['Baseline_Best_Per_Dataset'])*100:+.1f} p.p. vs. Melhor Base", C_CHERRY, C_CREAM)

    # =========================================================================
    # SLIDE 8: PILAR 1 — MATRIZES DE CONFUSÃO
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _set_slide_bg(s8, C_WHITE)
    _add_header(s8, "Análise de Erros — Matrizes de Confusão Reais", "Principais confusões ocorrem entre estágios adjacentes de maturação e sintomas foliares parecidos", 8)
    _add_picture_fit(s8, FIGURES_DIR / "fig05_matrizes_confusao_classificacao.png", 0.7, 1.02, 11.9, 6.0)

    # =========================================================================
    # SLIDE 9: ABLAÇÕES DE PdI (MULTIESPECTRAL E CLAHE)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _set_slide_bg(s9, C_WHITE)
    _add_header(s9, "Estudos de Ablação em Processamento de Imagens (PdI)", "Impacto das 5 bandas multiespectrais na ferrugem e do pré-processamento CLAHE em CIELAB", 9)
    _add_picture_fit(s9, FIGURES_DIR / "fig04_classificacao_ablacoes_pdi.png", 0.45, 1.08, 12.4, 4.75)
    _add_bullets(s9, 0.65, 5.90, 12.0, 1.15, [
        ("Lição de PdI", "Bandas multiespectrais capturam estresse fisiológico antes de alterações fortes no visível; já o CLAHE equaliza luminância (L*) e deve ser evitado quando o brilho absoluto define a classe (ex.: grau de torra)."),
    ], font_size=11.8)

    # =========================================================================
    # SLIDE 10: CUSTO-BENEFÍCIO COMPUTACIONAL
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _set_slide_bg(s10, C_WHITE)
    _add_header(s10, "Custo-Benefício: Precisão vs. Latência em CPU", "Avaliação executada sem concorrência em CPU (16 núcleos) para decisão de implantação", 10)
    _add_picture_fit(s10, FIGURES_DIR / "fig06_classificacao_tradeoff_latencia.png", 0.45, 1.08, 12.4, 5.8)

    # =========================================================================
    # SLIDE 11: PILAR 2 — DETECÇÃO DE OBJETOS (COMPARATIVO YOLO)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _set_slide_bg(s11, C_CREAM)
    _add_header(s11, "Pilar 2 — Detecção de Objetos em Cafezais (3 Datasets)", "Comparativo YOLOv8n vs. YOLO11n (baseline 320px → refinado 480px) com limpeza de rótulos ('ferrugemw'→'ferrugem')", 11)
    _add_picture_fit(s11, FIGURES_DIR / "fig07_deteccao_comparativo_yolo.png", 0.45, 1.05, 12.4, 4.45)

    det_headers = ["Dataset", "Imgs (Caixas)", "YOLOv8n mAP@50", "YOLO11n mAP@50", "YOLOv8n P / R", "YOLO11n P / R"]
    det_rows = []
    for k, d in det_ds.items():
        v8, v11 = d["models"]["YOLOv8n"], d["models"]["YOLO11n"]
        det_rows.append([
            d["short_title"],
            f"{d['n_used']} ({d['total_boxes']})",
            _fmt_pct(v8["mAP50"]),
            _fmt_pct(v11["mAP50"]),
            f"{_fmt_pct(v8['precision'])} / {_fmt_pct(v8['recall'])}",
            f"{_fmt_pct(v11['precision'])} / {_fmt_pct(v11['recall'])}",
        ])
    _add_table(s11, 0.55, 5.60, 12.2, 1.42, det_headers, det_rows, font_size=9.8)

    # =========================================================================
    # SLIDE 12: PILAR 2 — EXEMPLOS QUALITATIVOS DE DETECÇÃO
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _set_slide_bg(s12, C_WHITE)
    _add_header(s12, "Detecção de Objetos — Inspeção Qualitativa Real", "Ground Truth (topo) vs. Predição YOLO (base) em doenças foliares (DeCafIA) e frutos de café", 12)
    _add_picture_fit(s12, FIGURES_DIR / "fig08_deteccao_decafia_leaf_det.png", 0.35, 1.08, 6.25, 5.85)
    _add_picture_fit(s12, FIGURES_DIR / "fig08_deteccao_agml_coffee_det.png", 6.72, 1.08, 6.25, 5.85)

    # Slide extra condicional: Ablação de Resolução 320px vs 480px (Sessão 1)
    fig_res_480 = FIGURES_DIR / "fig07b_agml_resolucao_320_vs_480.png"
    if fig_res_480.exists():
        s12b = prs.slides.add_slide(blank)
        _set_slide_bg(s12b, C_WHITE)
        _add_header(s12b, "Refinamento em Alta Resolução — Frutos Pequenos (320px → 480px)", "Impacto da escala espacial sobre mAP@50, revocação e desempenho por estágio de maturação (AgML)", 13)
        _add_picture_fit(s12b, fig_res_480, 0.45, 1.08, 12.4, 5.85)

    # Slide extra condicional: Refinamento DeCafIA 480px + CLAHE + AP50 por classe (Sessão 2)
    fig_decafia_480 = FIGURES_DIR / "fig07c_decafia_480_clahe_por_classe.png"
    if fig_decafia_480.exists():
        s12c = prs.slides.add_slide(blank)
        _set_slide_bg(s12c, C_WHITE)
        _add_header(s12c, "Refinamento DeCafIA (480px) + CLAHE e AP@50 por Doença", "Evolução global e por classe (roya, coco, minador) em 550 imgs (100% do teste oficial) — Sessão 2", len(prs.slides))
        _add_picture_fit(s12c, fig_decafia_480, 0.45, 1.08, 12.4, 5.85)

    # Slide extra condicional: Lavoura BR 100% (542 imgs, 480px) + Curvas Precision-Recall e F1×Confiança (Sessão 8)
    s8_data = det_res.get("session8_br_480_and_pr_curves", {})
    fig15 = FIGURES_DIR / "fig15_curvas_pr_deteccao.png"
    if s8_data and fig15.exists():
        br_exp = s8_data.get("br_expansion", {})
        pr_all = s8_data.get("pr_f1_curves_480px", {})
        s12d = prs.slides.add_slide(blank)
        _set_slide_bg(s12d, C_WHITE)
        _add_header(
            s12d,
            "Lavoura BR 100% (542 Imgs, 480px) e Curvas Precision-Recall / F1×Confiança",
            f"Correção de viés de streaming ({br_exp.get('cleaned_typos', 0)} rótulos 'ferrugemw' limpos) + ponto ótimo nos 3 datasets — Sessão 8",
            len(prs.slides),
        )
        _add_picture_fit(s12d, fig15, 0.30, 0.98, 12.7, 4.82)
        br_r = br_exp.get("refined_480px_542imgs", {})
        br_v8 = br_r.get("YOLOv8n", {})
        br_v11 = br_r.get("YOLO11n", {})
        br_best_k = "YOLOv8n" if br_v8.get("mAP50", 0) >= br_v11.get("mAP50", 0) else "YOLO11n"
        br_best = br_r.get(br_best_k, {})
        pc_br = br_best.get("per_class_ap50", {})
        dec_opt = pr_all.get("decafia_leaf_det", {}).get("models", {}).get("YOLOv8n", {}).get("optimal_f1_point", {})
        agm_opt = pr_all.get("agml_coffee_det", {}).get("models", {}).get("YOLOv8n", {}).get("optimal_f1_point", {})
        br_opt = pr_all.get("br_rust_miner_det", {}).get("models", {}).get(br_best_k, {}).get("optimal_f1_point", {})
        _add_card(
            s12d, 0.55, 5.88, 2.9, 1.12, f"Lavoura BR 100% ({br_best_k})",
            _fmt_pct(br_best.get("mAP50", 0.0)),
            f"Mineiro {_fmt_pct(pc_br.get('bicho_mineiro', 0.0))} | Ferrugem {_fmt_pct(pc_br.get('ferrugem', 0.0))}",
            C_CHERRY, C_CREAM,
        )
        _add_card(
            s12d, 3.65, 5.88, 2.9, 1.12, "Ótimo F1 — Lavoura BR",
            f"F1 {_fmt_pct(br_opt.get('f1', 0.0))}",
            f"conf*={br_opt.get('conf', 0):.2f} (P {_fmt_pct(br_opt.get('precision', 0))} / R {_fmt_pct(br_opt.get('recall', 0))})",
            C_LEAF, C_CREAM,
        )
        _add_card(
            s12d, 6.75, 5.88, 2.9, 1.12, "Ótimo F1 — DeCafIA",
            f"F1 {_fmt_pct(dec_opt.get('f1', 0.0))}",
            f"conf*={dec_opt.get('conf', 0):.2f} (P {_fmt_pct(dec_opt.get('precision', 0))} / R {_fmt_pct(dec_opt.get('recall', 0))})",
            C_ROAST, C_CREAM,
        )
        _add_card(
            s12d, 9.85, 5.88, 2.9, 1.12, "Ótimo F1 — AgML Frutos",
            f"F1 {_fmt_pct(agm_opt.get('f1', 0.0))}",
            f"conf*={agm_opt.get('conf', 0):.2f} (P {_fmt_pct(agm_opt.get('precision', 0))} / R {_fmt_pct(agm_opt.get('recall', 0))})",
            C_CARAMEL, C_CREAM,
        )

    # =========================================================================
    # SLIDE 13: PILAR 3 — SEGMENTAÇÃO SEMÂNTICA E SEVERIDADE
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _set_slide_bg(s13, C_CREAM)
    _add_header(s13, "Pilar 3 — Segmentação Semântica e Severidade Foliar", "PdI Clássico (Otsu/CIELAB/Morfologia) vs. U-Net (MobileNetV2) vs. FPN (ResNet18)", 13)
    _add_picture_fit(s13, FIGURES_DIR / "fig09_segmentacao_comparativo.png", 0.45, 1.02, 12.4, 4.55)

    _add_card(
        s13, 0.55, 5.72, 3.9, 1.25, "Cerejas — Melhor mIoU (6 cls)",
        _fmt_pct(max(ch_seg["UNet_MobileNetV2"]["mIoU"], ch_seg["FPN_ResNet18"]["mIoU"])),
        "Segmentação simultânea dos 5 estágios de maturação", C_CHERRY,
    )
    _add_card(
        s13, 4.72, 5.72, 3.9, 1.25, "Lesões — Melhor Dice Foliar",
        _fmt_pct(max(lf_seg["UNet_MobileNetV2"]["dice_fg"], lf_seg["FPN_ResNet18"]["dice_fg"])),
        "Split agrupado por leaf_id (zero vazamento)", C_LEAF,
    )
    _add_card(
        s13, 8.88, 5.72, 3.9, 1.25, "MAE Severidade Foliar",
        f"{min(lf_seg['UNet_MobileNetV2']['area_mae_pct'], lf_seg['FPN_ResNet18']['area_mae_pct']):.2f} p.p.",
        f"vs. {lf_seg['PdI_Classic']['area_mae_pct']:.2f} p.p. no PdI Clássico (Otsu/Lab)", C_ESPRESSO,
    )

    # =========================================================================
    # SLIDE 14: PILAR 3 — VISUAL CEREJAS (6 CLASSES)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _set_slide_bg(s14, C_WHITE)
    _add_header(s14, "Segmentação Visual — Maturação de Cerejas de Café (6 Classes)", "Comparação lado a lado: Original | Máscara Real | PdI Clássico | U-Net | FPN", 14)
    _add_picture_fit(s14, FIGURES_DIR / "fig10_segmentacao_cerejas_visuais.png", 0.4, 1.05, 12.5, 5.95)

    # =========================================================================
    # SLIDE 15: PILAR 3 — VISUAL LESÕES FOLIARES E SEVERIDADE
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _set_slide_bg(s15, C_WHITE)
    _add_header(s15, "Segmentação Visual — Lesões Foliares e Cálculo de Severidade", "Isolamento pixel a pixel de ferrugem e olho-de-galo para estimativa da % de área afetada", len(prs.slides))
    _add_picture_fit(s15, FIGURES_DIR / "fig11_segmentacao_lesoes_visuais.png", 0.4, 1.05, 12.5, 5.95)

    # Slides extras condicionais: Segmentação Avançada 224px (Sessão 6) e Lesões 288px + Regressão Severidade (Sessão 7)
    seg_ref_p = RESULTS_DIR / "segmentation_refined.json"
    fig10b = FIGURES_DIR / "fig10b_segmentacao_cerejas_224_deeplab.png"
    fig14 = FIGURES_DIR / "fig14_severidade_regressao.png"
    if seg_ref_p.exists():
        seg_ref = json.loads(seg_ref_p.read_text(encoding="utf-8"))
        if "cherry_maturity_seg" in seg_ref and fig10b.exists():
            ch_r = seg_ref["cherry_maturity_seg"]["refined_224px"]
            ch_b = seg_ref["cherry_maturity_seg"]["baseline_160px"]
            best_ch_k = max(
                ["UNet_MobileNetV2_224", "FPN_ResNet18_224", "DeepLabV3Plus_ResNet18_224", "Ensemble_Seg_224"],
                key=lambda k: ch_r[k]["mIoU"],
            )
            best_ch = ch_r[best_ch_k]
            base_best_miou = max(ch_b["UNet_MobileNetV2"]["mIoU"], ch_b["FPN_ResNet18"]["mIoU"])
            dlv3 = ch_r["DeepLabV3Plus_ResNet18_224"]
            s15b = prs.slides.add_slide(blank)
            _set_slide_bg(s15b, C_WHITE)
            _add_header(
                s15b,
                "Segmentação Avançada de Cerejas (6 Classes, 224px) — DeepLabV3+ & Balanceamento",
                "Descongelamento parcial do encoder + WeightedRandomSampler + Weighted CE/Dice + TTA 3-vistas — Sessão 6",
                len(prs.slides),
            )
            _add_picture_fit(s15b, fig10b, 0.35, 1.00, 12.6, 4.78)
            _add_card(
                s15b, 0.55, 5.88, 2.9, 1.12, "Melhor mIoU 6 Classes",
                _fmt_pct(best_ch["mIoU"]),
                f"{(best_ch['mIoU'] - base_best_miou)*100:+.1f} p.p. vs. baseline 160px ({_fmt_pct(base_best_miou)})",
                C_CHERRY, C_CREAM,
            )
            _add_card(
                s15b, 3.65, 5.88, 2.9, 1.12, "DeepLabV3+ (ResNet18)",
                _fmt_pct(dlv3["mIoU"]),
                f"FG-mIoU {_fmt_pct(dlv3['mIoU_fg_classes'])} | BinDice {_fmt_pct(dlv3['binary_fg_metrics']['dice_fg'])}",
                C_LEAF, C_CREAM,
            )
            _add_card(
                s15b, 6.75, 5.88, 2.9, 1.12, "Resgate Classe Cana",
                _fmt_pct(best_ch["per_class_iou"].get("Cana", 0.0)),
                f"vs. 0,04% U-Net / 18,8% FPN (160px)",
                C_CARAMEL, C_CREAM,
            )
            _add_card(
                s15b, 9.85, 5.88, 2.9, 1.12, "Resgate Classe Verde",
                _fmt_pct(best_ch["per_class_iou"].get("Verde", 0.0)),
                f"vs. 19,4% U-Net / 26,3% FPN (160px)",
                C_ROAST, C_CREAM,
            )

        if "leaf_lesion_seg" in seg_ref and fig14.exists():
            lf_r = seg_ref["leaf_lesion_seg"]["refined_crop288"]
            lf_b = seg_ref["leaf_lesion_seg"]["baseline_full224"]
            best_lf_k = seg_ref["leaf_lesion_seg"]["best_model_key"]
            best_lf = lf_r[best_lf_k]
            sev_t = best_lf["severity_test"]
            roi_st = seg_ref["leaf_lesion_seg"]["pdi_leaf_crop_stats"]["test"]
            s15c = prs.slides.add_slide(blank)
            _set_slide_bg(s15c, C_WHITE)
            _add_header(
                s15c,
                "Lesões Foliares (288px + Pré-Crop PdI + U-Net++) e Regressão de Severidade",
                f"Zoom efetivo de {roi_st['effective_zoom_factor']:.1f}× sobre a folha ({roi_st['lesion_pixel_retention_pct']:.1f}% retenção) + Focal/Dice + TTA — Sessão 7",
                len(prs.slides),
            )
            _add_picture_fit(s15c, fig14, 0.35, 1.00, 12.6, 4.78)
            _add_card(
                s15c, 0.55, 5.88, 2.9, 1.12, "Dice / IoU Lesão (288px)",
                f"{_fmt_pct(best_lf['dice_fg'])} / {_fmt_pct(best_lf['iou_fg'])}",
                f"+{(best_lf['dice_fg'] - lf_b['UNet_MobileNetV2']['dice_fg'])*100:.1f} p.p. Dice vs. 224px sem crop",
                C_LEAF, C_CREAM,
            )
            _add_card(
                s15c, 3.65, 5.88, 2.9, 1.12, "Regressão Severidade (R²)",
                f"R² = {sev_t['r2']:.3f}",
                f"Pearson r = {sev_t['pearson_r']:.3f} | Spearman ρ = {sev_t['spearman_rho']:.3f}",
                C_CHERRY, C_CREAM,
            )
            _add_card(
                s15c, 6.75, 5.88, 2.9, 1.12, "MAE Severidade Foliar",
                f"{sev_t['mae_leaf_pct']:.2f} p.p.",
                f"RMSE {sev_t['rmse_leaf_pct']:.2f} p.p. (% real da área foliar)",
                C_ROAST, C_CREAM,
            )
            _add_card(
                s15c, 9.85, 5.88, 2.9, 1.12, "Escala Diagramática",
                _fmt_pct(sev_t["grade_acc_tol1"]),
                f"Acurácia ±1 nível (exata: {_fmt_pct(sev_t['grade_acc_exact'])})",
                C_CARAMEL, C_CREAM,
            )

    # Slides extras condicionais: Generalização Cross-Dataset e Diagnóstico Domain Shift (Sessão 4)
    cross_p = RESULTS_DIR / "cross_dataset_results.json"
    fig12 = FIGURES_DIR / "fig12_cross_dataset.png"
    fig12b = FIGURES_DIR / "fig12b_domain_shift_diagnostico.png"
    if cross_p.exists() and fig12.exists():
        cross_res = json.loads(cross_p.read_text(encoding="utf-8"))
        b_sum = cross_res.get("task_binary_3x3", {}).get("model_summary", {})
        l_sum = cross_res.get("task_lodo", {}).get("summary", {})
        fs_m = cross_res.get("few_shot_adaptation", {}).get("mean_over_6_pairs", {})

        s_cd = prs.slides.add_slide(blank)
        _set_slide_bg(s_cd, C_WHITE)
        _add_header(
            s_cd,
            "Generalização Cross-Dataset: Zero-Shot, Multi-Source (LODO) e Few-Shot",
            "Transferência real fora da distribuição entre Doenças Foliares (Arábica), JMuBEN (Arábica) e RoCoLe (Robusta) — Sessão 4",
            16,
        )
        _add_picture_fit(s_cd, fig12, 0.35, 1.00, 12.6, 4.78)
        if b_sum:
            best_zs = max(b_sum.keys(), key=lambda m: b_sum[m]["cross_domain_f1_mean"])
            best_lodo = max(l_sum.keys(), key=lambda m: l_sum[m]["lodo_f1_test_mean"]) if l_sum else best_zs
            fs20_r = fs_m.get("20", {}).get("resnet_emb_f1_mean", 0.0)
            fs0_r = fs_m.get("0", {}).get("resnet_emb_f1_mean", 0.0)
            _add_card(
                s_cd, 0.55, 5.88, 2.9, 1.12, "Melhor Zero-Shot (1 Origem)",
                _fmt_pct(b_sum[best_zs]["cross_domain_f1_mean"]),
                f"{best_zs.replace('_', ' ')} (ret. {b_sum[best_zs]['retention_pct']:.0f}%)",
                C_CARAMEL, C_CREAM,
            )
            _add_card(
                s_cd, 3.65, 5.88, 2.9, 1.12, "Multi-Source LODO (2 Origens)",
                _fmt_pct(l_sum[best_lodo]["lodo_f1_test_mean"]) if best_lodo in l_sum else "—",
                f"{best_lodo.replace('_', ' ')} em 3º domínio",
                C_LEAF, C_CREAM,
            )
            _add_card(
                s_cd, 6.75, 5.88, 2.9, 1.12, "DomainAug vs. ResNet18",
                f"{(b_sum['ResNet18_DomainAug']['cross_domain_f1_mean'] - b_sum['ResNet18']['cross_domain_f1_mean'])*100:+.1f} p.p.",
                f"Zero-Shot {_fmt_pct(b_sum['ResNet18']['cross_domain_f1_mean'])} → {_fmt_pct(b_sum['ResNet18_DomainAug']['cross_domain_f1_mean'])}",
                C_ROAST, C_CREAM,
            )
            _add_card(
                s_cd, 9.85, 5.88, 2.9, 1.12, "Few-Shot (20 fotos/classe)",
                _fmt_pct(fs20_r),
                f"+{(fs20_r - fs0_r)*100:.1f} p.p. sobre Zero-Shot ({_fmt_pct(fs0_r)})",
                C_CHERRY, C_CREAM,
            )

        if fig12b.exists():
            s_cdb = prs.slides.add_slide(blank)
            _set_slide_bg(s_cdb, C_WHITE)
            _add_header(
                s_cdb,
                "Diagnóstico do Domain Shift: Fundo, Espécie e Iluminação CIELAB",
                "Análise fotométrica (L*, a*, b*, distância de Wasserstein) explica a assimetria na transferência entre bases",
                17,
            )
            _add_picture_fit(s_cdb, fig12b, 0.40, 1.04, 12.5, 4.95)
            d_st = cross_res.get("photometric_shift", {}).get("domain_stats", {})
            _add_bullets(s_cdb, 0.65, 6.04, 12.0, 0.98, [
                ("Recomendação agronômica", f"Iluminação e croma CIELAB divergem fortemente (Doenças: fundo unif. {d_st.get('coffee_leaf_multi', {}).get('uniform_bg_pct', 0):.0f}%, a*={d_st.get('coffee_leaf_multi', {}).get('a_mean', 0):+.1f}; JMuBEN: a*={d_st.get('jmuben_leaf', {}).get('a_mean', 0):+.1f}; RoCoLe: L*={d_st.get('rocole_leaf', {}).get('L_mean', 0):.1f}); treino Multi-Source (LODO) + 10–20 fotos da fazenda nova recuperam o desempenho."),
            ], font_size=11.2)

    # Slides extras condicionais: Interpretabilidade Visual (Grad-CAM) + Importância de Atributos de PdI (Sessão 5)
    interp_p = RESULTS_DIR / "interpretability_results.json"
    fig13 = FIGURES_DIR / "fig13_gradcam_e_importancia_pdi.png"
    fig13b = FIGURES_DIR / "fig13b_gradcam_fidelidade_e_arquiteturas.png"
    if interp_p.exists() and fig13.exists():
        interp_res = json.loads(interp_p.read_text(encoding="utf-8"))
        agg_f = interp_res.get("gradcam", {}).get("aggregate_faithfulness", {})
        pdi_im = interp_res.get("pdi_importance", {})
        top1_pdi = pdi_im.get("global_top20", [{}])[0]
        fam_s = pdi_im.get("family_summary", {})
        best_lofo_fam = max(fam_s.keys(), key=lambda f: fam_s[f]["mean_lofo_drop"]) if fam_s else "Textura (LBP+Bordas)"
        best_gp_fam = max(fam_s.keys(), key=lambda f: fam_s[f]["mean_group_perm_drop"]) if fam_s else "Índices Agronômicos"

        s_xai = prs.slides.add_slide(blank)
        _set_slide_bg(s_xai, C_WHITE)
        _add_header(
            s_xai,
            "Interpretabilidade Visual (Grad-CAM) e Top-20 Atributos de PdI",
            "Onde a ResNet18-192 foca em folhas, cerejas e grãos + Permutation Importance dos 118 atributos de PdI — Sessão 5",
            18,
        )
        _add_picture_fit(s_xai, fig13, 0.35, 1.00, 12.6, 5.15)
        _add_bullets(s_xai, 0.65, 6.20, 12.0, 0.85, [
            ("Explicabilidade dupla (CNN + PdI)", f"Grad-CAM confirma foco direto em pústulas, galerias, polpa de maturação e contorno do grão; no PdI-SVM, o atributo nº 1 global foi {top1_pdi.get('label', 'LBP')} (+{top1_pdi.get('mean_delta_f1', 0)*100:.2f} p.p.), com {best_gp_fam} liderando Group Perm. (Δ {fam_s.get(best_gp_fam, {}).get('mean_group_perm_drop', 0)*100:.1f} p.p.) e {best_lofo_fam} liderando contribuição única LOFO."),
        ], font_size=11.0)

        if fig13b.exists():
            s_xaib = prs.slides.add_slide(blank)
            _set_slide_bg(s_xaib, C_WHITE)
            _add_header(
                s_xaib,
                "Auditoria XAI: Fidelidade Deletion/Insertion, ResNet18 vs. EfficientNet-B0 e LOFO PdI",
                "Quantificação de fidelidade dos mapas Grad-CAM (In-Domain e Zero-Shot JMuBEN) e ablação por família de PdI",
                19,
            )
            _add_picture_fit(s_xaib, fig13b, 0.35, 1.00, 12.6, 4.78)
            clm_sp = interp_res.get("gradcam", {}).get("suites", {}).get("coffee_leaf_multi", {}).get("resnet18_192", {}).get("spatial_audit", {})
            zs_rn = interp_res.get("gradcam", {}).get("suites", {}).get("zero_shot_jmuben", {}).get("resnet18_192", {}).get("spatial_audit", {})
            best_solo_fam = max(fam_s.keys(), key=lambda f: fam_s[f]["mean_solo_f1"]) if fam_s else "Cor HSV"
            _add_card(
                s_xaib, 0.55, 5.88, 2.9, 1.12, "Fidelidade Grad-CAM (RN18)",
                f"Ins {agg_f.get('resnet18_gradcam_ins_auc_mean', 0):.2f} / Del {agg_f.get('resnet18_gradcam_del_auc_mean', 0):.2f}",
                f"vs. acaso Ins {agg_f.get('random_baseline_ins_auc_mean', 0):.2f} / Del {agg_f.get('random_baseline_del_auc_mean', 0):.2f}",
                C_LEAF, C_CREAM,
            )
            _add_card(
                s_xaib, 3.65, 5.88, 2.9, 1.12, "Foco Espacial na Folha",
                _fmt_pct(clm_sp.get("fg_attention_share_mean") or 0.0),
                f"vs. 60% área (Zero-Shot JMuBEN: {_fmt_pct(zs_rn.get('fg_attention_share_mean') or 0.0)}, enriq. lesão {zs_rn.get('lesion_enrichment_mean') or 0:.2f}×)",
                C_CARAMEL, C_CREAM,
            )
            _add_card(
                s_xaib, 6.75, 5.88, 2.9, 1.12, "Família PdI Líder (Solo)",
                _fmt_pct(fam_s.get(best_solo_fam, {}).get("mean_solo_f1", 0.0)),
                f"{best_solo_fam} (média em 5 estágios)",
                C_ROAST, C_CREAM,
            )
            _add_card(
                s_xaib, 9.85, 5.88, 2.9, 1.12, "Contribuição Única (LOFO)",
                f"{fam_s.get(best_lofo_fam, {}).get('mean_lofo_drop', 0)*100:+.1f} p.p.",
                f"{best_lofo_fam} (única não substituível por cor)",
                C_CHERRY, C_CREAM,
            )

    # Slide extra condicional: Produção Edge/Mobile — ONNX + INT8 + Arquitetura Mobile (Sessão 9)
    onnx_p = RESULTS_DIR / "onnx_edge_benchmark.json"
    fig16 = FIGURES_DIR / "fig16_producao_onnx_edge.png"
    if onnx_p.exists() and fig16.exists():
        ob = json.loads(onnx_p.read_text(encoding="utf-8"))
        os_sum = ob.get("summary", {})
        s_edge = prs.slides.add_slide(blank)
        _set_slide_bg(s_edge, C_WHITE)
        _add_header(
            s_edge,
            "Produção Edge/Mobile: Exportação ONNX, INT8 e Benchmark nos 3 Pilares",
            f"{os_sum.get('n_models_exported', 8)} modelos reais exportados e verificados (opset 17, Batch=1): CPU Edge Multi-Thread vs. Mobile 1-Core — Sessão 9",
            len(prs.slides),
        )
        _add_picture_fit(s_edge, fig16, 0.30, 0.98, 12.7, 4.82)
        _add_card(
            s_edge, 0.55, 5.88, 2.9, 1.12, "Speedup ONNX (Edge MT)",
            f"{os_sum.get('mean_speedup_edge_mt', 0):.2f}× médio",
            f"Pico de até {os_sum.get('max_speedup_edge_mt', 0):.2f}× vs. PyTorch CPU",
            C_LEAF, C_CREAM,
        )
        _add_card(
            s_edge, 3.65, 5.88, 2.9, 1.12, "Speedup Mobile (1-Core)",
            f"{os_sum.get('mean_speedup_mobile_1t', 0):.2f}× médio",
            f"Pico de {os_sum.get('max_speedup_mobile_1t', 0):.2f}× em CPU restrita",
            C_CHERRY, C_CREAM,
        )
        _add_card(
            s_edge, 6.75, 5.88, 2.9, 1.12, "Compressão INT8 (QUInt8)",
            f"-{os_sum.get('mean_int8_compression_pct', 0):.0f}% disco",
            f"{os_sum.get('n_int8_supported', 0)}/{os_sum.get('n_models_exported', 8)} modelos quantizados",
            C_CARAMEL, C_CREAM,
        )
        _add_card(
            s_edge, 9.85, 5.88, 2.9, 1.12, "Pacote Mobile 3 Pilares",
            f"{os_sum.get('recommended_mobile_stack', {}).get('total_bundle_fp32_mb', 0):.1f} MB",
            "EffNet-B0 + YOLOv8n + U-Net++ (FP32)",
            C_ROAST, C_CREAM,
        )

    # =========================================================================
    # SLIDE SÍNTESE 5H (FIGURA 17): EVOLUÇÃO ANTES -> DEPOIS (SESSÕES 1-10)
    # =========================================================================
    fig16b_p = FIGURES_DIR / "fig16b_onnx_ptq_static_vs_dynamic.png"
    if fig16b_p.exists():
        s_ptq = prs.slides.add_slide(blank)
        _set_slide_bg(s_ptq, C_CREAM)
        _add_header(
            s_ptq,
            "Ablação INT8 no Teste Intocado — PTQ Estática QDQ vs. Dinâmica",
            "Resgate de fidelidade e compressão (~73%) por família arquitetural (Sessão 10)",
            len(prs.slides),
        )
        _add_picture_fit(s_ptq, fig16b_p, 0.55, 1.15, 12.2, 5.8)

    fig17_p = FIGURES_DIR / "fig17_evolucao_5h_sintese_final.png"
    if fig17_p.exists():
        s_syn = prs.slides.add_slide(blank)
        _set_slide_bg(s_syn, C_CREAM)
        _add_header(
            s_syn,
            "Evolução Consolidada — 10 Sessões de Melhoria Contínua (5h)",
            "Saltos quantitativos Antes → Depois nos 3 pilares, Cross-Dataset, Edge ONNX e linha do tempo real",
            len(prs.slides),
        )
        _add_picture_fit(s_syn, fig17_p, 0.55, 1.08, 12.2, 6.0)

    # =========================================================================
    # SLIDE FINAL: SÍNTESE, RECOMENDAÇÕES E ENTREGÁVEIS
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _set_slide_bg(s16, C_CREAM)
    _add_header(s16, "Síntese Comparativa, Conclusões e Portal Público", "Quando escolher PdI Clássico vs. Deep Learning na cadeia produtiva do café", len(prs.slides))

    rec_headers = ["Cenário Aplicado", "Tarefa", "Abordagem Recomendada", "Justificativa Experimental"]
    rec_rows = [
        ["Inspeção controlada de torra / cor", "Classificação", "PdI Clássico (SVM-RBF) ou MobileNetV3 (ONNX)", "Alta precisão cromática, baixíssima latência e interpretabilidade"],
        ["Diagnóstico foliar em campo (mobile)", "Classificação", "EfficientNet-B0 / ResNet18 (192px ONNX) + Ensemble PdI", "Alta robustez a fundo natural, sombra e complementaridade cor+textura"],
        ["Sensoriamento multiespectral (drone)", "Classificação", "Fusão RGB + Bandas Espectrais", "Captura assinatura fisiológica da ferrugem além do espectro visível"],
        ["Contagem de frutos e pragas na planta", "Detecção", "YOLOv8n / YOLO11n (480px ONNX, limiar F1 ótimo)", "Localização rápida com calibração de confiança via curvas PR/F1"],
        ["Severidade foliar (%) e maturação", "Segmentação", "DeepLabV3+ / U-Net++ + Pré-Crop PdI (ONNX 224–288px)", "Resgata classes raras (Verde/Cana) e eleva precisão/R² da severidade foliar"],
    ]
    _add_table(s16, 0.55, 1.15, 12.2, 3.35, rec_headers, rec_rows, font_size=10.5)

    _add_bullets(s16, 0.65, 4.78, 12.0, 2.2, [
        ("Entregáveis reproduzíveis", "Códigos-fonte modulares (src/), Notebooks validados ponta a ponta (local + Google Colab), Lista de Processos (P1–P10), Artigo (.docx/.md), Slides (.pptx), 26 figuras (240 DPI) e auditoria automatizada (src/audit_project.py)."),
        ("Portal Interativo (Sessão 10 concluída)", "GitHub Page publicada em https://tassid.github.io/pdi-projeto-final/ com resultados completos, evolução 5h, ablação PTQ Estática INT8, simulador de pacote Mobile ONNX, galeria (26 figuras), downloads e botão 1-clique para o Google Colab."),
    ], font_size=12.2)

    out_path = DELIVERABLES_DIR / "Apresentacao_Visao_Computacional_Cafe_PdI.pptx"
    prs.save(str(out_path))
    print(f"Apresentação salva em {out_path}")
    return out_path


if __name__ == "__main__":
    build_presentation()
