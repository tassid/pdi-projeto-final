"""Módulo de Processamento de Imagens (PdI) clássico aplicado à cafeicultura.

Implementa:
- Pré-processamento fotométrico e espacial (CLAHE em CIELAB, filtro bilateral)
- Extração de atributos clássicos (RGB, HSV, CIELAB, LBP, gradientes Sobel/Laplaciano,
  índices agronômicos de vegetação ExG, ExR, NGRDI, VARI e razão ferrugem/marrom)
- Extração de assinaturas multiespectrais (para datasets com 5 bandas espectrais)
- Segmentação clássica por cor + Otsu + morfologia matemática (baseline de PdI)
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_clahe_lab(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Aplica equalização adaptativa de histograma (CLAHE) no canal L* do espaço CIELAB."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def apply_bilateral_clahe(rgb: np.ndarray) -> np.ndarray:
    """Combina suavização preservadora de bordas (filtro bilateral) + CLAHE em CIELAB."""
    smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=40, sigmaSpace=40)
    return apply_clahe_lab(smooth, clip_limit=2.0, tile_grid=8)


def compute_lbp_hist(gray: np.ndarray, bins: int = 16) -> np.ndarray:
    """Calcula histograma compacto de Padrões Binários Locais (LBP 8-vizinhos) vetorizado."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp, bins=bins, range=(0, 256), density=False)
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def compute_agronomic_indices(rgb: np.ndarray) -> np.ndarray:
    """Calcula estatísticas de índices espectrais agronômicos (ExG, ExR, NGRDI, VARI, RustRatio)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    s = r + g + b + 1e-6
    rn, gn, bn = r / s, g / s, b / s

    exg = 2.0 * gn - rn - bn  # Excess Green (vigor foliar)
    exr = 1.4 * rn - gn  # Excess Red (maturação / lesão amarelada-avermelhada)
    ngrdi = (g - r) / (g + r + 1e-6)  # Normalized Green-Red Difference Index
    vari = (g - r) / (g + r - b + 1e-6)  # Visible Atmospherically Resistant Index
    vari = np.clip(vari, -2.0, 2.0)

    # Razões de cor úteis para ferrugem (laranja/amarelo) e torra/necrose (marrom/escuro)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow_orange_ratio = np.mean((h >= 8) & (h <= 32) & (sat >= 60) & (val >= 50))
    green_ratio = np.mean((h >= 33) & (h <= 90) & (sat >= 40) & (val >= 40))
    red_cherry_ratio = np.mean(((h <= 10) | (h >= 165)) & (sat >= 70) & (val >= 40))
    dark_ratio = np.mean(val < 65)

    feats = []
    for idx_map in (exg, exr, ngrdi, vari):
        feats.extend([
            float(np.mean(idx_map)),
            float(np.std(idx_map)),
            float(np.percentile(idx_map, 10)),
            float(np.percentile(idx_map, 50)),
            float(np.percentile(idx_map, 90)),
        ])
    feats.extend([
        float(yellow_orange_ratio),
        float(green_ratio),
        float(red_cherry_ratio),
        float(dark_ratio),
    ])
    return np.array(feats, dtype=np.float32)


def extract_pdi_features(rgb: np.ndarray, resize_to: int = 128, use_clahe: bool = False) -> np.ndarray:
    """Extrai vetor de atributos clássico de PdI (cor RGB/HSV/CIELAB + textura + índices agronômicos).

    Retorna vetor float32 de dimensão fixa (~114 atributos).
    """
    img = cv2.resize(rgb, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
    if use_clahe:
        img = apply_clahe_lab(img)

    # 1. Estatísticas RGB (média, desvio, q25, q75) -> 12
    rgb_f = img.astype(np.float32) / 255.0
    rgb_stats = []
    for c in range(3):
        ch = rgb_f[:, :, c]
        rgb_stats.extend([
            float(ch.mean()),
            float(ch.std()),
            float(np.percentile(ch, 25)),
            float(np.percentile(ch, 75)),
        ])

    # 2. Histogramas HSV (H: 16, S: 8, V: 8) -> 32
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    hsv_hist = np.concatenate([
        h_hist / (h_hist.sum() + 1e-6),
        s_hist / (s_hist.sum() + 1e-6),
        v_hist / (v_hist.sum() + 1e-6),
    ])

    # 3. Histogramas CIELAB (L: 8, a*: 8, b*: 8) + médias/desvios (6) -> 30
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab_parts = []
    for c in range(3):
        hist_c = cv2.calcHist([lab], [c], None, [8], [0, 256]).flatten()
        lab_parts.append(hist_c / (hist_c.sum() + 1e-6))
    lab_stats = np.array(
        [lab[:, :, c].mean() / 255.0 for c in range(3)]
        + [lab[:, :, c].std() / 255.0 for c in range(3)],
        dtype=np.float32,
    )

    # 4. Textura: LBP (16) + Sobel + Laplaciano (4) -> 20
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp_hist = compute_lbp_hist(gray, bins=16)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    edge_stats = np.array(
        [
            float(mag.mean() / 255.0),
            float(mag.std() / 255.0),
            float(np.abs(lap).mean() / 255.0),
            float(lap.var() / (255.0 * 255.0)),
        ],
        dtype=np.float32,
    )

    # 5. Índices agronômicos -> 24
    agro = compute_agronomic_indices(img)

    return np.concatenate([
        np.array(rgb_stats, dtype=np.float32),
        hsv_hist.astype(np.float32),
        np.concatenate(lab_parts).astype(np.float32),
        lab_stats,
        lbp_hist,
        edge_stats,
        agro,
    ])


def get_pdi_feature_names() -> list[str]:
    """Retorna os 118 nomes exatos (na ordem posicional) do vetor de extract_pdi_features()."""
    names: list[str] = []
    # 1. RGB (12)
    for ch in ("R", "G", "B"):
        for st in ("mean", "std", "q25", "q75"):
            names.append(f"RGB_{ch}_{st}")
    # 2. HSV hist (32)
    for b in range(16):
        names.append(f"HSV_H_b{b:02d}")
    for b in range(8):
        names.append(f"HSV_S_b{b:02d}")
    for b in range(8):
        names.append(f"HSV_V_b{b:02d}")
    # 3. CIELAB hist (24) + stats (6) = 30
    for ch in ("L", "a", "b"):
        for b in range(8):
            names.append(f"LAB_{ch}_b{b:02d}")
    for st in ("mean", "std"):
        for ch in ("L", "a", "b"):
            names.append(f"LAB_{ch}_{st}")
    # 4. Textura: LBP (16) + Bordas/Gradientes (4) = 20
    for b in range(16):
        names.append(f"LBP_b{b:02d}")
    names.extend(["Sobel_mag_mean", "Sobel_mag_std", "Laplacian_abs_mean", "Laplacian_var"])
    # 5. Índices Agronômicos (24)
    for idx_name in ("ExG", "ExR", "NGRDI", "VARI"):
        for st in ("mean", "std", "p10", "p50", "p90"):
            names.append(f"Agro_{idx_name}_{st}")
    names.extend([
        "Agro_yellow_orange_ratio",
        "Agro_green_ratio",
        "Agro_red_cherry_ratio",
        "Agro_dark_ratio",
    ])
    return names


def get_pdi_feature_groups() -> dict[str, list[int]]:
    """Mapeia cada uma das 5 famílias clássicas de PdI aos índices correspondentes (0..117)."""
    return {
        "Cor RGB": list(range(0, 12)),
        "Cor HSV": list(range(12, 44)),
        "Cor CIELAB": list(range(44, 74)),
        "Textura (LBP+Bordas)": list(range(74, 94)),
        "Índices Agronômicos": list(range(94, 118)),
    }


def extract_multispec_features(bands_bytes: bytes, shape: list[int], dtype_str: str) -> np.ndarray:
    """Extrai estatísticas espectrais e razões normalizadas das 5 bandas multiespectrais."""
    dt = np.dtype(dtype_str)
    arr = np.frombuffer(bands_bytes, dtype=dt).reshape(shape).astype(np.float32)
    # Normaliza cada banda de forma robusta para escala [0, 1]
    max_val = 65535.0 if dt == np.uint16 else 255.0
    arr = arr / max_val
    # Ignora fundo preto (pixels onde todas as bandas são ~0)
    fg = arr.sum(axis=0) > 1e-4
    feats = []
    band_means = []
    for b in range(arr.shape[0]):
        vals = arr[b][fg] if fg.any() else arr[b].ravel()
        m = float(np.mean(vals))
        band_means.append(m)
        feats.extend([
            m,
            float(np.std(vals)),
            float(np.percentile(vals, 10)),
            float(np.percentile(vals, 50)),
            float(np.percentile(vals, 90)),
        ])
    # Razões espectrais normalizadas entre todos os pares de bandas (análogo a NDVI/NDRE)
    n_b = len(band_means)
    for i in range(n_b):
        for j in range(i + 1, n_b):
            vi = arr[i][fg] if fg.any() else arr[i].ravel()
            vj = arr[j][fg] if fg.any() else arr[j].ravel()
            nd = (vi - vj) / (vi + vj + 1e-5)
            feats.extend([float(np.mean(nd)), float(np.std(nd))])
    return np.array(feats, dtype=np.float32)


def segment_leaf_lesion_pdi(rgb: np.ndarray) -> np.ndarray:
    """Segmentação clássica de PdI para lesões foliares de café (ferrugem e olho-de-galo).

    Combina:
    1) Isolamento da folha (remoção de fundo claro/escuro em HSV + Otsu)
    2) Realce cromático de manchas cloróticas/ferruginosas/necróticas em CIELAB (a*, b*) e HSV
    3) Morfologia matemática (abertura + fechamento) para remover ruído pontual.
    Retorna máscara binária uint8 (0 = fundo/sadio, 1 = lesão).
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    # Folha presente (excluindo fundo branco ou muito dessaturado)
    leaf_mask = ((s > 28) & (v > 25) & (v < 248)).astype(np.uint8)
    # Limiarização de Otsu no canal 'a*' (verde -> a* baixo; lesão amarela/marrom/laranja -> a* alto)
    a_leaf = a_ch.copy()
    a_leaf[leaf_mask == 0] = int(np.median(a_ch[leaf_mask > 0])) if leaf_mask.any() else 128
    otsu_thr, _ = cv2.threshold(a_leaf, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Regra cromática agronômica: pixels dentro da folha com deslocamento amarelo/laranja/marrom
    lesion_raw = (
        (leaf_mask > 0)
        & (
            (a_ch > max(int(otsu_thr), 124))
            | ((h < 34) & (s > 55) & (b_ch > 138))
        )
    ).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(lesion_raw, cv2.MORPH_OPEN, kernel_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close)
    return clean


def segment_cherry_pdi_binary(rgb: np.ndarray) -> np.ndarray:
    """Segmentação clássica de PdI para frutos/cerejas de café (foreground vs. fundo) via CIELAB + Otsu."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Destaca frutos coloridos (vermelho/amarelo/verde saturado) contra fundo neutro/escuro
    chroma = np.sqrt(
        (lab[:, :, 1].astype(np.float32) - 128.0) ** 2
        + (lab[:, :, 2].astype(np.float32) - 128.0) ** 2
    )
    chroma_u8 = np.clip(chroma * 2.0, 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(chroma_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = ((otsu > 0) & (hsv[:, :, 2] > 30)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    return fg
