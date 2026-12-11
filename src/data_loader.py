"""Carregadores padronizados de todos os 13 datasets públicos de café do Hugging Face Hub.

Garante:
- Conversão segura para RGB (uint8) com redimensionamento controlado para eficiência em memória
- Limpeza de rótulos ruidosos (ex.: unificação de 'ferrugemw' -> 'ferrugem')
- Particionamento estratificado determinístico (SEED=42), respeitando splits oficiais quando existem
- Divisão agrupada por leaf_id na segmentação foliar para evitar vazamento entre faces adaxial/abaxial
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import snapshot_download
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from config import CLS_MAX_SAMPLES, SEED
from src.pdi_features import extract_multispec_features


def _to_rgb_resized(img: Image.Image, max_side: int = 256) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return rgb


def _stratified_subsample(
    indices: np.ndarray,
    labels: np.ndarray,
    max_samples: int,
    seed: int = SEED,
) -> np.ndarray:
    if len(indices) <= max_samples:
        return indices
    sss = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
    sel, _ = next(sss.split(indices, labels))
    return indices[sel]


def _stratified_70_15_15(
    n_items: int,
    labels: np.ndarray,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n_items)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(sss1.split(idx, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_rel, te_rel = next(sss2.split(tmp_idx, labels[tmp_idx]))
    return tr_idx, tmp_idx[va_rel], tmp_idx[te_rel]


# ---------------------------------------------------------------------------
# CLASSIFICAÇÃO (8 datasets de café no Hugging Face)
# ---------------------------------------------------------------------------

def load_classification_dataset(key: str, max_samples: int = CLS_MAX_SAMPLES) -> Dict[str, Any]:
    """Carrega e padroniza qualquer um dos 8 datasets de classificação de café."""
    rng = np.random.default_rng(SEED)

    if key == "coffee_leaf_multi":
        hf_id = "brainer-fp66/coffee-leaf-diseases"
        # Carrega splits oficiais em Parquet (sem milhares de requisições HTTP soltas)
        ds_tr = load_dataset(hf_id, split="train")
        ds_va = load_dataset(hf_id, split="validation")
        ds_te = load_dataset(hf_id, split="test")
        class_names = list(ds_tr.features["label"].names)

        y_tr_all = np.array(ds_tr["label"], dtype=np.int64)
        sel_tr = _stratified_subsample(np.arange(len(ds_tr)), y_tr_all, min(700, len(ds_tr)))
        imgs_tr = [_to_rgb_resized(ds_tr[int(i)]["image"], max_side=256) for i in sel_tr]
        y_tr = y_tr_all[sel_tr]

        y_va_all = np.array(ds_va["label"], dtype=np.int64)
        sel_va = _stratified_subsample(np.arange(len(ds_va)), y_va_all, min(200, len(ds_va)))
        imgs_va = [_to_rgb_resized(ds_va[int(i)]["image"], max_side=256) for i in sel_va]
        y_va = y_va_all[sel_va]

        y_te_all = np.array(ds_te["label"], dtype=np.int64)
        sel_te = _stratified_subsample(np.arange(len(ds_te)), y_te_all, min(220, len(ds_te)))
        imgs_te = [_to_rgb_resized(ds_te[int(i)]["image"], max_side=256) for i in sel_te]
        y_te = y_te_all[sel_te]

        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "Doenças Foliares (5 cls)",
            "stage": "Folha / Fitossanidade",
            "total_hf": len(ds_tr) + len(ds_va) + len(ds_te),
            "class_names": class_names,
            "train": (imgs_tr, y_tr),
            "val": (imgs_va, y_va),
            "test": (imgs_te, y_te),
            "extra": None,
        }

    if key == "rust_multispec":
        ds = load_dataset("Project-AgML/coffee_rust_multispec_classification", split="train")
        class_names = list(ds.features["label"].names)
        y_all = np.array(ds["label"], dtype=np.int64)
        sel = _stratified_subsample(np.arange(len(ds)), y_all, max_samples)
        imgs = []
        ms_feats = []
        for i in sel:
            row = ds[int(i)]
            imgs.append(_to_rgb_resized(row["rgb"], max_side=256))
            ms_feats.append(extract_multispec_features(row["bands"], row["bands_shape"], row["bands_dtype"]))
        ms_mat = np.vstack(ms_feats)
        y = y_all[sel]
        tr, va, te = _stratified_70_15_15(len(imgs), y)
        return {
            "key": key,
            "hf_id": "Project-AgML/coffee_rust_multispec_classification",
            "short_title": "Ferrugem Multiespectral",
            "stage": "Folha / Multiespectral",
            "total_hf": len(ds),
            "class_names": class_names,
            "train": ([imgs[i] for i in tr], y[tr]),
            "val": ([imgs[i] for i in va], y[va]),
            "test": ([imgs[i] for i in te], y[te]),
            "extra": {
                "ms_train": np.vstack([ms_mat[tr], ms_mat[va]]),
                "ms_test": ms_mat[te],
            },
        }

    if key == "bean_roast":
        ds = load_dataset("InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification", split="train")
        class_names = list(ds.features["label"].names)
        splits = ds["split"]
        y_all = np.array(ds["label"], dtype=np.int64)
        tr_all = np.array([i for i, s in enumerate(splits) if str(s).lower() == "train"], dtype=np.int64)
        te_all = np.array([i for i, s in enumerate(splits) if str(s).lower() == "test"], dtype=np.int64)

        if len(te_all) >= 40 and len(tr_all) >= 100:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED)
            tr_rel, va_rel = next(sss.split(tr_all, y_all[tr_all]))
            tr_idx, va_idx, te_idx = tr_all[tr_rel], tr_all[va_rel], te_all
            imgs_tr = [_to_rgb_resized(ds[int(i)]["image"], max_side=256) for i in tr_idx]
            imgs_va = [_to_rgb_resized(ds[int(i)]["image"], max_side=256) for i in va_idx]
            imgs_te = [_to_rgb_resized(ds[int(i)]["image"], max_side=256) for i in te_idx]
            return {
                "key": key,
                "hf_id": "InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification",
                "short_title": "Torra de Grãos (Robusta)",
                "stage": "Grão Torrado",
                "total_hf": len(ds),
                "class_names": class_names,
                "train": (imgs_tr, y_all[tr_idx]),
                "val": (imgs_va, y_all[va_idx]),
                "test": (imgs_te, y_all[te_idx]),
                "extra": None,
            }

    if key == "bean_species_roast":
        # Carrega direto do Parquet auto-convertido (1 única requisição HTTP em vez de 2.001 JPGs!)
        parquet_url = (
            "https://huggingface.co/datasets/turasa22/coffee-beans-2000-raw/"
            "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
        )
        ds = load_dataset("parquet", data_files=parquet_url, split="train")
        raw_str = list(ds["label"])
        class_names = sorted(set(raw_str))
        l2i = {c: i for i, c in enumerate(class_names)}
        y_all = np.array([l2i[c] for c in raw_str], dtype=np.int64)
        sel = _stratified_subsample(np.arange(len(ds)), y_all, max_samples)
        imgs = [_to_rgb_resized(ds[int(i)]["image"], max_side=256) for i in sel]
        y = y_all[sel]
        tr, va, te = _stratified_70_15_15(len(imgs), y)
        return {
            "key": key,
            "hf_id": "turasa22/coffee-beans-2000-raw",
            "short_title": "Espécie × Torra (Aráb/Rob)",
            "stage": "Grão Torrado",
            "total_hf": len(ds),
            "class_names": class_names,
            "train": ([imgs[i] for i in tr], y[tr]),
            "val": ([imgs[i] for i in va], y[va]),
            "test": ([imgs[i] for i in te], y[te]),
            "extra": None,
        }

    # Datasets padrão Parquet com colunas (image, label: ClassLabel)
    standard_specs = {
        "rocole_leaf": (
            "InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification",
            "RoCoLe (Folha Robusta)",
            "Folha / Fitossanidade",
        ),
        "jmuben_leaf": (
            "InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification",
            "JMuBEN (Folha Arábica)",
            "Folha / Fitossanidade",
        ),
        "cherry_ripening": (
            "InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio",
            "Maturação de Cerejas",
            "Fruto / Maturação",
        ),
        "bean_quality": (
            "Project-AgML/coffee_bean_quality_classification",
            "Qualidade/Peneira Grão",
            "Grão Cru / Qualidade",
        ),
    }
    if key not in standard_specs:
        raise ValueError(f"Dataset de classificação desconhecido: {key}")

    hf_id, short_title, stage = standard_specs[key]
    ds = load_dataset(hf_id, split="train")
    class_names = [n.replace("coffee___", "") for n in ds.features["label"].names]
    y_all = np.array(ds["label"], dtype=np.int64)
    sel = _stratified_subsample(np.arange(len(ds)), y_all, max_samples)
    imgs = [_to_rgb_resized(ds[int(i)]["image"], max_side=256) for i in sel]
    y = y_all[sel]
    tr, va, te = _stratified_70_15_15(len(imgs), y)
    return {
        "key": key,
        "hf_id": hf_id,
        "short_title": short_title,
        "stage": stage,
        "total_hf": len(ds),
        "class_names": class_names,
        "train": ([imgs[i] for i in tr], y[tr]),
        "val": ([imgs[i] for i in va], y[va]),
        "test": ([imgs[i] for i in te], y[te]),
        "extra": None,
    }


# ---------------------------------------------------------------------------
# DETECÇÃO DE OBJETOS (3 datasets de café no Hugging Face)
# ---------------------------------------------------------------------------

def load_detection_dataset(key: str) -> Dict[str, Any]:
    """Carrega e limpa anotações COCO [x, y, w, h] dos 3 datasets de detecção em café."""
    rng = np.random.default_rng(SEED)

    if key == "decafia_leaf_det":
        hf_id = "InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec"
        ds = load_dataset(hf_id, split="train")
        class_names = list(ds.features["objects"]["categories"].feature.names)
        by_split: Dict[str, List[int]] = defaultdict(list)
        for i, sp in enumerate(ds["split"]):
            sp_n = "val" if str(sp).lower() in ("val", "validation") else str(sp).lower()
            by_split[sp_n].append(i)

        caps = {"train": 420, "val": 110, "test": 110}
        samples = []
        for sp_n, cap in caps.items():
            idxs = by_split.get(sp_n, [])
            if len(idxs) > cap:
                idxs = rng.choice(idxs, size=cap, replace=False).tolist()
            for i in idxs:
                row = ds[int(i)]
                objs = row["objects"]
                if not objs["bbox"]:
                    continue
                samples.append({
                    "image": np.array(row["image"].convert("RGB")),
                    "bboxes": objs["bbox"],
                    "labels": objs["categories"],
                    "split": sp_n,
                })
        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "DeCafIA (Doenças em Campo)",
            "total_hf": len(ds),
            "class_names": class_names,
            "samples": samples,
        }

    if key == "agml_coffee_det":
        hf_id = "Project-AgML/coffee_detection"
        # Streaming evita baixar 1,55 GB completo mantendo cobertura multi-batch e multi-classe
        ds_stream = load_dataset(hf_id, split="train", streaming=True)
        class_names = list(ds_stream.features["objects"]["categories"].feature.names)
        raw_items = []
        for idx, row in enumerate(ds_stream):
            objs = row["objects"]
            if not objs["bbox"]:
                continue
            raw_items.append({
                "image": np.array(row["image"].convert("RGB")),
                "bboxes": objs["bbox"],
                "labels": objs["categories"],
            })
            if len(raw_items) >= 480:
                break
        perm = rng.permutation(len(raw_items))
        n = len(perm)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        samples = []
        for rank, p in enumerate(perm):
            sp = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
            item = raw_items[int(p)]
            item["split"] = sp
            samples.append(item)
        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "AgML Frutos por Maturação",
            "total_hf": 3254,
            "class_names": class_names,
            "samples": samples,
        }

    if key == "br_rust_miner_det":
        hf_id = "InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete"
        ds_stream = load_dataset(hf_id, split="train", streaming=True)
        raw_names = list(ds_stream.features["objects"]["categories"].feature.names)
        # Limpeza de dados real: unifica typo 'ferrugemw' -> 'ferrugem'
        clean_names = ["bicho_mineiro", "ferrugem"]
        remap = {}
        for cid, cname in enumerate(raw_names):
            cl = cname.lower()
            remap[cid] = 0 if "bicho" in cl or "miner" in cl else 1

        raw_items = []
        cleaned_typos = 0
        for row in ds_stream:
            objs = row["objects"]
            if not objs["bbox"]:
                continue
            orig_rgb = np.array(row["image"].convert("RGB"))
            h0, w0 = orig_rgb.shape[:2]
            # Redimensiona 4000x2250 -> 640px ajustando coordenadas COCO proporcionalmente
            scale = min(1.0, 640.0 / max(h0, w0))
            if scale < 1.0:
                rgb_s = cv2.resize(orig_rgb, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
                bboxes_s = [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in objs["bbox"]]
            else:
                rgb_s = orig_rgb
                bboxes_s = objs["bbox"]

            new_cats = []
            for c in objs["categories"]:
                if c < len(raw_names) and raw_names[c] == "ferrugemw":
                    cleaned_typos += 1
                new_cats.append(remap.get(int(c), 1))

            raw_items.append({
                "image": rgb_s,
                "bboxes": bboxes_s,
                "labels": new_cats,
            })
            if len(raw_items) >= 260:
                break

        perm = rng.permutation(len(raw_items))
        n = len(perm)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        samples = []
        for rank, p in enumerate(perm):
            sp = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
            item = raw_items[int(p)]
            item["split"] = sp
            samples.append(item)
        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "Lavoura BR (Ferrugem/Mineiro)",
            "total_hf": 542,
            "class_names": clean_names,
            "samples": samples,
            "data_cleaning_note": f"Unificados {cleaned_typos} rótulos com erro de digitação ('ferrugemw' -> 'ferrugem').",
        }

    raise ValueError(f"Dataset de detecção desconhecido: {key}")


# ---------------------------------------------------------------------------
# SEGMENTAÇÃO DE IMAGENS (2 datasets de café no Hugging Face)
# ---------------------------------------------------------------------------

def load_segmentation_dataset(key: str) -> Dict[str, Any]:
    """Carrega os 2 datasets reais de segmentação de café (Cerejas 6 classes e Lesões Foliares)."""
    if key == "cherry_maturity_seg":
        hf_id = "InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete"
        ds = load_dataset(hf_id, split="train")
        class_names = ["Fundo", "Verde", "Cana", "Cereja", "Passa", "Seco"]
        tr_i, tr_m, va_i, va_m, te_i, te_m = [], [], [], [], [], []
        for row in ds:
            rgb = np.array(row["image"].convert("RGB"))
            msk = np.clip(np.array(row["mask"].convert("L")), 0, 5).astype(np.uint8)
            sp = str(row["split"]).lower()
            if sp == "train":
                tr_i.append(rgb)
                tr_m.append(msk)
            elif sp in ("val", "validation"):
                va_i.append(rgb)
                va_m.append(msk)
            else:
                te_i.append(rgb)
                te_m.append(msk)
        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "Cerejas por Maturação (6 cls)",
            "total_hf": len(ds),
            "class_names": class_names,
            "train": (tr_i, tr_m),
            "val": (va_i, va_m),
            "test": (te_i, te_m),
        }

    if key == "leaf_lesion_seg":
        hf_id = "cchery2001/pg26038-coffee-leaf-samples"
        snap = Path(snapshot_download(hf_id, repo_type="dataset"))
        df = pd.read_csv(snap / "metadata.csv")
        imgs, masks, groups, categories = [], [], [], []
        for _, row in df.iterrows():
            cat = str(row["category"]).strip()
            fname = str(row["file"]).strip()
            img_p = snap / "images" / cat / fname
            if not img_p.exists():
                continue
            rgb = _to_rgb_resized(Image.open(img_p), max_side=512)
            msk_p = snap / "masks" / cat / fname
            if bool(row.get("has_mask", False)) and msk_p.exists():
                m_raw = np.array(Image.open(msk_p).convert("L"))
                m_raw = cv2.resize(m_raw, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                msk = (m_raw > 127).astype(np.uint8)
            else:
                msk = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
            imgs.append(rgb)
            masks.append(msk)
            groups.append(str(row["leaf_id"]))
            categories.append(cat)

        # Split agrupado por leaf_id (impede vazamento entre face abaxial e adaxial da mesma folha)
        idx = np.arange(len(imgs))
        groups_arr = np.array(groups)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.32, random_state=SEED)
        tr_idx, tmp_idx = next(gss1.split(idx, groups=groups_arr))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
        va_rel, te_rel = next(gss2.split(tmp_idx, groups=groups_arr[tmp_idx]))
        va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

        return {
            "key": key,
            "hf_id": hf_id,
            "short_title": "Lesões Foliares e Severidade",
            "total_hf": len(imgs),
            "class_names": ["Fundo/Sadia", "Lesao"],
            "train": ([imgs[i] for i in tr_idx], [masks[i] for i in tr_idx]),
            "val": ([imgs[i] for i in va_idx], [masks[i] for i in va_idx]),
            "test": ([imgs[i] for i in te_idx], [masks[i] for i in te_idx]),
            "test_categories": [categories[i] for i in te_idx],
            "split_note": f"Split agrupado por leaf_id ({len(set(groups))} folhas únicas; 0 vazamento entre faces adaxial/abaxial).",
        }

    raise ValueError(f"Dataset de segmentação desconhecido: {key}")
