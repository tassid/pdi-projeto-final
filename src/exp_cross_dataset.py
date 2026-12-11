"""Sessão 4 de Refinamento Contínuo (5h): Experimento Cross-Dataset Generalization
(Transferência Zero-Shot, Multi-Source LODO e Adaptação Few-Shot entre bases de folhas de café).

Avalia a generalização real fora da distribuição (Out-of-Distribution / Domain Shift) entre
os 3 datasets públicos independentes de folhas de café no Hugging Face Hub:
  1. coffee_leaf_multi (brainer-fp66/coffee-leaf-diseases)      — Arábica em campo (5 cls)
  2. jmuben_leaf       (InriaXagriscienceFM/...jmuben...)       — Arábica controlado (5 cls)
  3. rocole_leaf       (InriaXagriscienceFM/...rocole...)       — Robusta em campo (3 cls)

Protocolo científico sem vazamento:
  - Tarefa A (Matriz Completa 3x3 — 2 classes comuns: Healthy vs. Rust):
      Todos os 6 pares direcionados Zero-Shot + 3 diagonais In-Domain nos modelos:
      PdI-RF, PdI-SVM, PdI-SVM+CLAHE, MobileNetV3-Small (160px), ResNet18 (160px) e
      ResNet18 + Domain Augmentation (CLAHE + GrayWorld + ColorJitter forte + RandomResizedCrop).
  - Tarefa B (Transferência Multiclasse Rica):
      * 4 classes comuns Arábica <-> Arábica (coffee_leaf_multi <-> jmuben_leaf):
        Healthy, Miner, Phoma, Rust.
      * 3 classes comuns Interespécies Arábica <-> Robusta (coffee_leaf_multi <-> rocole_leaf):
        Healthy, Red Spider Mite, Rust.
      * Projeção Zero-Shot direta dos checkpoints 192px refinados na Sessão 3
        (ResNet18-192 e EfficientNet-B0-192) para verificar se maior capacidade/resolução
        aumenta a generalização ou o sobreajuste ao domínio de origem.
  - Tarefa C (Multi-Source Leave-One-Dataset-Out — LODO):
      Treino conjunto nos 2 outros domínios e teste Zero-Shot no 3º domínio nunca visto.
  - Tarefa D (Diagnóstico Fotométrico CIELAB + Adaptação Few-Shot no Domínio Alvo):
      Quantificação do shift fotométrico (distância de Wasserstein em L*a*b*, saturação e
      fração de fundo) + curva Few-Shot (0, 5, 10, 20, 40 fotos/classe do domínio alvo)
      comparando embeddings congelados ResNet18 vs. atributos clássicos PdI-118.

Saídas:
  - results/cross_dataset_results.json
  - results/figures/fig12_cross_dataset.png
  - results/figures/fig12b_domain_shift_diagnostico.png
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.data_loader import load_classification_dataset
from src.pdi_features import apply_clahe_lab, extract_pdi_features

NUM_CPU_THREADS = os.cpu_count() or 8
torch.set_num_threads(NUM_CPU_THREADS)

DOMAINS = ["coffee_leaf_multi", "jmuben_leaf", "rocole_leaf"]

DOMAIN_META = {
    "coffee_leaf_multi": {
        "short": "Doenças Foliares\n(Arábica Campo)",
        "label": "Doenças Foliares (Arábica)",
        "species": "Coffea arabica",
        "env": "Campo / Misto",
    },
    "jmuben_leaf": {
        "short": "JMuBEN\n(Arábica Control.)",
        "label": "JMuBEN (Arábica)",
        "species": "Coffea arabica",
        "env": "Fundo controlado",
    },
    "rocole_leaf": {
        "short": "RoCoLe\n(Robusta Campo)",
        "label": "RoCoLe (Robusta)",
        "species": "Coffea canephora",
        "env": "Campo aberto",
    },
}

# Mapeamento taxonômico canônico rigoroso entre os 3 datasets
CANONICAL_MAP = {
    "coffee_leaf_multi": {
        "Healthy": "healthy",
        "Miner": "miner",
        "Phoma": "phoma",
        "Red Spider Mite": "red_spider_mite",
        "Rust": "rust",
    },
    "jmuben_leaf": {
        "Cerscospora": "cercospora",
        "Healthy": "healthy",
        "Leaf rust": "rust",
        "Miner": "miner",
        "Phoma": "phoma",
    },
    "rocole_leaf": {
        "healthy": "healthy",
        "red_spider_mite": "red_spider_mite",
        "rust": "rust",
    },
}

CLASS_PT = {
    "healthy": "Sadia",
    "rust": "Ferrugem",
    "miner": "Bicho-Mineiro",
    "phoma": "Phoma",
    "red_spider_mite": "Ácaro-Vermelho",
    "cercospora": "Cercospora",
}

WEIGHTS_DIR = DATA_DIR / "cls_refined_weights"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def apply_gray_world(rgb: np.ndarray) -> np.ndarray:
    """Constância de cor Gray-World para atenuar desvios de iluminação entre sensores."""
    arr = rgb.astype(np.float32)
    mean_rgb = arr.mean(axis=(0, 1)) + 1e-6
    gray = float(mean_rgb.mean())
    scaled = arr * (gray / mean_rgb)
    return np.clip(scaled, 0, 255).astype(np.uint8)


class RandomDomainPhotometric:
    """Aumento fotométrico de generalização de domínio (CLAHE + Gray-World estocásticos)."""

    def __init__(self, p_clahe: float = 0.5, p_gw: float = 0.4) -> None:
        self.p_clahe = p_clahe
        self.p_gw = p_gw

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb
        if np.random.rand() < self.p_gw:
            out = apply_gray_world(out)
        if np.random.rand() < self.p_clahe:
            out = apply_clahe_lab(out, clip_limit=float(np.random.uniform(1.5, 3.0)), tile_grid=8)
        return out


class LeafTensorDataset(Dataset):
    def __init__(
        self,
        images: List[np.ndarray],
        labels: np.ndarray,
        transform=None,
        pre_fn=None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform
        self.pre_fn = pre_fn

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        if self.pre_fn is not None:
            img = self.pre_fn(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def make_cnn_transforms(img_size: int = 160, domain_aug: bool = False):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if domain_aug:
        train_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(img_size, scale=(0.74, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.4),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.32, contrast=0.32, saturation=0.28, hue=0.05),
            transforms.RandomGrayscale(p=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        pre_fn = RandomDomainPhotometric(p_clahe=0.5, p_gw=0.4)
    else:
        train_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(18),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        pre_fn = None

    eval_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf, pre_fn


def compute_eval_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    n_cls = len(class_names)
    labels_idx = list(range(n_cls))
    f1_per = f1_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    auroc = None
    try:
        if n_cls == 2 and len(np.unique(y_true)) == 2:
            auroc = round(float(roc_auc_score(y_true, probs[:, 1])), 4)
        elif n_cls > 2 and len(np.unique(y_true)) == n_cls:
            auroc = round(float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")), 4)
    except Exception:
        auroc = None

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "auroc": auroc,
        "per_class_f1": {class_names[i]: round(float(f1_per[i]), 4) for i in range(n_cls)},
        "confusion_matrix": cm.tolist(),
    }


def load_all_leaf_domains() -> Dict[str, Dict[str, Any]]:
    """Carrega os 3 datasets foliares com rótulos canônicos e pré-extrai atributos PdI."""
    loaded: Dict[str, Dict[str, Any]] = {}
    for key in DOMAINS:
        t0 = time.perf_counter()
        raw = load_classification_dataset(key)
        cmap = CANONICAL_MAP[key]
        orig_names = raw["class_names"]
        idx_to_canon = {i: cmap[name] for i, name in enumerate(orig_names)}

        splits_out: Dict[str, Dict[str, Any]] = {}
        for sp in ("train", "val", "test"):
            imgs, y_orig = raw[sp]
            y_canon = [idx_to_canon[int(v)] for v in y_orig]
            x_pdi = np.vstack([extract_pdi_features(im, resize_to=128, use_clahe=False) for im in imgs])
            x_pdi_clahe = np.vstack([
                extract_pdi_features(apply_gray_world(im), resize_to=128, use_clahe=True) for im in imgs
            ])
            splits_out[sp] = {
                "images": imgs,
                "y_orig": np.asarray(y_orig, dtype=np.int64),
                "y_canon": y_canon,
                "x_pdi": x_pdi,
                "x_pdi_clahe": x_pdi_clahe,
            }

        dt = time.perf_counter() - t0
        loaded[key] = {
            "key": key,
            "hf_id": raw["hf_id"],
            "short_title": raw["short_title"],
            "orig_class_names": orig_names,
            "canon_class_names": [idx_to_canon[i] for i in range(len(orig_names))],
            "splits": splits_out,
        }
        print(
            f"[LOAD] {key:18s} | tr={len(splits_out['train']['images'])} "
            f"va={len(splits_out['val']['images'])} te={len(splits_out['test']['images'])} "
            f"| classes={loaded[key]['canon_class_names']} | {dt:.1f}s",
            flush=True,
        )
    return loaded


def subset_split(
    domain_data: Dict[str, Any],
    split_name: str,
    target_classes: List[str],
) -> Dict[str, Any]:
    """Filtra um split mantendo apenas amostras pertencentes a target_classes."""
    sp = domain_data["splits"][split_name]
    c2i = {c: i for i, c in enumerate(target_classes)}
    keep = [idx for idx, c in enumerate(sp["y_canon"]) if c in c2i]
    imgs = [sp["images"][i] for i in keep]
    y = np.array([c2i[sp["y_canon"][i]] for i in keep], dtype=np.int64)
    return {
        "images": imgs,
        "y": y,
        "x_pdi": sp["x_pdi"][keep],
        "x_pdi_clahe": sp["x_pdi_clahe"][keep],
    }


def concat_subsets(subs: List[Dict[str, Any]]) -> Dict[str, Any]:
    imgs: List[np.ndarray] = []
    for s in subs:
        imgs.extend(s["images"])
    return {
        "images": imgs,
        "y": np.concatenate([s["y"] for s in subs]),
        "x_pdi": np.vstack([s["x_pdi"] for s in subs]),
        "x_pdi_clahe": np.vstack([s["x_pdi_clahe"] for s in subs]),
    }


def build_cnn(arch: str, num_classes: int) -> Tuple[nn.Module, List[Dict[str, Any]]]:
    if arch == "mobilenetv3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.features[-4:].parameters():
            p.requires_grad = True
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        for p in model.classifier.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": list(model.features[-4:].parameters()), "lr": 8e-4},
            {"params": list(model.classifier.parameters()), "lr": 2.2e-3},
        ]
        return model, param_groups

    if arch in ("resnet18", "resnet18_domain_aug"):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(in_f, num_classes))
        for p in model.fc.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": list(model.layer4.parameters()), "lr": 6e-4},
            {"params": list(model.fc.parameters()), "lr": 2.0e-3},
        ]
        return model, param_groups

    raise ValueError(f"Arquitetura desconhecida: {arch}")


@torch.no_grad()
def predict_cnn_probs(
    model: nn.Module,
    images: List[np.ndarray],
    eval_tf,
    device: torch.device,
    batch_size: int = 32,
    return_embeddings: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    model.eval()
    dummy_y = np.zeros(len(images), dtype=np.int64)
    loader = DataLoader(LeafTensorDataset(images, dummy_y, transform=eval_tf), batch_size=batch_size, shuffle=False)

    emb_holder: List[np.ndarray] = []
    hook = None
    if return_embeddings and hasattr(model, "avgpool"):
        def _hook(_mod, _inp, out):
            emb_holder.append(torch.flatten(out, 1).cpu().numpy())
        hook = model.avgpool.register_forward_hook(_hook)

    probs_list: List[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs_list.append(F.softmax(logits, dim=1).cpu().numpy())

    if hook is not None:
        hook.remove()

    probs = np.vstack(probs_list)
    embs = np.vstack(emb_holder) if emb_holder else None
    return probs, embs


def train_cnn_model(
    arch: str,
    train_sub: Dict[str, Any],
    val_sub: Dict[str, Any],
    num_classes: int,
    img_size: int = 160,
    epochs: int = 8,
    batch_size: int = 32,
    seed: int = SEED,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    domain_aug = arch == "resnet18_domain_aug"
    train_tf, eval_tf, pre_fn = make_cnn_transforms(img_size=img_size, domain_aug=domain_aug)

    tr_ds = LeafTensorDataset(train_sub["images"], train_sub["y"], transform=train_tf, pre_fn=pre_fn)
    va_ds = LeafTensorDataset(val_sub["images"], val_sub["y"], transform=eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    model, param_groups = build_cnn(arch, num_classes)
    model = model.to(device)

    counts = np.bincount(train_sub["y"], minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), label_smoothing=0.05)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 1
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds_v, y_v = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                logits = model(xb.to(device))
                preds_v.append(logits.argmax(dim=1).cpu().numpy())
                y_v.append(yb.numpy())
        yv_arr = np.concatenate(y_v)
        pv_arr = np.concatenate(preds_v)
        vf1 = float(f1_score(yv_arr, pv_arr, average="macro", zero_division=0))
        if vf1 >= best_val_f1:
            best_val_f1 = vf1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "epochs": epochs,
        "img_size": img_size,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_val_f1, 4),
        "train_time_s": round(train_s, 2),
    }
    return model, eval_tf, info


def fit_pdi_models(
    train_sub: Dict[str, Any],
    val_sub: Dict[str, Any],
) -> Dict[str, Tuple[Any, str]]:
    """Ajusta PdI-RF, PdI-SVM e PdI-SVM+CLAHE+GrayWorld apenas em train+val do domínio origem."""
    x_raw = np.vstack([train_sub["x_pdi"], val_sub["x_pdi"]])
    x_cl = np.vstack([train_sub["x_pdi_clahe"], val_sub["x_pdi_clahe"]])
    y = np.concatenate([train_sub["y"], val_sub["y"]])

    rf = RandomForestClassifier(
        n_estimators=220,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(x_raw, y)

    svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED),
    )
    svm.fit(x_raw, y)

    svm_cl = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED),
    )
    svm_cl.fit(x_cl, y)

    return {
        "PdI_RF": (rf, "x_pdi"),
        "PdI_SVM": (svm, "x_pdi"),
        "PdI_SVM_CLAHE_GW": (svm_cl, "x_pdi_clahe"),
    }


def evaluate_session3_checkpoints(domains: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Avalia Zero-Shot direto dos checkpoints 192px salvos na Sessão 3 por projeção de logits."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_tf_192 = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((192, 192)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def _load_ckpt(arch: str, n_cls: int, path: Path) -> Optional[nn.Module]:
        if not path.exists():
            return None
        if arch == "resnet18_192":
            m = models.resnet18(weights=None)
            m.fc = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(m.fc.in_features, n_cls))
        else:
            m = models.efficientnet_b0(weights=None)
            m.classifier = nn.Sequential(nn.Dropout(p=0.30, inplace=True), nn.Linear(m.classifier[-1].in_features, n_cls))
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        m.load_state_dict(state)
        m.eval()
        return m.to(device)

    specs = [
        # (source_key, target_key, shared_classes, task_label)
        ("coffee_leaf_multi", "jmuben_leaf", ["healthy", "miner", "phoma", "rust"], "4cls_arabica"),
        ("coffee_leaf_multi", "rocole_leaf", ["healthy", "red_spider_mite", "rust"], "3cls_interspecies"),
        ("rocole_leaf", "coffee_leaf_multi", ["healthy", "red_spider_mite", "rust"], "3cls_interspecies"),
        ("coffee_leaf_multi", "jmuben_leaf", ["healthy", "rust"], "2cls_healthy_rust"),
        ("coffee_leaf_multi", "rocole_leaf", ["healthy", "rust"], "2cls_healthy_rust"),
        ("rocole_leaf", "coffee_leaf_multi", ["healthy", "rust"], "2cls_healthy_rust"),
        ("rocole_leaf", "jmuben_leaf", ["healthy", "rust"], "2cls_healthy_rust"),
    ]

    model_cache: Dict[Tuple[str, str], Optional[nn.Module]] = {}
    for src in ("coffee_leaf_multi", "rocole_leaf"):
        n_cls = len(domains[src]["canon_class_names"])
        model_cache[(src, "ResNet18_192_S3")] = _load_ckpt("resnet18_192", n_cls, WEIGHTS_DIR / f"{src}_resnet18_192.pt")
        model_cache[(src, "EfficientNet_B0_192_S3")] = _load_ckpt(
            "efficientnet_b0", n_cls, WEIGHTS_DIR / f"{src}_efficientnet_b0.pt"
        )

    out: Dict[str, Any] = {}
    for src, tgt, classes, tlabel in specs:
        src_canon = domains[src]["canon_class_names"]
        col_indices = [src_canon.index(c) for c in classes]
        tgt_test = subset_split(domains[tgt], "test", classes)
        src_test = subset_split(domains[src], "test", classes)
        pair_key = f"{tlabel}__{src}__to__{tgt}"
        out[pair_key] = {
            "task": tlabel,
            "source": src,
            "target": tgt,
            "classes": classes,
            "models": {},
        }
        for mname in ("ResNet18_192_S3", "EfficientNet_B0_192_S3"):
            m = model_cache.get((src, mname))
            if m is None:
                continue
            # Projeta probabilidades nas classes compartilhadas (renormalização condicional)
            p_src_full, _ = predict_cnn_probs(m, src_test["images"], eval_tf_192, device)
            p_src = p_src_full[:, col_indices]
            p_src = p_src / np.maximum(p_src.sum(axis=1, keepdims=True), 1e-8)

            p_tgt_full, _ = predict_cnn_probs(m, tgt_test["images"], eval_tf_192, device)
            p_tgt = p_tgt_full[:, col_indices]
            p_tgt = p_tgt / np.maximum(p_tgt.sum(axis=1, keepdims=True), 1e-8)

            in_m = compute_eval_metrics(src_test["y"], p_src, classes)
            cr_m = compute_eval_metrics(tgt_test["y"], p_tgt, classes)
            drop_pp = round((cr_m["f1_macro"] - in_m["f1_macro"]) * 100.0, 2)
            out[pair_key]["models"][mname] = {
                "in_domain_f1": in_m["f1_macro"],
                "cross_domain_f1": cr_m["f1_macro"],
                "cross_domain_acc": cr_m["accuracy"],
                "cross_domain_bal_acc": cr_m["balanced_accuracy"],
                "drop_pp": drop_pp,
                "retention_pct": round((cr_m["f1_macro"] / max(in_m["f1_macro"], 1e-6)) * 100.0, 1),
                "per_class_f1": cr_m["per_class_f1"],
            }
    return out


def compute_photometric_domain_shift(domains: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Quantifica deslocamento fotométrico (CIELAB L*a*b*, saturação HSV, fundo e nitidez) e Wasserstein."""
    stats_raw: Dict[str, Dict[str, np.ndarray]] = {}
    summary: Dict[str, Any] = {}

    for key in DOMAINS:
        imgs = domains[key]["splits"]["test"]["images"] + domains[key]["splits"]["val"]["images"]
        l_vals, a_vals, b_vals, sat_vals, dark_bg, bright_bg, lap_vals = [], [], [], [], [], [], []
        for im in imgs:
            im128 = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(im128, cv2.COLOR_RGB2LAB).astype(np.float32)
            hsv = cv2.cvtColor(im128, cv2.COLOR_RGB2HSV).astype(np.float32)
            gray = cv2.cvtColor(im128, cv2.COLOR_RGB2GRAY)

            l_vals.append(float(lab[:, :, 0].mean() * (100.0 / 255.0)))
            a_vals.append(float(lab[:, :, 1].mean() - 128.0))
            b_vals.append(float(lab[:, :, 2].mean() - 128.0))
            sat_vals.append(float(hsv[:, :, 1].mean() / 255.0))
            dark_bg.append(float(np.mean(hsv[:, :, 2] < 35)))
            bright_bg.append(float(np.mean((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 35))))
            lap_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        stats_raw[key] = {
            "L": np.array(l_vals),
            "a": np.array(a_vals),
            "b": np.array(b_vals),
            "sat": np.array(sat_vals),
            "dark_bg": np.array(dark_bg),
            "bright_bg": np.array(bright_bg),
            "lap": np.array(lap_vals),
        }
        summary[key] = {
            "n_analyzed": len(imgs),
            "L_mean": round(float(np.mean(l_vals)), 2),
            "L_std": round(float(np.std(l_vals)), 2),
            "a_mean": round(float(np.mean(a_vals)), 2),
            "a_std": round(float(np.std(a_vals)), 2),
            "b_mean": round(float(np.mean(b_vals)), 2),
            "b_std": round(float(np.std(b_vals)), 2),
            "sat_mean": round(float(np.mean(sat_vals)), 3),
            "dark_bg_pct": round(float(np.mean(dark_bg) * 100.0), 1),
            "bright_bg_pct": round(float(np.mean(bright_bg) * 100.0), 1),
            "uniform_bg_pct": round(float((np.mean(dark_bg) + np.mean(bright_bg)) * 100.0), 1),
            "laplacian_var_median": round(float(np.median(lap_vals)), 1),
        }

    # Matriz de distância de Wasserstein normalizada (média sobre L*, a*, b* e Saturação)
    w_matrix: Dict[str, Dict[str, float]] = {k: {} for k in DOMAINS}
    for k1 in DOMAINS:
        for k2 in DOMAINS:
            if k1 == k2:
                w_matrix[k1][k2] = 0.0
            else:
                w_l = wasserstein_distance(stats_raw[k1]["L"], stats_raw[k2]["L"]) / 20.0
                w_a = wasserstein_distance(stats_raw[k1]["a"], stats_raw[k2]["a"]) / 15.0
                w_b = wasserstein_distance(stats_raw[k1]["b"], stats_raw[k2]["b"]) / 15.0
                w_s = wasserstein_distance(stats_raw[k1]["sat"], stats_raw[k2]["sat"]) / 0.25
                w_matrix[k1][k2] = round(float(0.25 * (w_l + w_a + w_b + w_s)), 3)

    return {"domain_stats": summary, "wasserstein_distance": w_matrix, "_raw": stats_raw}


def run_few_shot_adaptation(
    src_embeddings_fn_results: Dict[Tuple[str, str], Dict[str, Any]],
    domains: Dict[str, Dict[str, Any]],
    classes: List[str],
    shots_list: List[int] = [5, 10, 20, 40],
    n_repeats: int = 5,
) -> Dict[str, Any]:
    """Curva Few-Shot no domínio alvo (0 -> 5 -> 10 -> 20 -> 40 fotos/classe) sobre embeddings ResNet18 vs. PdI-118."""
    few_shot_out: Dict[str, Any] = {}
    for (src, tgt), pack in src_embeddings_fn_results.items():
        if src == tgt:
            continue
        tgt_tr = subset_split(domains[tgt], "train", classes)
        tgt_te = subset_split(domains[tgt], "test", classes)

        emb_tr = pack["tgt_train_emb"]
        emb_te = pack["tgt_test_emb"]
        zero_res_f1 = pack["zero_shot_resnet_f1"]
        zero_pdi_f1 = pack["zero_shot_pdi_f1"]

        x_pdi_tr = tgt_tr["x_pdi"]
        x_pdi_te = tgt_te["x_pdi"]
        y_tr = tgt_tr["y"]
        y_te = tgt_te["y"]

        per_k: Dict[str, Any] = {
            "0": {
                "resnet_emb_f1_mean": round(zero_res_f1, 4),
                "resnet_emb_f1_std": 0.0,
                "pdi_118_f1_mean": round(zero_pdi_f1, 4),
                "pdi_118_f1_std": 0.0,
            }
        }
        for k in shots_list:
            f1_res_runs, f1_pdi_runs = [], []
            for rep in range(n_repeats):
                rng = np.random.default_rng(SEED + 101 * rep + k)
                chosen: List[int] = []
                for c_idx in range(len(classes)):
                    c_pool = np.where(y_tr == c_idx)[0]
                    take = min(k, len(c_pool))
                    chosen.extend(rng.choice(c_pool, size=take, replace=False).tolist())
                chosen_arr = np.array(chosen, dtype=np.int64)
                yk = y_tr[chosen_arr]

                clf_r = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED + rep),
                )
                clf_r.fit(emb_tr[chosen_arr], yk)
                f1_res_runs.append(float(f1_score(y_te, clf_r.predict(emb_te), average="macro", zero_division=0)))

                clf_p = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED + rep),
                )
                clf_p.fit(x_pdi_tr[chosen_arr], yk)
                f1_pdi_runs.append(float(f1_score(y_te, clf_p.predict(x_pdi_te), average="macro", zero_division=0)))

            per_k[str(k)] = {
                "resnet_emb_f1_mean": round(float(np.mean(f1_res_runs)), 4),
                "resnet_emb_f1_std": round(float(np.std(f1_res_runs)), 4),
                "pdi_118_f1_mean": round(float(np.mean(f1_pdi_runs)), 4),
                "pdi_118_f1_std": round(float(np.std(f1_pdi_runs)), 4),
            }
        few_shot_out[f"{src}__to__{tgt}"] = per_k

    # Média agregada sobre todos os 6 pares cross-domain
    agg: Dict[str, Any] = {}
    for k_str in ["0"] + [str(k) for k in shots_list]:
        r_vals = [v[k_str]["resnet_emb_f1_mean"] for v in few_shot_out.values()]
        p_vals = [v[k_str]["pdi_118_f1_mean"] for v in few_shot_out.values()]
        agg[k_str] = {
            "resnet_emb_f1_mean": round(float(np.mean(r_vals)), 4),
            "resnet_emb_f1_std": round(float(np.std(r_vals)), 4),
            "pdi_118_f1_mean": round(float(np.mean(p_vals)), 4),
            "pdi_118_f1_std": round(float(np.std(p_vals)), 4),
        }
    return {"pairs": few_shot_out, "mean_over_6_pairs": agg}


def run_task_binary_3x3(
    domains: Dict[str, Dict[str, Any]],
    img_size: int = 160,
    epochs: int = 8,
) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], Dict[str, Any]]]:
    """Tarefa A: Matriz completa 3x3 (Healthy vs. Rust) em 6 modelos + extração de embeddings para Few-Shot."""
    classes = ["healthy", "rust"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subs_tr = {k: subset_split(domains[k], "train", classes) for k in DOMAINS}
    subs_va = {k: subset_split(domains[k], "val", classes) for k in DOMAINS}
    subs_te = {k: subset_split(domains[k], "test", classes) for k in DOMAINS}
    subs_all = {k: concat_subsets([subs_va[k], subs_te[k]]) for k in DOMAINS}

    model_names = ["PdI_RF", "PdI_SVM", "PdI_SVM_CLAHE_GW", "MobileNetV3_Small", "ResNet18", "ResNet18_DomainAug"]
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {m: {s: {} for s in DOMAINS} for m in model_names}
    train_meta: Dict[str, Dict[str, Any]] = {m: {} for m in model_names}
    fewshot_packs: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for src in DOMAINS:
        print(f"\n--- [TAREFA A — 2cls Healthy vs. Rust] Origem: {src} (n_tr={len(subs_tr[src]['y'])}, n_va={len(subs_va[src]['y'])}) ---", flush=True)
        # 1. Modelos clássicos PdI
        pdi_models = fit_pdi_models(subs_tr[src], subs_va[src])
        for mname, (clf, feat_key) in pdi_models.items():
            for tgt in DOMAINS:
                probs_te = clf.predict_proba(subs_te[tgt][feat_key])
                m_te = compute_eval_metrics(subs_te[tgt]["y"], probs_te, classes)
                if tgt != src:
                    probs_all = clf.predict_proba(subs_all[tgt][feat_key])
                    m_all = compute_eval_metrics(subs_all[tgt]["y"], probs_all, classes)
                    m_te["f1_macro_all_unseen"] = m_all["f1_macro"]
                    m_te["n_all_unseen"] = m_all["n_samples"]
                matrix[mname][src][tgt] = m_te
            print(
                f"  {mname:18s} | "
                + " | ".join(f"{t[:6]}:{matrix[mname][src][t]['f1_macro']*100:5.1f}%" for t in DOMAINS),
                flush=True,
            )

        # 2. Modelos CNN (MobileNetV3-Small, ResNet18, ResNet18+DomainAug)
        for mname, arch in [
            ("MobileNetV3_Small", "mobilenetv3_small"),
            ("ResNet18", "resnet18"),
            ("ResNet18_DomainAug", "resnet18_domain_aug"),
        ]:
            model, eval_tf, info = train_cnn_model(
                arch=arch,
                train_sub=subs_tr[src],
                val_sub=subs_va[src],
                num_classes=2,
                img_size=img_size,
                epochs=epochs,
                batch_size=48,
            )
            train_meta[mname][src] = info

            for tgt in DOMAINS:
                want_emb = (mname == "ResNet18_DomainAug") and (tgt != src)
                probs_te, emb_te = predict_cnn_probs(
                    model, subs_te[tgt]["images"], eval_tf, device, return_embeddings=want_emb
                )
                m_te = compute_eval_metrics(subs_te[tgt]["y"], probs_te, classes)
                if tgt != src:
                    probs_all, _ = predict_cnn_probs(model, subs_all[tgt]["images"], eval_tf, device)
                    m_all = compute_eval_metrics(subs_all[tgt]["y"], probs_all, classes)
                    m_te["f1_macro_all_unseen"] = m_all["f1_macro"]
                    m_te["n_all_unseen"] = m_all["n_samples"]
                matrix[mname][src][tgt] = m_te

                if want_emb and emb_te is not None:
                    _, emb_tr = predict_cnn_probs(
                        model, subs_tr[tgt]["images"], eval_tf, device, return_embeddings=True
                    )
                    fewshot_packs[(src, tgt)] = {
                        "tgt_train_emb": emb_tr,
                        "tgt_test_emb": emb_te,
                        "zero_shot_resnet_f1": m_te["f1_macro"],
                        "zero_shot_pdi_f1": matrix["PdI_SVM"][src][tgt]["f1_macro"],
                    }

            print(
                f"  {mname:18s} | ({info['train_time_s']:4.1f}s, ep={info['best_epoch']}/{epochs}) | "
                + " | ".join(f"{t[:6]}:{matrix[mname][src][t]['f1_macro']*100:5.1f}%" for t in DOMAINS),
                flush=True,
            )

    # Estatísticas agregadas In-Domain vs. Cross-Domain por modelo
    model_summary: Dict[str, Any] = {}
    for mname in model_names:
        in_vals = [matrix[mname][d][d]["f1_macro"] for d in DOMAINS]
        cr_vals = [matrix[mname][s][t]["f1_macro"] for s in DOMAINS for t in DOMAINS if s != t]
        cr_all_vals = [matrix[mname][s][t]["f1_macro_all_unseen"] for s in DOMAINS for t in DOMAINS if s != t]
        in_mean = float(np.mean(in_vals))
        cr_mean = float(np.mean(cr_vals))
        model_summary[mname] = {
            "in_domain_f1_mean": round(in_mean, 4),
            "cross_domain_f1_mean": round(cr_mean, 4),
            "cross_domain_f1_all_unseen_mean": round(float(np.mean(cr_all_vals)), 4),
            "drop_pp": round((cr_mean - in_mean) * 100.0, 2),
            "retention_pct": round((cr_mean / max(in_mean, 1e-6)) * 100.0, 1),
        }

    return {
        "classes": classes,
        "split_counts": {
            k: {"train": len(subs_tr[k]["y"]), "val": len(subs_va[k]["y"]), "test": len(subs_te[k]["y"])}
            for k in DOMAINS
        },
        "matrix": matrix,
        "train_meta": train_meta,
        "model_summary": model_summary,
    }, fewshot_packs


def run_task_multiclass_pair(
    domains: Dict[str, Dict[str, Any]],
    dom_a: str,
    dom_b: str,
    classes: List[str],
    task_title: str,
    img_size: int = 160,
    epochs: int = 8,
    fast_multiclass: bool = False,
) -> Dict[str, Any]:
    """Tarefa B: Transferência bidirecional multiclasse entre dois domínios com alta sobreposição."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pair_doms = [dom_a, dom_b]
    subs_tr = {k: subset_split(domains[k], "train", classes) for k in pair_doms}
    subs_va = {k: subset_split(domains[k], "val", classes) for k in pair_doms}
    subs_te = {k: subset_split(domains[k], "test", classes) for k in pair_doms}

    cnn_specs = [
        ("MobileNetV3_Small", "mobilenetv3_small"),
        ("ResNet18_DomainAug", "resnet18_domain_aug"),
    ]
    if not fast_multiclass:
        cnn_specs.insert(1, ("ResNet18", "resnet18"))

    model_names = ["PdI_RF", "PdI_SVM", "PdI_SVM_CLAHE_GW"] + [m for m, _ in cnn_specs]
    results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {s: {} for s in pair_doms} for m in model_names}

    for src in pair_doms:
        tgt = dom_b if src == dom_a else dom_a
        print(f"\n--- [{task_title}] Origem: {src} -> Alvo: {tgt} (n_tr={len(subs_tr[src]['y'])}) ---", flush=True)

        pdi_models = fit_pdi_models(subs_tr[src], subs_va[src])
        for mname, (clf, feat_key) in pdi_models.items():
            for d in pair_doms:
                probs = clf.predict_proba(subs_te[d][feat_key])
                results[mname][src][d] = compute_eval_metrics(subs_te[d]["y"], probs, classes)
            print(
                f"  {mname:18s} | in:{results[mname][src][src]['f1_macro']*100:5.1f}% -> "
                f"cross:{results[mname][src][tgt]['f1_macro']*100:5.1f}%",
                flush=True,
            )

        for mname, arch in cnn_specs:
            model, eval_tf, info = train_cnn_model(
                arch=arch,
                train_sub=subs_tr[src],
                val_sub=subs_va[src],
                num_classes=len(classes),
                img_size=img_size,
                epochs=epochs,
                batch_size=48,
            )
            for d in pair_doms:
                probs, _ = predict_cnn_probs(model, subs_te[d]["images"], eval_tf, device)
                m_res = compute_eval_metrics(subs_te[d]["y"], probs, classes)
                if d == src:
                    m_res["train_time_s"] = info["train_time_s"]
                    m_res["best_epoch"] = info["best_epoch"]
                results[mname][src][d] = m_res
            print(
                f"  {mname:18s} | ({info['train_time_s']:4.1f}s) | "
                f"in:{results[mname][src][src]['f1_macro']*100:5.1f}% -> "
                f"cross:{results[mname][src][tgt]['f1_macro']*100:5.1f}%",
                flush=True,
            )

    summary = {}
    for mname in model_names:
        in_mean = float(np.mean([results[mname][dom_a][dom_a]["f1_macro"], results[mname][dom_b][dom_b]["f1_macro"]]))
        cr_mean = float(np.mean([results[mname][dom_a][dom_b]["f1_macro"], results[mname][dom_b][dom_a]["f1_macro"]]))
        summary[mname] = {
            "in_domain_f1_mean": round(in_mean, 4),
            "cross_domain_f1_mean": round(cr_mean, 4),
            "drop_pp": round((cr_mean - in_mean) * 100.0, 2),
            "retention_pct": round((cr_mean / max(in_mean, 1e-6)) * 100.0, 1),
        }

    return {
        "title": task_title,
        "domains": pair_doms,
        "classes": classes,
        "split_counts": {
            k: {"train": len(subs_tr[k]["y"]), "val": len(subs_va[k]["y"]), "test": len(subs_te[k]["y"])}
            for k in pair_doms
        },
        "results": results,
        "summary": summary,
    }


def run_task_lodo(
    domains: Dict[str, Dict[str, Any]],
    img_size: int = 160,
    epochs: int = 7,
    t_start: float = 0.0,
    max_minutes: float = 15.5,
) -> Dict[str, Any]:
    """Tarefa C: Multi-Source Leave-One-Dataset-Out (treina em 2 domínios, testa Zero-Shot no 3º)."""
    classes = ["healthy", "rust"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subs_tr = {k: subset_split(domains[k], "train", classes) for k in DOMAINS}
    subs_va = {k: subset_split(domains[k], "val", classes) for k in DOMAINS}
    subs_te = {k: subset_split(domains[k], "test", classes) for k in DOMAINS}
    subs_all = {k: concat_subsets([subs_va[k], subs_te[k]]) for k in DOMAINS}

    model_names = ["PdI_SVM", "PdI_SVM_CLAHE_GW", "MobileNetV3_Small", "ResNet18_DomainAug"]
    out_targets: Dict[str, Any] = {}

    for tgt in DOMAINS:
        srcs = [d for d in DOMAINS if d != tgt]
        tr_comb = concat_subsets([subs_tr[s] for s in srcs])
        va_comb = concat_subsets([subs_va[s] for s in srcs])

        elapsed_min = (time.perf_counter() - t_start) / 60.0 if t_start else 0.0
        eff_epochs = epochs if elapsed_min < max_minutes - 2.5 else max(4, epochs - 2)
        print(
            f"\n--- [TAREFA C — LODO Multi-Source] Treino: {' + '.join(srcs)} -> Alvo Zero-Shot: {tgt} "
            f"(n_tr={len(tr_comb['y'])}, ep={eff_epochs}, t={elapsed_min:.1f}m) ---",
            flush=True,
        )

        target_res: Dict[str, Any] = {"sources": srcs, "n_train": int(len(tr_comb["y"])), "models": {}}
        pdi_models = fit_pdi_models(tr_comb, va_comb)
        for mname in ("PdI_SVM", "PdI_SVM_CLAHE_GW"):
            clf, feat_key = pdi_models[mname]
            m_te = compute_eval_metrics(subs_te[tgt]["y"], clf.predict_proba(subs_te[tgt][feat_key]), classes)
            m_all = compute_eval_metrics(subs_all[tgt]["y"], clf.predict_proba(subs_all[tgt][feat_key]), classes)
            m_te["f1_macro_all_unseen"] = m_all["f1_macro"]
            target_res["models"][mname] = m_te
            print(f"  LODO {mname:18s} -> {tgt}: F1_test={m_te['f1_macro']*100:5.1f}% (all={m_all['f1_macro']*100:5.1f}%)", flush=True)

        for mname, arch in [
            ("MobileNetV3_Small", "mobilenetv3_small"),
            ("ResNet18_DomainAug", "resnet18_domain_aug"),
        ]:
            model, eval_tf, info = train_cnn_model(
                arch=arch,
                train_sub=tr_comb,
                val_sub=va_comb,
                num_classes=2,
                img_size=img_size,
                epochs=eff_epochs,
                batch_size=48,
            )
            probs_te, _ = predict_cnn_probs(model, subs_te[tgt]["images"], eval_tf, device)
            probs_all, _ = predict_cnn_probs(model, subs_all[tgt]["images"], eval_tf, device)
            m_te = compute_eval_metrics(subs_te[tgt]["y"], probs_te, classes)
            m_all = compute_eval_metrics(subs_all[tgt]["y"], probs_all, classes)
            m_te["f1_macro_all_unseen"] = m_all["f1_macro"]
            m_te["train_time_s"] = info["train_time_s"]
            m_te["epochs"] = eff_epochs
            target_res["models"][mname] = m_te
            print(
                f"  LODO {mname:18s} ({info['train_time_s']:4.1f}s) -> {tgt}: "
                f"F1_test={m_te['f1_macro']*100:5.1f}% (all={m_all['f1_macro']*100:5.1f}%)",
                flush=True,
            )
        out_targets[tgt] = target_res

    lodo_summary = {}
    for mname in model_names:
        vals_te = [out_targets[t]["models"][mname]["f1_macro"] for t in DOMAINS]
        vals_all = [out_targets[t]["models"][mname]["f1_macro_all_unseen"] for t in DOMAINS]
        lodo_summary[mname] = {
            "lodo_f1_test_mean": round(float(np.mean(vals_te)), 4),
            "lodo_f1_all_unseen_mean": round(float(np.mean(vals_all)), 4),
        }

    return {"targets": out_targets, "summary": lodo_summary}


def plot_fig12_cross_dataset(res: Dict[str, Any], out_path: Path) -> Path:
    """Figura 12 principal (4 painéis, 240 DPI): Matrizes 3x3, Single vs. LODO, Multiclasse e Curva Few-Shot."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig = plt.figure(figsize=(16.5, 11.2), dpi=240)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.26)

    # -----------------------------------------------------------------------
    # PAINEL A: 3 Heatmaps 3x3 lado a lado (PdI-SVM | MobileNetV3 | ResNet18+DomainAug)
    # -----------------------------------------------------------------------
    gs_a = gs[0, 0].subgridspec(1, 3, wspace=0.14)
    hm_models = [
        ("PdI_SVM", "PdI-SVM (118 attrs)"),
        ("MobileNetV3_Small", "MobileNetV3-Small"),
        ("ResNet18_DomainAug", "ResNet18 + DomAug"),
    ]
    short_ticks = ["Doenças\n(Arábica)", "JMuBEN\n(Arábica)", "RoCoLe\n(Robusta)"]
    bin_mat = res["task_binary_3x3"]["matrix"]

    for idx, (mkey, mtitle) in enumerate(hm_models):
        ax = fig.add_subplot(gs_a[0, idx])
        mat = np.array([[bin_mat[mkey][s][t]["f1_macro"] * 100.0 for t in DOMAINS] for s in DOMAINS])
        im = ax.imshow(mat, cmap="YlOrBr", vmin=30, vmax=100, aspect="auto")
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                txt_col = "white" if val >= 74 else "#1E293B"
                prefix = "★" if i == j else ""
                ax.text(
                    j, i, f"{prefix}{val:.1f}%",
                    ha="center", va="center",
                    fontsize=8.3, fontweight="bold" if i == j else "normal",
                    color=txt_col,
                )
        ax.set_xticks(range(3))
        ax.set_xticklabels(short_ticks, fontsize=7.6)
        ax.set_yticks(range(3))
        if idx == 0:
            ax.set_yticklabels(short_ticks, fontsize=7.8)
            ax.set_ylabel("Domínio de Treino (Origem)", fontsize=9.0, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Alvo (Teste)", fontsize=8.2)
        s_info = res["task_binary_3x3"]["model_summary"][mkey]
        ax.set_title(
            f"{mtitle}\nIn:{s_info['in_domain_f1_mean']*100:.1f}% | Cross:{s_info['cross_domain_f1_mean']*100:.1f}%",
            fontsize=8.7, fontweight="bold", color=COFFEE_PALETTE["espresso"],
        )
        # Borda destacando diagonal in-domain
        for d_i in range(3):
            rect = plt.Rectangle((d_i - 0.5, d_i - 0.5), 1, 1, fill=False, edgecolor="#1E293B", lw=1.6, ls="--")
            ax.add_patch(rect)

    # -----------------------------------------------------------------------
    # PAINEL B: Comparativo In-Domain vs. Zero-Shot (1 Origem) vs. LODO (2 Origens)
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    models_b = ["PdI_RF", "PdI_SVM", "PdI_SVM_CLAHE_GW", "MobileNetV3_Small", "ResNet18", "ResNet18_DomainAug"]
    isz = res.get("protocol", {}).get("img_size", 128)
    labels_b = ["PdI-RF", "PdI-SVM", "PdI-SVM\n+CLAHE/GW", f"MobileNetV3\n({isz}px)", f"ResNet18\n({isz}px)", "ResNet18\n+DomAug"]
    msum = res["task_binary_3x3"]["model_summary"]
    lodo_sum = res["task_lodo"]["summary"]

    in_vals = [msum[m]["in_domain_f1_mean"] * 100.0 for m in models_b]
    cr_vals = [msum[m]["cross_domain_f1_mean"] * 100.0 for m in models_b]
    lodo_vals = [lodo_sum[m]["lodo_f1_test_mean"] * 100.0 if m in lodo_sum else np.nan for m in models_b]

    x = np.arange(len(models_b))
    w = 0.27
    b1 = ax_b.bar(x - w, in_vals, w, label="In-Domain (mesmo dataset)", color=COFFEE_PALETTE["espresso"])
    b2 = ax_b.bar(x, cr_vals, w, label="Zero-Shot (1 domínio origem)", color=COFFEE_PALETTE["caramel"])
    lodo_plot = [v if not np.isnan(v) else 0.0 for v in lodo_vals]
    b3 = ax_b.bar(x + w, lodo_plot, w, label="Multi-Source LODO (2 origens)", color=COFFEE_PALETTE["leaf"])

    for i, bar in enumerate(b1):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{in_vals[i]:.1f}", ha="center", fontsize=7.6, fontweight="bold")
    for i, bar in enumerate(b2):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{cr_vals[i]:.1f}", ha="center", fontsize=7.6, fontweight="bold", color="#92400E")
    for i, bar in enumerate(b3):
        if not np.isnan(lodo_vals[i]):
            ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{lodo_vals[i]:.1f}", ha="center", fontsize=7.6, fontweight="bold", color="#166534")
        else:
            bar.set_alpha(0.0)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels_b, fontsize=8.3)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("F1-Macro Médio no Teste (%)", fontsize=9.5, fontweight="bold")
    ax_b.set_title("B) Queda de Domínio e Ganho com Multi-Source (LODO) — Sadia vs. Ferrugem", fontsize=10.3, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_b.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_b.grid(axis="y", alpha=0.5)

    # -----------------------------------------------------------------------
    # PAINEL C: Transferência Multiclasse Rica (4-cls Arábica↔Arábica e 3-cls Arábica↔Robusta)
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    mc4 = res["task_4cls_arabica"]["summary"]
    mc3 = res["task_3cls_interspecies"]["summary"]
    mc_candidates = [
        ("PdI_RF", "PdI-RF"),
        ("PdI_SVM", "PdI-SVM"),
        ("PdI_SVM_CLAHE_GW", "PdI+CLAHE"),
        ("MobileNetV3_Small", "MobileNetV3"),
        ("ResNet18", "ResNet18"),
        ("ResNet18_DomainAug", "RN18+DomAug"),
    ]
    mc_pairs = [(k, lbl) for k, lbl in mc_candidates if k in mc4 and k in mc3]
    mc_models = [k for k, _ in mc_pairs]
    mc_labels = [lbl for _, lbl in mc_pairs]

    x_mc = np.arange(len(mc_models))
    w_mc = 0.20
    v4_in = [mc4[m]["in_domain_f1_mean"] * 100.0 for m in mc_models]
    v4_cr = [mc4[m]["cross_domain_f1_mean"] * 100.0 for m in mc_models]
    v3_in = [mc3[m]["in_domain_f1_mean"] * 100.0 for m in mc_models]
    v3_cr = [mc3[m]["cross_domain_f1_mean"] * 100.0 for m in mc_models]

    p1 = ax_c.bar(x_mc - 1.5 * w_mc, v4_in, w_mc, label="4-cls Aráb↔Aráb (In-Domain)", color=COFFEE_PALETTE["espresso"])
    p2 = ax_c.bar(x_mc - 0.5 * w_mc, v4_cr, w_mc, label="4-cls Aráb↔Aráb (Zero-Shot)", color=COFFEE_PALETTE["cherry"])
    p3 = ax_c.bar(x_mc + 0.5 * w_mc, v3_in, w_mc, label="3-cls Aráb↔Rob (In-Domain)", color=COFFEE_PALETTE["roast"])
    p4 = ax_c.bar(x_mc + 1.5 * w_mc, v3_cr, w_mc, label="3-cls Aráb↔Rob (Zero-Shot)", color=COFFEE_PALETTE["caramel"])

    for bars in (p1, p2, p3, p4):
        for b in bars:
            val = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2, val + 1.1, f"{val:.0f}%", ha="center", fontsize=7.0, fontweight="bold")

    ax_c.set_xticks(x_mc)
    ax_c.set_xticklabels(mc_labels, fontsize=8.6)
    ax_c.set_ylim(0, 114)
    ax_c.set_ylabel("F1-Macro Médio no Teste (%)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C) Transferência Multiclasse: 4 Doenças (Aráb↔Aráb) e Interespécies 3 cls (Aráb↔Rob)", fontsize=10.0, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_c.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)
    ax_c.grid(axis="y", alpha=0.5)

    # -----------------------------------------------------------------------
    # PAINEL D: Curva de Adaptação Few-Shot no Domínio Alvo (0 -> 40 fotos/classe)
    # -----------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    fs_agg = res["few_shot_adaptation"]["mean_over_6_pairs"]
    ks = [0, 5, 10, 20, 40]
    r_mean = [fs_agg[str(k)]["resnet_emb_f1_mean"] * 100.0 for k in ks]
    r_std = [fs_agg[str(k)]["resnet_emb_f1_std"] * 100.0 for k in ks]
    p_mean = [fs_agg[str(k)]["pdi_118_f1_mean"] * 100.0 for k in ks]
    p_std = [fs_agg[str(k)]["pdi_118_f1_std"] * 100.0 for k in ks]

    ax_d.plot(ks, r_mean, marker="o", lw=2.5, color=COFFEE_PALETTE["cherry"], label="Embeddings ResNet18+DomAug + Calibração Linear")
    ax_d.fill_between(ks, np.array(r_mean) - np.array(r_std) * 0.5, np.array(r_mean) + np.array(r_std) * 0.5, color=COFFEE_PALETTE["cherry"], alpha=0.14)

    ax_d.plot(ks, p_mean, marker="s", lw=2.3, ls="--", color=COFFEE_PALETTE["roast"], label="Atributos Clássicos PdI-118 + Calibração Linear")
    ax_d.fill_between(ks, np.array(p_mean) - np.array(p_std) * 0.5, np.array(p_mean) + np.array(p_std) * 0.5, color=COFFEE_PALETTE["roast"], alpha=0.12)

    in_dom_ref = res["task_binary_3x3"]["model_summary"]["ResNet18_DomainAug"]["in_domain_f1_mean"] * 100.0
    ax_d.axhline(in_dom_ref, color=COFFEE_PALETTE["leaf"], ls=":", lw=1.8, label=f"Teto In-Domain ResNet18 ({in_dom_ref:.1f}%)")

    for k, rv, pv in zip(ks, r_mean, p_mean):
        ax_d.annotate(f"{rv:.1f}%", (k, rv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold", color=COFFEE_PALETTE["cherry"])
        ax_d.annotate(f"{pv:.1f}%", (k, pv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.8, color=COFFEE_PALETTE["roast"])

    ax_d.set_xticks(ks)
    ax_d.set_xticklabels(["0-shot\n(Zero-Shot)", "5\nfotos/cls", "10\nfotos/cls", "20\nfotos/cls", "40\nfotos/cls"], fontsize=8.4)
    ax_d.set_ylim(35, 106)
    ax_d.set_ylabel("F1-Macro Médio (6 Pares Cross-Domain, %)", fontsize=9.3, fontweight="bold")
    ax_d.set_title("D) Recuperação por Adaptação Few-Shot na Fazenda Nova (Média 6 Pares × 5 Rep.)", fontsize=10.0, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_d.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax_d.grid(True, alpha=0.5)

    fig.suptitle(
        "Generalização Cross-Dataset em Doenças Foliares do Café: Zero-Shot, Multi-Source (LODO) e Adaptação Few-Shot",
        fontsize=13.5, fontweight="bold", color=COFFEE_PALETTE["espresso"], y=0.985,
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig12b_domain_shift(
    domains: Dict[str, Dict[str, Any]],
    shift_info: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Figura 12b: Diagnóstico visual e estatístico (CIELAB + Wasserstein) do Domain Shift entre os 3 datasets."""
    raw_stats = shift_info["_raw"]
    w_mat = shift_info["wasserstein_distance"]
    d_sum = shift_info["domain_stats"]

    fig = plt.figure(figsize=(15.5, 8.2), dpi=240)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.05], hspace=0.35, wspace=0.25)

    # Linha superior: mosaico 2x2 de amostras reais de cada domínio (Healthy + Rust)
    for col, key in enumerate(DOMAINS):
        ax = fig.add_subplot(gs[0, col])
        sub = subset_split(domains[key], "test", ["healthy", "rust"])
        h_idx = np.where(sub["y"] == 0)[0][:2]
        r_idx = np.where(sub["y"] == 1)[0][:2]
        tiles = []
        for idx in list(h_idx) + list(r_idx):
            im = cv2.resize(sub["images"][int(idx)], (140, 140), interpolation=cv2.INTER_AREA)
            tiles.append(im)
        top_row = np.hstack([tiles[0], tiles[1]])
        bot_row = np.hstack([tiles[2], tiles[3]])
        mosaic = np.vstack([top_row, bot_row])
        ax.imshow(mosaic)
        ax.axis("off")
        st = d_sum[key]
        ax.set_title(
            f"{DOMAIN_META[key]['label']}\n"
            f"L*={st['L_mean']:.0f}±{st['L_std']:.0f} | Fundo unif.: {st['uniform_bg_pct']:.0f}% | Sat={st['sat_mean']:.2f}",
            fontsize=9.2, fontweight="bold", color=COFFEE_PALETTE["espresso"],
        )
        ax.text(4, 14, "Sadia", color="white", fontsize=7.5, fontweight="bold", bbox=dict(facecolor="#166534", alpha=0.8, pad=1.5))
        ax.text(4, 154, "Ferrugem", color="white", fontsize=7.5, fontweight="bold", bbox=dict(facecolor="#B91C1C", alpha=0.8, pad=1.5))

    # Linha inferior: (1) Distribuição L*, (2) Distribuição a* vs. b*, (3) Matriz Wasserstein
    colors_d = {
        "coffee_leaf_multi": COFFEE_PALETTE["espresso"],
        "jmuben_leaf": COFFEE_PALETTE["leaf"],
        "rocole_leaf": COFFEE_PALETTE["caramel"],
    }
    ax_l = fig.add_subplot(gs[1, 0])
    for key in DOMAINS:
        ax_l.hist(raw_stats[key]["L"], bins=22, alpha=0.45, density=True, color=colors_d[key], label=DOMAIN_META[key]["label"])
    ax_l.set_xlabel("Luminosidade Média L* (CIELAB, 0–100)", fontsize=9.0, fontweight="bold")
    ax_l.set_ylabel("Densidade", fontsize=9.0)
    ax_l.set_title("A) Deslocamento de Iluminação (Canal L*)", fontsize=10.0, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_l.legend(fontsize=7.8)
    ax_l.grid(True, alpha=0.4)

    ax_ab = fig.add_subplot(gs[1, 1])
    for key in DOMAINS:
        ax_ab.scatter(raw_stats[key]["a"], raw_stats[key]["b"], s=14, alpha=0.55, color=colors_d[key], label=DOMAIN_META[key]["label"])
    ax_ab.set_xlabel("Canal Cromático a* (Verde ← → Vermelho)", fontsize=9.0, fontweight="bold")
    ax_ab.set_ylabel("Canal Cromático b* (Azul ← → Amarelo)", fontsize=9.0, fontweight="bold")
    ax_ab.set_title("B) Assinatura Cromática CIELAB (a* × b*)", fontsize=10.0, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_ab.legend(fontsize=7.8)
    ax_ab.grid(True, alpha=0.4)

    ax_w = fig.add_subplot(gs[1, 2])
    mat_w = np.array([[w_mat[k1][k2] for k2 in DOMAINS] for k1 in DOMAINS])
    ax_w.imshow(mat_w, cmap="Reds", vmin=0, vmax=max(1.2, float(mat_w.max()) * 1.1), aspect="auto")
    short_t = ["Doenças\n(Arábica)", "JMuBEN\n(Arábica)", "RoCoLe\n(Robusta)"]
    for i in range(3):
        for j in range(3):
            v = mat_w[i, j]
            ax_w.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10.0, fontweight="bold", color="white" if v > mat_w.max() * 0.6 else "#1E293B")
    ax_w.set_xticks(range(3))
    ax_w.set_xticklabels(short_t, fontsize=8.3)
    ax_w.set_yticks(range(3))
    ax_w.set_yticklabels(short_t, fontsize=8.3)
    ax_w.set_title("C) Distância Fotométrica de Wasserstein", fontsize=10.0, fontweight="bold", color=COFFEE_PALETTE["espresso"])

    fig.suptitle(
        "Diagnóstico de Causa Raiz do Domain Shift: Fundo, Espécie (Arábica vs. Robusta) e Iluminação CIELAB",
        fontsize=12.8, fontweight="bold", color=COFFEE_PALETTE["espresso"], y=0.985,
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sessão 4 — Cross-Dataset Generalization em Folhas de Café")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--epochs-bin", type=int, default=8)
    parser.add_argument("--epochs-multi", type=int, default=8)
    parser.add_argument("--epochs-lodo", type=int, default=7)
    parser.add_argument("--max-minutes", type=float, default=16.5)
    parser.add_argument("--fast-multiclass", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(
        f"=== SESSÃO 4: CROSS-DATASET GENERALIZATION (img_size={args.img_size}, "
        f"ep_bin={args.epochs_bin}, ep_multi={args.epochs_multi}, ep_lodo={args.epochs_lodo}, "
        f"threads={NUM_CPU_THREADS}) ===",
        flush=True,
    )

    domains = load_all_leaf_domains()

    print("\n[ETAPA 1/6] Diagnóstico Fotométrico CIELAB e Distância de Wasserstein...", flush=True)
    shift_info = compute_photometric_domain_shift(domains)
    for k, st in shift_info["domain_stats"].items():
        print(f"  {k:18s} | L*={st['L_mean']:5.1f} | a*={st['a_mean']:+5.1f} | b*={st['b_mean']:+5.1f} | fundo_unif={st['uniform_bg_pct']:4.1f}%", flush=True)

    print("\n[ETAPA 2/6] Avaliação Zero-Shot dos checkpoints 192px salvos na Sessão 3...", flush=True)
    s3_zero = evaluate_session3_checkpoints(domains)
    for pk, pv in s3_zero.items():
        line = " | ".join(f"{m}: in={d['in_domain_f1']*100:.1f}%->cr={d['cross_domain_f1']*100:.1f}%" for m, d in pv["models"].items())
        print(f"  {pk:54s} | {line}", flush=True)

    print("\n[ETAPA 3/6] Matriz Completa 3x3 (Healthy vs. Rust)...", flush=True)
    bin_res, fewshot_packs = run_task_binary_3x3(domains, img_size=args.img_size, epochs=args.epochs_bin)

    print("\n[ETAPA 4/6] Transferência Multiclasse (4-cls Arábica<->Arábica e 3-cls Arábica<->Robusta)...", flush=True)
    mc4_res = run_task_multiclass_pair(
        domains,
        "coffee_leaf_multi",
        "jmuben_leaf",
        ["healthy", "miner", "phoma", "rust"],
        "4-Classes Arábica <-> Arábica",
        img_size=args.img_size,
        epochs=args.epochs_multi,
        fast_multiclass=args.fast_multiclass,
    )
    mc3_res = run_task_multiclass_pair(
        domains,
        "coffee_leaf_multi",
        "rocole_leaf",
        ["healthy", "red_spider_mite", "rust"],
        "3-Classes Interespécies Arábica <-> Robusta",
        img_size=args.img_size,
        epochs=args.epochs_multi,
        fast_multiclass=args.fast_multiclass,
    )

    print("\n[ETAPA 5/6] Multi-Source LODO (2 origens -> 1 alvo Zero-Shot)...", flush=True)
    lodo_res = run_task_lodo(
        domains,
        img_size=args.img_size,
        epochs=args.epochs_lodo,
        t_start=t_start,
        max_minutes=args.max_minutes,
    )

    print("\n[ETAPA 6/6] Curva Few-Shot Adaptation (0->5->10->20->40 shots/classe) e Figuras 240 DPI...", flush=True)
    fewshot_res = run_few_shot_adaptation(fewshot_packs, domains, ["healthy", "rust"])
    for ks, kv in fewshot_res["mean_over_6_pairs"].items():
        print(
            f"  {ks:>2s}-shot | ResNet18-Emb: {kv['resnet_emb_f1_mean']*100:5.1f}% (±{kv['resnet_emb_f1_std']*100:4.1f}) "
            f"| PdI-118: {kv['pdi_118_f1_mean']*100:5.1f}% (±{kv['pdi_118_f1_std']*100:4.1f})",
            flush=True,
        )

    total_s = time.perf_counter() - t_start
    payload = {
        "session": 4,
        "protocol": {
            "domains": DOMAINS,
            "img_size": args.img_size,
            "epochs_bin": args.epochs_bin,
            "epochs_multi": args.epochs_multi,
            "epochs_lodo": args.epochs_lodo,
            "seed": SEED,
            "cpu_threads": NUM_CPU_THREADS,
            "zero_leakage": "Modelos treinados exclusivamente em train/val do domínio de origem; avaliação pareada em test do domínio alvo e verificação em all_unseen.",
        },
        "elapsed_seconds": round(total_s, 1),
        "photometric_shift": {
            "domain_stats": shift_info["domain_stats"],
            "wasserstein_distance": shift_info["wasserstein_distance"],
        },
        "session3_192px_zero_shot": s3_zero,
        "task_binary_3x3": bin_res,
        "task_4cls_arabica": mc4_res,
        "task_3cls_interspecies": mc3_res,
        "task_lodo": lodo_res,
        "few_shot_adaptation": fewshot_res,
    }

    out_json = RESULTS_DIR / "cross_dataset_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fig12 = plot_fig12_cross_dataset(payload, FIGURES_DIR / "fig12_cross_dataset.png")
    fig12b = plot_fig12b_domain_shift(domains, shift_info, FIGURES_DIR / "fig12b_domain_shift_diagnostico.png")

    print(f"\n=== SESSÃO 4 CONCLUÍDA EM {total_s/60.0:.2f} MIN ===", flush=True)
    print(f"  JSON:   {out_json}", flush=True)
    print(f"  Fig12:  {fig12}", flush=True)
    print(f"  Fig12b: {fig12b}", flush=True)


if __name__ == "__main__":
    main()
