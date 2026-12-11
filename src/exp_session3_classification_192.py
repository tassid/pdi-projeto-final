"""Sessão 3 de Refinamento Contínuo (5h): Classificação Deep Learning Avançada (192px, 12 épocas)
+ EfficientNet-B0 + ResNet18 Estendido + Ensemble Híbrido (PdI-SVM + CNN).

Objetivo científico:
- No baseline inicial (128x128, 6-8 épocas, apenas último bloco descongelado), as CNNs sofreram
  com perda de detalhe fino em lesões foliares e tamanho/peneira de grãos:
    * rocole_leaf:       PdI-SVM 58,9% | ResNet18-128 69,0%
    * coffee_leaf_multi: PdI-SVM 79,5% | ResNet18-128 77,6% | MobileNetV3 79,5%
    * rust_multispec:    PdI-RF  79,0% | ResNet18-128 77,8% | PdI-SVM 77,2%
    * bean_quality:      PdI-SVM 97,0% | ResNet18-128 83,4% | MobileNetV3 73,8%
- Esta sessão implementa:
  1. Resolução espacial ampliada para 192x192 (+2,25x pixels) e 12 épocas com warmup linear +
     decaimento cosseno, CrossEntropyLoss ponderada com label_smoothing=0.05 (calibração
     probabilística) e data augmentation adaptado ao domínio (preservando escala em peneira de grãos).
  2. Duas arquiteturas complementares em 192px:
       - EfficientNet-B0 (torchvision ImageNet, 4 últimos estágios + classificador com Dropout 0.30)
       - ResNet18 estendido (layer3 + layer4 + fc com Dropout 0.25 e LRs discriminativos)
  3. Ablação controlada de Test-Time Augmentation (TTA 4 vistas: orig, hflip, vflip, hvflip) vs.
     1 vista única, preservando medição honesta de latência em 1 vista (ms/imagem).
  4. Ensemble Híbrido (PdI-SVM Calibrado + CNNs 192px) com pesos ótimos escolhidos ESTRITAMENTE
     no conjunto de validação (zero vazamento do teste), além de análise de complementaridade
     de erros entre atributos clássicos de PdI e representações convolucionais.
  5. Persistência de pesos refinados em data/cls_refined_weights/ (reuso futuro em Cross-Dataset,
     Grad-CAM e ONNX), registro em results/classification_refined.json + results/classification_results.json
     e geração da figura fig03b_classificacao_192px_efficientnet_ensemble.png.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.data_loader import load_classification_dataset
from src.pdi_features import extract_pdi_features

# Usa todos os núcleos físicos/lógicos disponíveis para máxima eficiência em CPU
NUM_CPU_THREADS = os.cpu_count() or 8
torch.set_num_threads(NUM_CPU_THREADS)

TARGET_DATASETS = [
    "rocole_leaf",
    "coffee_leaf_multi",
    "rust_multispec",
    "bean_quality",
]

WEIGHTS_DIR = DATA_DIR / "cls_refined_weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CoffeeRefinedDataset(Dataset):
    def __init__(self, images: List[np.ndarray], labels: np.ndarray, transform=None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def make_transforms_192(dataset_key: str, img_size: int = 192):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if dataset_key == "bean_quality":
        # Em peneira/qualidade de grãos, preserva escala relativa (sem zoom aleatório forte)
        train_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        # Folhas e frutos em campo: robustez geométrica e fotométrica moderada
        train_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.35),
            transforms.RandomRotation(20),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    eval_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    n_cls = len(class_names)
    labels_idx = list(range(n_cls))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    f1_per_cls = f1_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class_f1": {class_names[i]: round(float(f1_per_cls[i]), 4) for i in range(n_cls)},
        "confusion_matrix": cm.tolist(),
    }


def build_refined_backbone(arch: str, num_classes: int, fast_tail: bool = False) -> Tuple[nn.Module, List[Dict[str, Any]]]:
    """Constrói backbone pré-treinado com descongelamento progressivo e LRs discriminativos."""
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        if fast_tail:
            # Modo rápido em CPU: descongela últimos 2 estágios (7 e 8) + classificador
            for p in model.features[-2:].parameters():
                p.requires_grad = True
            in_f = model.classifier[-1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.25, inplace=True),
                nn.Linear(in_f, num_classes),
            )
            for p in model.classifier.parameters():
                p.requires_grad = True
            param_groups = [
                {"params": list(model.features[-2:].parameters()), "lr": 1.0e-3},
                {"params": list(model.classifier.parameters()), "lr": 3.0e-3},
            ]
            return model, param_groups
        # Modo completo: descongela os 4 últimos blocos (estágios 5, 6, 7, 8) + cabeça classificadora
        for p in model.features[-4:].parameters():
            p.requires_grad = True
        in_f = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.30, inplace=True),
            nn.Linear(in_f, num_classes),
        )
        for p in model.classifier.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": list(model.features[-4:-2].parameters()), "lr": 3e-4},
            {"params": list(model.features[-2:].parameters()), "lr": 7e-4},
            {"params": list(model.classifier.parameters()), "lr": 2.2e-3},
        ]
        return model, param_groups

    if arch == "resnet18_192":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        if not fast_tail:
            for p in model.layer3.parameters():
                p.requires_grad = True
        for p in model.layer4.parameters():
            p.requires_grad = True
        in_f = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_f, num_classes),
        )
        for p in model.fc.parameters():
            p.requires_grad = True
        if fast_tail:
            param_groups = [
                {"params": list(model.layer4.parameters()), "lr": 8.0e-4},
                {"params": list(model.fc.parameters()), "lr": 2.5e-3},
            ]
        else:
            param_groups = [
                {"params": list(model.layer3.parameters()), "lr": 2.0e-4},
                {"params": list(model.layer4.parameters()), "lr": 5.5e-4},
                {"params": list(model.fc.parameters()), "lr": 2.0e-3},
            ]
        return model, param_groups

    raise ValueError(f"Arquitetura desconhecida: {arch}")


@torch.no_grad()
def predict_probs_cnn(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> Tuple[np.ndarray, float]:
    """Retorna probabilidades softmax (N, C) e latência média em ms/imagem."""
    model.eval()
    probs_all: List[np.ndarray] = []
    n_total = 0
    t0 = time.perf_counter()
    for xb, _ in loader:
        xb = xb.to(device)
        n_total += xb.shape[0]
        if not use_tta:
            logits = model(xb)
            probs = F.softmax(logits, dim=1)
        else:
            # 4-view TTA: original, flip horizontal, flip vertical, flip H+V
            p0 = F.softmax(model(xb), dim=1)
            p1 = F.softmax(model(torch.flip(xb, dims=[3])), dim=1)
            p2 = F.softmax(model(torch.flip(xb, dims=[2])), dim=1)
            p3 = F.softmax(model(torch.flip(xb, dims=[2, 3])), dim=1)
            probs = 0.25 * (p0 + p1 + p2 + p3)
        probs_all.append(probs.cpu().numpy())
    infer_ms = ((time.perf_counter() - t0) / max(1, n_total)) * 1000.0
    return np.vstack(probs_all), infer_ms


def train_refined_cnn(
    dataset_key: str,
    arch: str,
    tr_imgs: List[np.ndarray],
    tr_y: np.ndarray,
    va_imgs: List[np.ndarray],
    va_y: np.ndarray,
    te_imgs: List[np.ndarray],
    te_y: np.ndarray,
    class_names: List[str],
    img_size: int = 192,
    epochs: int = 12,
    batch_size: int = 32,
    fast_tail: bool = False,
) -> Dict[str, Any]:
    """Treina CNN em 192x192 com warmup + cosine LR e salva o melhor checkpoint."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, eval_tf = make_transforms_192(dataset_key, img_size=img_size)

    ds_tr = CoffeeRefinedDataset(tr_imgs, tr_y, transform=train_tf)
    ds_va = CoffeeRefinedDataset(va_imgs, va_y, transform=eval_tf)
    ds_te = CoffeeRefinedDataset(te_imgs, te_y, transform=eval_tf)

    bs = min(batch_size, max(16, len(tr_imgs) // 20))
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=32, shuffle=False, num_workers=0)

    model, param_groups = build_refined_backbone(arch, len(class_names), fast_tail=fast_tail)
    model = model.to(device)

    counts = np.bincount(tr_y, minlength=len(class_names)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(class_names) * counts)
    weights = np.clip(weights, 0.45, 2.8)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    optimizer = torch.optim.AdamW(param_groups, weight_decay=2e-4)

    # Warmup de 1 época seguido de decaimento cosseno suave
    def lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.45
        progress = (ep_idx - 1) / max(1, epochs - 1)
        return float(0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_val_f1 = -1.0
    best_val_loss = 999.0
    best_epoch = 1
    best_state = None
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=2.0
            )
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        scheduler.step()

        va_probs, _ = predict_probs_cnn(model, dl_va, device, use_tta=False)
        va_preds = va_probs.argmax(axis=1)
        va_acc = float(accuracy_score(va_y, va_preds))
        va_f1 = float(f1_score(va_y, va_preds, average="macro", zero_division=0))
        va_probs_safe = np.clip(va_probs, 1e-6, 1.0)
        va_probs_safe /= va_probs_safe.sum(axis=1, keepdims=True)
        va_ll = float(log_loss(va_y, va_probs_safe, labels=list(range(len(class_names)))))

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_seen), 4),
            "val_acc": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
            "val_logloss": round(va_ll, 4),
        })

        # Critério de seleção no val: F1-macro com desempate suave por menor log-loss
        score = va_f1 - 0.015 * va_ll
        if score > best_score:
            best_score = score
            best_val_f1 = va_f1
            best_val_loss = va_ll
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Salva checkpoint para reuso em Sessões 4 (Cross-Dataset), 5 (Grad-CAM) e 9 (ONNX)
    ckpt_path = WEIGHTS_DIR / f"{dataset_key}_{arch}.pt"
    torch.save({
        "arch": arch,
        "dataset_key": dataset_key,
        "img_size": img_size,
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "state_dict": best_state or model.state_dict(),
    }, ckpt_path)

    # Avalia 1-vista (latência justa) e 4-vistas TTA em validação e teste
    va_probs_1v, _ = predict_probs_cnn(model, dl_va, device, use_tta=False)
    va_probs_tta, _ = predict_probs_cnn(model, dl_va, device, use_tta=True)
    te_probs_1v, infer_ms_1v = predict_probs_cnn(model, dl_te, device, use_tta=False)
    te_probs_tta, infer_ms_tta = predict_probs_cnn(model, dl_te, device, use_tta=True)

    m_1v = compute_metrics(te_y, te_probs_1v.argmax(axis=1), class_names)
    m_tta = compute_metrics(te_y, te_probs_tta.argmax(axis=1), class_names)

    va_f1_1v = float(f1_score(va_y, va_probs_1v.argmax(axis=1), average="macro", zero_division=0))
    va_f1_tta = float(f1_score(va_y, va_probs_tta.argmax(axis=1), average="macro", zero_division=0))
    use_tta_chosen = va_f1_tta >= va_f1_1v

    chosen_metrics = dict(m_tta if use_tta_chosen else m_1v)
    chosen_metrics.update({
        "img_size": img_size,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_val_f1, 4),
        "best_val_logloss": round(best_val_loss, 4),
        "val_f1_1view": round(va_f1_1v, 4),
        "val_f1_tta4": round(va_f1_tta, 4),
        "tta4_selected_on_val": bool(use_tta_chosen),
        "test_single_view": {"accuracy": m_1v["accuracy"], "f1_macro": m_1v["f1_macro"]},
        "test_tta4": {"accuracy": m_tta["accuracy"], "f1_macro": m_tta["f1_macro"]},
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms_1v, 2),
        "infer_ms_tta4": round(infer_ms_tta, 2),
        "checkpoint": str(ckpt_path.name),
        "history": history,
    })

    return {
        "metrics": chosen_metrics,
        "val_probs": va_probs_tta if use_tta_chosen else va_probs_1v,
        "test_probs": te_probs_tta if use_tta_chosen else te_probs_1v,
        "val_probs_1v": va_probs_1v,
        "test_probs_1v": te_probs_1v,
    }


def fit_pdi_probabilistic(
    tr_imgs: List[np.ndarray],
    tr_y: np.ndarray,
    va_imgs: List[np.ndarray],
    va_y: np.ndarray,
    te_imgs: List[np.ndarray],
    te_y: np.ndarray,
    class_names: List[str],
    resize_to: int = 192,
) -> Dict[str, Any]:
    """Extrai 118 atributos clássicos de PdI em 192px e gera probabilidades calibradas sem vazamento.

    - Modelo calibrado no treino (`svm_tr` / `rf_tr`) produz probabilidades em `val` para tuning
      dos pesos do Ensemble (zero vazamento).
    - Modelo final (`svm_full` / `rf_full` em train+val) produz probabilidades em `test`
      (mesmo protocolo justo do baseline PdI).
    """
    t0 = time.perf_counter()
    x_tr = np.vstack([extract_pdi_features(im, resize_to=resize_to, use_clahe=False) for im in tr_imgs])
    x_va = np.vstack([extract_pdi_features(im, resize_to=resize_to, use_clahe=False) for im in va_imgs])
    x_te = np.vstack([extract_pdi_features(im, resize_to=resize_to, use_clahe=False) for im in te_imgs])
    feat_time = time.perf_counter() - t0
    feat_ms = (feat_time / max(1, len(tr_imgs) + len(va_imgs) + len(te_imgs))) * 1000.0

    # 1) SVM-RBF probabilístico (Platt scaling interno via CV=5)
    t_s = time.perf_counter()
    svm_tr = make_pipeline(
        StandardScaler(),
        SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=SEED),
    )
    svm_tr.fit(x_tr, tr_y)
    va_probs_svm = svm_tr.predict_proba(x_va)

    x_full = np.vstack([x_tr, x_va])
    y_full = np.concatenate([tr_y, va_y])
    svm_full = make_pipeline(
        StandardScaler(),
        SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=SEED),
    )
    svm_full.fit(x_full, y_full)
    svm_train_s = time.perf_counter() - t_s

    t_inf = time.perf_counter()
    te_probs_svm = svm_full.predict_proba(x_te)
    svm_infer_ms = ((time.perf_counter() - t_inf) / max(1, len(te_imgs))) * 1000.0 + feat_ms

    # 2) Random Forest (300 árvores) para comparação e eventual suporte em ensemble
    t_r = time.perf_counter()
    rf_tr = RandomForestClassifier(
        n_estimators=300, max_depth=None, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    rf_tr.fit(x_tr, tr_y)
    va_probs_rf = rf_tr.predict_proba(x_va)

    rf_full = RandomForestClassifier(
        n_estimators=300, max_depth=None, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    rf_full.fit(x_full, y_full)
    rf_train_s = time.perf_counter() - t_r

    t_inf_r = time.perf_counter()
    te_probs_rf = rf_full.predict_proba(x_te)
    rf_infer_ms = ((time.perf_counter() - t_inf_r) / max(1, len(te_imgs))) * 1000.0 + feat_ms

    # Escolhe na validação qual modelo clássico de PdI (SVM ou RF ou blend 50/50) entrega melhor probabilidade
    candidates_pdi = {
        "PdI_SVM_192": (va_probs_svm, te_probs_svm, svm_infer_ms, svm_train_s + feat_time),
        "PdI_RF_192": (va_probs_rf, te_probs_rf, rf_infer_ms, rf_train_s + feat_time),
        "PdI_SVM_RF_Blend": (
            0.6 * va_probs_svm + 0.4 * va_probs_rf,
            0.6 * te_probs_svm + 0.4 * te_probs_rf,
            svm_infer_ms + 0.5,
            svm_train_s + rf_train_s + feat_time,
        ),
    }

    svm_metrics = compute_metrics(te_y, te_probs_svm.argmax(axis=1), class_names)
    svm_metrics.update({
        "val_f1_macro": round(float(f1_score(va_y, va_probs_svm.argmax(axis=1), average="macro", zero_division=0)), 4),
        "train_time_s": round(svm_train_s + feat_time, 2),
        "infer_ms_per_img": round(svm_infer_ms, 2),
        "resize_to": resize_to,
    })

    rf_metrics = compute_metrics(te_y, te_probs_rf.argmax(axis=1), class_names)
    rf_metrics.update({
        "val_f1_macro": round(float(f1_score(va_y, va_probs_rf.argmax(axis=1), average="macro", zero_division=0)), 4),
        "train_time_s": round(rf_train_s + feat_time, 2),
        "infer_ms_per_img": round(rf_infer_ms, 2),
        "resize_to": resize_to,
    })

    return {
        "svm_metrics": svm_metrics,
        "rf_metrics": rf_metrics,
        "va_probs_svm": va_probs_svm,
        "te_probs_svm": te_probs_svm,
        "va_probs_rf": va_probs_rf,
        "te_probs_rf": te_probs_rf,
        "candidates": candidates_pdi,
        "feat_ms": round(feat_ms, 2),
    }


def optimize_ensemble_on_val(
    va_y: np.ndarray,
    te_y: np.ndarray,
    class_names: List[str],
    p_va_pdi: np.ndarray,
    p_te_pdi: np.ndarray,
    p_va_eff: np.ndarray,
    p_te_eff: np.ndarray,
    p_va_rn: np.ndarray,
    p_te_rn: np.ndarray,
    infer_ms_pdi: float,
    infer_ms_eff: float,
    infer_ms_rn: float,
) -> Dict[str, Any]:
    """Otimiza pesos convexos do Ensemble PdI-SVM + CNNs estritamente em validação (zero vazamento).

    Avalia:
    1) Ensemble 2-vias: PdI-SVM + EfficientNet-B0
    2) Ensemble 2-vias: PdI-SVM + ResNet18-192
    3) Ensemble Triplo Híbrido: PdI-SVM + EfficientNet-B0 + ResNet18-192 (principal)
    """
    n_cls = len(class_names)
    labels_idx = list(range(n_cls))

    def _eval_weights(w_pdi: float, w_eff: float, w_rn: float) -> Tuple[float, float, float]:
        pv = w_pdi * p_va_pdi + w_eff * p_va_eff + w_rn * p_va_rn
        pv_safe = np.clip(pv, 1e-6, 1.0)
        pv_safe /= pv_safe.sum(axis=1, keepdims=True)
        f1 = float(f1_score(va_y, pv.argmax(axis=1), average="macro", zero_division=0))
        ll = float(log_loss(va_y, pv_safe, labels=labels_idx))
        # Critério principal: val F1-Macro, regularizado por menor log-loss para evitar overfitting de empates
        return f1 - 0.025 * ll, f1, ll

    # 1) Grid 2-vias PdI + EfficientNet
    best_2eff = (-1e9, 0.3, 0.7, 0.0, 999.0)
    for wp in np.linspace(0.1, 0.8, 15):
        we = 1.0 - wp
        sc, f1, ll = _eval_weights(float(wp), float(we), 0.0)
        if sc > best_2eff[0]:
            best_2eff = (sc, float(wp), float(we), f1, ll)

    # 2) Grid 2-vias PdI + ResNet18
    best_2rn = (-1e9, 0.3, 0.7, 0.0, 999.0)
    for wp in np.linspace(0.1, 0.8, 15):
        wr = 1.0 - wp
        sc, f1, ll = _eval_weights(float(wp), 0.0, float(wr))
        if sc > best_2rn[0]:
            best_2rn = (sc, float(wp), float(wr), f1, ll)

    # 3) Grid 3-vias Híbrido (garante contribuição genuína de PdI >= 0.10 e CNNs >= 0.20)
    best_3 = (-1e9, 0.2, 0.4, 0.4, 0.0, 999.0)
    grid_vals = [round(x, 2) for x in np.linspace(0.0, 0.8, 17)]
    for wp in grid_vals:
        if wp < 0.10:
            continue
        rem = round(1.0 - wp, 2)
        if rem < 0.20:
            continue
        for we in grid_vals:
            wr = round(rem - we, 2)
            if wr < -1e-6:
                continue
            wr = max(0.0, wr)
            if abs(wp + we + wr - 1.0) > 1e-4:
                continue
            sc, f1, ll = _eval_weights(wp, we, wr)
            if sc > best_3[0]:
                best_3 = (sc, wp, we, wr, f1, ll)

    def _package(name: str, wp: float, we: float, wr: float, val_f1: float, val_ll: float) -> Dict[str, Any]:
        pt = wp * p_te_pdi + we * p_te_eff + wr * p_te_rn
        preds = pt.argmax(axis=1)
        m = compute_metrics(te_y, preds, class_names)
        inf_ms = (infer_ms_pdi if wp > 0 else 0.0) + (infer_ms_eff if we > 0 else 0.0) + (infer_ms_rn if wr > 0 else 0.0)
        m.update({
            "name": name,
            "weights": {"PdI": round(wp, 2), "EfficientNet_B0": round(we, 2), "ResNet18_192": round(wr, 2)},
            "val_f1_macro": round(val_f1, 4),
            "val_logloss": round(val_ll, 4),
            "infer_ms_per_img": round(inf_ms, 2),
        })
        return m, preds

    m_2eff, _ = _package("Ensemble_PdI_EffNet", best_2eff[1], best_2eff[2], 0.0, best_2eff[3], best_2eff[4])
    m_2rn, _ = _package("Ensemble_PdI_ResNet18", best_2rn[1], 0.0, best_2rn[2], best_2rn[3], best_2rn[4])
    m_3, pred_3 = _package("Ensemble_Hibrido_PdI_CNNs", best_3[1], best_3[2], best_3[3], best_3[4], best_3[5])

    # Análise de complementaridade de erros no teste (PdI vs. Melhor CNN vs. Ensemble Híbrido)
    pdi_pred = p_te_pdi.argmax(axis=1)
    eff_pred = p_te_eff.argmax(axis=1)
    rn_pred = p_te_rn.argmax(axis=1)
    cnn_blend_pred = (0.5 * p_te_eff + 0.5 * p_te_rn).argmax(axis=1)

    pdi_ok = (pdi_pred == te_y)
    cnn_ok = (cnn_blend_pred == te_y)
    ens_ok = (pred_3 == te_y)
    complementarity = {
        "n_test": int(len(te_y)),
        "both_correct": int((pdi_ok & cnn_ok).sum()),
        "only_pdi_correct": int((pdi_ok & ~cnn_ok).sum()),
        "only_cnn_correct": int((~pdi_ok & cnn_ok).sum()),
        "both_wrong": int((~pdi_ok & ~cnn_ok).sum()),
        "ensemble_correct": int(ens_ok.sum()),
        "cnn_blend_f1_macro": round(float(f1_score(te_y, cnn_blend_pred, average="macro", zero_division=0)), 4),
        "eff_vs_rn_disagreement_pct": round(float((eff_pred != rn_pred).mean() * 100.0), 1),
    }

    return {
        "Ensemble_PdI_EffNet": m_2eff,
        "Ensemble_PdI_ResNet18": m_2rn,
        "Ensemble_Hibrido_PdI_CNNs": m_3,
        "complementarity": complementarity,
    }


def plot_session3_figure(refined: Dict[str, Any], out_path: Path) -> Path:
    """Gera fig03b_classificacao_192px_efficientnet_ensemble.png (2 painéis científicos, 240 DPI)."""
    ds_map = refined["datasets"]
    keys = [k for k in TARGET_DATASETS if k in ds_map]
    # Inclui eventual 5o dataset bônus se executado
    for k in ds_map:
        if k not in keys:
            keys.append(k)

    short_labels = {
        "rocole_leaf": "RoCoLe\n(Folha Robusta)",
        "coffee_leaf_multi": "Doenças Foliares\n(5 classes)",
        "rust_multispec": "Ferrugem\nMultiespectral",
        "bean_quality": "Qualidade/Peneira\nGrão (9 cls)",
        "cherry_ripening": "Maturação\nCerejas (5 cls)",
    }
    labels = [short_labels.get(k, ds_map[k]["short_title"]) for k in keys]

    base_pdi = [ds_map[k]["baseline_128px"]["PdI_SVM_RBF"]["f1_macro"] * 100.0 for k in keys]
    base_rn = [ds_map[k]["baseline_128px"]["ResNet18"]["f1_macro"] * 100.0 for k in keys]
    ref_rn = [ds_map[k]["refined_192px"]["ResNet18_192"]["f1_macro"] * 100.0 for k in keys]
    ref_eff = [ds_map[k]["refined_192px"]["EfficientNet_B0_192"]["f1_macro"] * 100.0 for k in keys]
    ref_ens = [ds_map[k]["refined_192px"]["Ensemble_PdI_CNN"]["f1_macro"] * 100.0 for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9), gridspec_kw={"width_ratios": [1.45, 1.0]}, dpi=240)

    # Painel A: Comparativo direto Baseline 128px vs. Refinado 192px + Ensemble
    x = np.arange(len(keys))
    w = 0.165
    series = [
        (-2.0 * w, base_pdi, "PdI-SVM (Base 128px)", COFFEE_PALETTE["muted"]),
        (-1.0 * w, base_rn, "ResNet18 (Base 128px)", COFFEE_PALETTE["caramel"]),
        (0.0 * w, ref_rn, "ResNet18 Estendido (192px)", COFFEE_PALETTE["roast"]),
        (1.0 * w, ref_eff, "EfficientNet-B0 (192px)", COFFEE_PALETTE["leaf"]),
        (2.0 * w, ref_ens, "Ensemble Híbrido (PdI + CNNs)", COFFEE_PALETTE["cherry"]),
    ]
    for off, vals, lbl, col in series:
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                rotation=90,
                color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("F1-Macro no Conjunto de Teste (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A) Evolução de F1-Macro: Baseline 128px → 192px + Ensemble", fontsize=11.0, fontweight="bold")
    ax1.grid(axis="y", alpha=0.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.1, frameon=True)

    # Painel B: Ganhos reais (Δ p.p.) sobre ResNet18-128 e sobre Melhor Baseline 128px
    delta_vs_rn128 = [
        max(ref_rn[i], ref_eff[i], ref_ens[i]) - base_rn[i]
        for i in range(len(keys))
    ]
    best_base_all = [
        max(
            ds_map[k]["baseline_128px"]["PdI_RandomForest"]["f1_macro"],
            ds_map[k]["baseline_128px"]["PdI_SVM_RBF"]["f1_macro"],
            ds_map[k]["baseline_128px"]["MobileNetV3_Small"]["f1_macro"],
            ds_map[k]["baseline_128px"]["ResNet18"]["f1_macro"],
        ) * 100.0
        for k in keys
    ]
    delta_vs_best_base = [ref_ens[i] - best_base_all[i] for i in range(len(keys))]

    y_pos = np.arange(len(keys))
    h = 0.34
    b1 = ax2.barh(y_pos - h / 2, delta_vs_rn128, h, label="Melhor 192px/Ensemble vs. ResNet18 (128px)", color=COFFEE_PALETTE["leaf"])
    b2 = ax2.barh(y_pos + h / 2, delta_vs_best_base, h, label="Ensemble Híbrido vs. Melhor Baseline (PdI/CNN)", color=COFFEE_PALETTE["cherry"])
    ax2.axvline(0.0, color="#334155", linewidth=1.0)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.8)

    all_d = delta_vs_rn128 + delta_vs_best_base
    xmin = min(min(all_d) - 4.0, -2.0)
    xmax = max(max(all_d) + 6.5, 10.0)
    ax2.set_xlim(xmin, xmax)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_width()
            sinal = "+" if v >= 0 else ""
            ha = "left" if v >= 0 else "right"
            pad = 0.45 if v >= 0 else -0.45
            ax2.text(
                v + pad,
                b.get_y() + b.get_height() / 2.0,
                f"{sinal}{v:.1f} p.p.",
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax2.set_xlabel("Ganho de F1-Macro no Teste (pontos percentuais)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B) Ganho Real (Δ p.p.) sobre o Baseline 128px", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="x", alpha=0.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.1, frameon=True)

    fig.suptitle(
        "Sessão 3 — Classificação Avançada 192px (5–12 Épocas): EfficientNet-B0, ResNet18 Estendido e Ensemble PdI+CNN",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_dataset_experiment(
    key: str,
    cls_base_datasets: Dict[str, Any],
    img_size: int = 192,
    epochs: int = 12,
    fast_tail: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Executa o protocolo completo da Sessão 3 em um dataset pareado."""
    t_ds = time.perf_counter()
    print(f"\n{'=' * 74}", flush=True)
    print(f">>> [{key}] Carregando split pareado oficial/estratificado (SEED={SEED})...", flush=True)
    bundle = load_classification_dataset(key)
    tr_imgs, tr_y = bundle["train"]
    va_imgs, va_y = bundle["val"]
    te_imgs, te_y = bundle["test"]
    cnames = bundle["class_names"]
    print(
        f"    {bundle['short_title']} | tr={len(tr_imgs)} va={len(va_imgs)} te={len(te_imgs)} | "
        f"classes({len(cnames)})={cnames}",
        flush=True,
    )

    # 1) PdI Clássico Probabilístico em 192px
    print(f"    [1/4] Extraindo 118 atributos PdI (192px) + SVM-RBF/RF calibrados...", flush=True)
    pdi_pkg = fit_pdi_probabilistic(tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames, resize_to=img_size)
    print(
        f"          PdI-SVM-192: Acc={pdi_pkg['svm_metrics']['accuracy']*100:.1f}% "
        f"F1={pdi_pkg['svm_metrics']['f1_macro']*100:.1f}% (val={pdi_pkg['svm_metrics']['val_f1_macro']*100:.1f}%) | "
        f"PdI-RF-192: F1={pdi_pkg['rf_metrics']['f1_macro']*100:.1f}%",
        flush=True,
    )

    # 2) EfficientNet-B0 @ 192px
    print(f"    [2/4] Treinando EfficientNet-B0 ({img_size}px, {epochs} épocas, fast_tail={fast_tail})...", flush=True)
    eff_pkg = train_refined_cnn(
        key, "efficientnet_b0", tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames,
        img_size=img_size, epochs=epochs, fast_tail=fast_tail,
    )
    em = eff_pkg["metrics"]
    print(
        f"          EfficientNet-B0: Acc={em['accuracy']*100:.1f}% F1={em['f1_macro']*100:.1f}% "
        f"(1v={em['test_single_view']['f1_macro']*100:.1f}% | TTA4={em['test_tta4']['f1_macro']*100:.1f}% | "
        f"best_ep={em['best_epoch']} | t={em['train_time_s']}s | {em['infer_ms_per_img']} ms/img)",
        flush=True,
    )

    # 3) ResNet18 Estendido @ 192px
    print(f"    [3/4] Treinando ResNet18 Estendido ({img_size}px, {epochs} épocas, fast_tail={fast_tail})...", flush=True)
    rn_pkg = train_refined_cnn(
        key, "resnet18_192", tr_imgs, tr_y, va_imgs, va_y, te_imgs, te_y, cnames,
        img_size=img_size, epochs=epochs, fast_tail=fast_tail,
    )
    rm = rn_pkg["metrics"]
    print(
        f"          ResNet18-192:    Acc={rm['accuracy']*100:.1f}% F1={rm['f1_macro']*100:.1f}% "
        f"(1v={rm['test_single_view']['f1_macro']*100:.1f}% | TTA4={rm['test_tta4']['f1_macro']*100:.1f}% | "
        f"best_ep={rm['best_epoch']} | t={rm['train_time_s']}s | {rm['infer_ms_per_img']} ms/img)",
        flush=True,
    )

    # 4) Ensemble Híbrido (PdI-SVM + EfficientNet-B0 + ResNet18-192) calibrado em val
    print(f"    [4/4] Calibrando Ensemble Híbrido (PdI-SVM + CNNs) na validação (zero vazamento)...", flush=True)
    # Usa PdI-SVM (ou PdI-RF se val_f1 do RF for claramente superior, ex. em rust_multispec)
    use_rf_pdi = pdi_pkg["rf_metrics"]["val_f1_macro"] > pdi_pkg["svm_metrics"]["val_f1_macro"] + 0.02
    pdi_tag = "PdI_RF_192" if use_rf_pdi else "PdI_SVM_192"
    va_p_pdi = pdi_pkg["va_probs_rf"] if use_rf_pdi else pdi_pkg["va_probs_svm"]
    te_p_pdi = pdi_pkg["te_probs_rf"] if use_rf_pdi else pdi_pkg["te_probs_svm"]
    ms_pdi = pdi_pkg["rf_metrics"]["infer_ms_per_img"] if use_rf_pdi else pdi_pkg["svm_metrics"]["infer_ms_per_img"]

    ens_pkg = optimize_ensemble_on_val(
        va_y, te_y, cnames,
        va_p_pdi, te_p_pdi,
        eff_pkg["val_probs"], eff_pkg["test_probs"],
        rn_pkg["val_probs"], rn_pkg["test_probs"],
        ms_pdi, em["infer_ms_per_img"], rm["infer_ms_per_img"],
    )
    ens_main = ens_pkg["Ensemble_Hibrido_PdI_CNNs"]
    ens_main["pdi_component"] = pdi_tag
    ens_main["train_time_s"] = round(
        em["train_time_s"] + rm["train_time_s"] + pdi_pkg["svm_metrics"]["train_time_s"], 2
    )

    base_models = cls_base_datasets[key]["models"]
    base_summary = {
        m: {
            "accuracy": base_models[m]["accuracy"],
            "f1_macro": base_models[m]["f1_macro"],
            "infer_ms_per_img": base_models[m]["infer_ms_per_img"],
            "per_class_f1": base_models[m]["per_class_f1"],
        }
        for m in ("PdI_RandomForest", "PdI_SVM_RBF", "MobileNetV3_Small", "ResNet18")
        if m in base_models
    }
    best_base_f1 = max(v["f1_macro"] for v in base_summary.values())
    best_ref_f1 = max(em["f1_macro"], rm["f1_macro"], ens_main["f1_macro"])
    print(
        f"          Ensemble Híbrido ({pdi_tag} + CNNs, w={ens_main['weights']}): "
        f"Acc={ens_main['accuracy']*100:.1f}% F1={ens_main['f1_macro']*100:.1f}% "
        f"| Δ vs. ResNet18-128: {(best_ref_f1 - base_summary['ResNet18']['f1_macro'])*100:+.1f} p.p. "
        f"| Δ vs. Melhor Base: {(ens_main['f1_macro'] - best_base_f1)*100:+.1f} p.p. "
        f"({(time.perf_counter() - t_ds):.1f}s)",
        flush=True,
    )
    print(
        f"          Complementaridade no teste: ambos ok={ens_pkg['complementarity']['both_correct']}, "
        f"só PdI ok={ens_pkg['complementarity']['only_pdi_correct']}, "
        f"só CNN ok={ens_pkg['complementarity']['only_cnn_correct']}, "
        f"ensemble ok={ens_pkg['complementarity']['ensemble_correct']}/{ens_pkg['complementarity']['n_test']}",
        flush=True,
    )

    ds_refined_entry = {
        "hf_id": bundle["hf_id"],
        "short_title": bundle["short_title"],
        "stage": bundle["stage"],
        "n_train": len(tr_imgs),
        "n_val": len(va_imgs),
        "n_test": len(te_imgs),
        "class_names": cnames,
        "img_size": img_size,
        "epochs": epochs,
        "baseline_128px": base_summary,
        "refined_192px": {
            "PdI_SVM_192": pdi_pkg["svm_metrics"],
            "PdI_RF_192": pdi_pkg["rf_metrics"],
            "EfficientNet_B0_192": em,
            "ResNet18_192": rm,
            "Ensemble_PdI_EffNet": ens_pkg["Ensemble_PdI_EffNet"],
            "Ensemble_PdI_ResNet18": ens_pkg["Ensemble_PdI_ResNet18"],
            "Ensemble_PdI_CNN": ens_main,
        },
        "complementarity": ens_pkg["complementarity"],
        "gains_pp": {
            "efficientnet_vs_resnet128": round((em["f1_macro"] - base_summary["ResNet18"]["f1_macro"]) * 100.0, 2),
            "resnet192_vs_resnet128": round((rm["f1_macro"] - base_summary["ResNet18"]["f1_macro"]) * 100.0, 2),
            "ensemble_vs_resnet128": round((ens_main["f1_macro"] - base_summary["ResNet18"]["f1_macro"]) * 100.0, 2),
            "ensemble_vs_best_baseline": round((ens_main["f1_macro"] - best_base_f1) * 100.0, 2),
        },
        "elapsed_s": round(time.perf_counter() - t_ds, 1),
    }

    # Modelos compactos para adicionar ao classification_results.json (preservando os 4 baselines intactos)
    extra_models_for_main = {
        "EfficientNet_B0_192": em,
        "ResNet18_192": rm,
        "Ensemble_PdI_CNN": ens_main,
    }
    return ds_refined_entry, extra_models_for_main


def run_session3(
    img_size: int = 192,
    epochs: int = 12,
    min_script_min: float = 15.0,
    resume: bool = False,
    fast_tail: bool = False,
) -> None:
    t_start = time.perf_counter()
    print("=" * 74)
    print(
        f"SESSÃO 3 (5H LOOP): CLASSIFICAÇÃO AVANÇADA {img_size}px ({epochs} ÉPOCAS, resume={resume}, fast_tail={fast_tail}) "
        f"| CPU threads={NUM_CPU_THREADS}"
    )
    print("=" * 74, flush=True)

    cls_path = RESULTS_DIR / "classification_results.json"
    cls_res = json.loads(cls_path.read_text(encoding="utf-8"))
    ref_path = RESULTS_DIR / "classification_refined.json"

    if resume and ref_path.exists():
        refined_out = json.loads(ref_path.read_text(encoding="utf-8"))
        refined_out.setdefault("datasets", {})
        # Restaura modelos extras dos datasets já concluídos no classification_results.json
        for k_done, d_done in refined_out["datasets"].items():
            if k_done in cls_res["datasets"]:
                for mk in ("EfficientNet_B0_192", "ResNet18_192", "Ensemble_PdI_CNN"):
                    if mk in d_done.get("refined_192px", {}):
                        cls_res["datasets"][k_done]["models"][mk] = d_done["refined_192px"][mk]
        print(f">>> Retomando Sessão 3 ({list(refined_out['datasets'].keys())} já salvos).", flush=True)
    else:
        refined_out = {
            "session": 3,
            "protocol": {
                "img_size": img_size,
                "epochs": epochs,
                "seed": SEED,
                "loss": "CrossEntropyLoss(class_weight, label_smoothing=0.05)",
                "optimizer": "AdamW(discriminative LR, weight_decay=2e-4) + Warmup(1 ep) + CosineAnnealing",
                "tta": "4-view flip TTA (selected strictly on validation F1-Macro)",
                "ensemble": "Convex probability fusion (PdI-192 + EfficientNet-B0 + ResNet18-192), weights tuned strictly on validation",
                "cpu_threads": NUM_CPU_THREADS,
            },
            "datasets": {},
            "summary": {},
        }

    for key in TARGET_DATASETS:
        if resume and key in refined_out["datasets"]:
            print(f">>> Pulando [{key}] (já concluído na primeira etapa desta sessão).", flush=True)
            continue
        ep_k = epochs if key != "bean_quality" else max(epochs, 7)
        entry, extra_models = run_dataset_experiment(
            key, cls_res["datasets"], img_size=img_size, epochs=ep_k, fast_tail=fast_tail
        )
        refined_out["datasets"][key] = entry
        for mk, mv in extra_models.items():
            cls_res["datasets"][key]["models"][mk] = mv

        # Salva progresso incremental após cada dataset
        ref_path.write_text(json.dumps(refined_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Se concluiu os 4 datasets obrigatórios com folga antes de min_script_min,
    # aprofunda a sessão executando também o 5o dataset de campo (cherry_ripening) em 192px!
    elapsed_4_min = (time.perf_counter() - t_start) / 60.0
    if elapsed_4_min < min_script_min and "cherry_ripening" in cls_res["datasets"]:
        print(
            f"\n>>> Os 4 datasets principais concluíram em {elapsed_4_min:.1f} min (< {min_script_min:.1f} min). "
            f"Expandindo refinamento 192px também para [cherry_ripening] (maturação de cerejas, 5 classes)...",
            flush=True,
        )
        entry5, extra5 = run_dataset_experiment("cherry_ripening", cls_res["datasets"], img_size=img_size, epochs=epochs)
        refined_out["datasets"]["cherry_ripening"] = entry5
        for mk, mv in extra5.items():
            cls_res["datasets"]["cherry_ripening"]["models"][mk] = mv

    # Consolida médias nos 4 datasets-alvo (e geral se houver bônus)
    core_keys = [k for k in TARGET_DATASETS if k in refined_out["datasets"]]
    all_keys = list(refined_out["datasets"].keys())

    def _avg(keys_sub: List[str], section: str, model_key: str) -> float:
        vals = [refined_out["datasets"][k][section][model_key]["f1_macro"] for k in keys_sub]
        return round(float(np.mean(vals)), 4)

    def _avg_best_base(keys_sub: List[str]) -> float:
        vals = [
            max(v["f1_macro"] for v in refined_out["datasets"][k]["baseline_128px"].values())
            for k in keys_sub
        ]
        return round(float(np.mean(vals)), 4)

    refined_out["summary"] = {
        "core_4_datasets": core_keys,
        "all_refined_datasets": all_keys,
        "mean_f1_core4": {
            "Baseline_PdI_SVM_128": _avg(core_keys, "baseline_128px", "PdI_SVM_RBF"),
            "Baseline_MobileNetV3_128": _avg(core_keys, "baseline_128px", "MobileNetV3_Small"),
            "Baseline_ResNet18_128": _avg(core_keys, "baseline_128px", "ResNet18"),
            "Baseline_Best_Per_Dataset": _avg_best_base(core_keys),
            "Refined_ResNet18_192": _avg(core_keys, "refined_192px", "ResNet18_192"),
            "Refined_EfficientNet_B0_192": _avg(core_keys, "refined_192px", "EfficientNet_B0_192"),
            "Refined_Ensemble_PdI_CNN": _avg(core_keys, "refined_192px", "Ensemble_PdI_CNN"),
        },
        "mean_f1_all": {
            "Baseline_ResNet18_128": _avg(all_keys, "baseline_128px", "ResNet18"),
            "Baseline_Best_Per_Dataset": _avg_best_base(all_keys),
            "Refined_ResNet18_192": _avg(all_keys, "refined_192px", "ResNet18_192"),
            "Refined_EfficientNet_B0_192": _avg(all_keys, "refined_192px", "EfficientNet_B0_192"),
            "Refined_Ensemble_PdI_CNN": _avg(all_keys, "refined_192px", "Ensemble_PdI_CNN"),
        },
        "total_duration_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }

    # Calcula duração real acumulada considerando retomada
    sum_ds_min = sum(d.get("elapsed_s", 0.0) for d in refined_out["datasets"].values()) / 60.0
    refined_out["summary"]["total_duration_min"] = round(max(sum_ds_min, (time.perf_counter() - t_start) / 60.0), 2)

    # Persiste classification_refined.json e atualiza classification_results.json
    ref_path.write_text(json.dumps(refined_out, indent=2, ensure_ascii=False), encoding="utf-8")
    cls_res["refined_session3_192px"] = {
        "summary": refined_out["summary"],
        "protocol": refined_out["protocol"],
        "figure": "fig03b_classificacao_192px_efficientnet_ensemble.png",
    }
    cls_path.write_text(json.dumps(cls_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gera figura dedicada da Sessão 3
    fig_out = FIGURES_DIR / "fig03b_classificacao_192px_efficientnet_ensemble.png"
    plot_session3_figure(refined_out, fig_out)

    s4 = refined_out["summary"]["mean_f1_core4"]
    print("\n" + "=" * 74)
    print(f">>> SESSÃO 3 CONCLUÍDA em {refined_out['summary']['total_duration_min']:.1f} min!")
    print(
        f"    Média F1-Macro (4 bases alvo): "
        f"ResNet18-128={s4['Baseline_ResNet18_128']*100:.1f}% | "
        f"Melhor Base={s4['Baseline_Best_Per_Dataset']*100:.1f}% -> "
        f"ResNet18-192={s4['Refined_ResNet18_192']*100:.1f}% | "
        f"EfficientNet-B0={s4['Refined_EfficientNet_B0_192']*100:.1f}% | "
        f"Ensemble PdI+CNN={s4['Refined_Ensemble_PdI_CNN']*100:.1f}%"
    )
    print(f"    Figura salva em: {fig_out}")
    print("=" * 74, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--min-script-min", type=float, default=15.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast-tail", action="store_true")
    args = parser.parse_args()
    run_session3(
        img_size=args.img_size,
        epochs=args.epochs,
        min_script_min=args.min_script_min,
        resume=args.resume,
        fast_tail=args.fast_tail,
    )
