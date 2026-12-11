"""Benchmark completo de classificação de imagens de café (PdI Clássico vs. Deep Learning).

Executa em todos os datasets de classificação de café do Hugging Face:
- PdI Clássico (RGB/HSV/CIELAB + LBP + Gradientes + Índices Agronômicos) + Random Forest
- PdI Clássico + SVM (RBF)
- Deep Learning: MobileNetV3-Small (Transfer Learning + Fine-Tuning)
- Deep Learning: ResNet18 (Transfer Learning + Fine-Tuning)
- Ablaçoes de PdI: (1) RGB vs. 5 bandas multiespectrais na ferrugem; (2) CLAHE em CIELAB vs. crua.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    CLS_BATCH_SIZE,
    CLS_EPOCHS_FINETUNE,
    CLS_EPOCHS_HEAD,
    CLS_IMG_SIZE,
    NUM_THREADS,
    RESULTS_DIR,
    SEED,
)
from src.pdi_features import apply_clahe_lab, extract_pdi_features

torch.set_num_threads(NUM_THREADS)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CoffeeImageDataset(Dataset):
    """Dataset PyTorch em memória para imagens RGB de café."""

    def __init__(
        self,
        images: List[np.ndarray],
        labels: List[int],
        transform=None,
        use_clahe: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform
        self.use_clahe = use_clahe

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        if self.use_clahe:
            img = apply_clahe_lab(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def _make_transforms(img_size: int = CLS_IMG_SIZE):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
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


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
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


def run_pdi_classical_models(
    train_imgs: List[np.ndarray],
    train_y: np.ndarray,
    val_imgs: List[np.ndarray],
    val_y: np.ndarray,
    test_imgs: List[np.ndarray],
    test_y: np.ndarray,
    class_names: List[str],
    use_clahe: bool = False,
) -> Dict[str, Any]:
    """Extrai features clássicas de PdI e avalia Random Forest e SVM-RBF."""
    t0 = time.perf_counter()
    x_tr = np.vstack([extract_pdi_features(im, use_clahe=use_clahe) for im in train_imgs])
    x_va = np.vstack([extract_pdi_features(im, use_clahe=use_clahe) for im in val_imgs])
    x_te = np.vstack([extract_pdi_features(im, use_clahe=use_clahe) for im in test_imgs])
    feat_time = time.perf_counter() - t0
    feat_ms_per_img = (feat_time / max(1, len(train_imgs) + len(val_imgs) + len(test_imgs))) * 1000.0

    x_tr_full = np.vstack([x_tr, x_va])
    y_tr_full = np.concatenate([train_y, val_y])

    out: Dict[str, Any] = {
        "feature_dim": int(x_tr.shape[1]),
        "feature_extract_ms_per_img": round(feat_ms_per_img, 2),
    }

    # 1. Random Forest
    t1 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(x_tr_full, y_tr_full)
    rf_train_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    rf_pred = rf.predict(x_te)
    rf_infer_ms = ((time.perf_counter() - t2) / max(1, len(test_imgs))) * 1000.0 + feat_ms_per_img
    rf_m = _compute_metrics(test_y, rf_pred, class_names)
    rf_m.update({
        "train_time_s": round(rf_train_s + feat_time, 2),
        "infer_ms_per_img": round(rf_infer_ms, 2),
    })
    out["PdI_RandomForest"] = rf_m

    # 2. SVM RBF
    t3 = time.perf_counter()
    svm = make_pipeline(
        StandardScaler(),
        SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", random_state=SEED),
    )
    svm.fit(x_tr_full, y_tr_full)
    svm_train_s = time.perf_counter() - t3

    t4 = time.perf_counter()
    svm_pred = svm.predict(x_te)
    svm_infer_ms = ((time.perf_counter() - t4) / max(1, len(test_imgs))) * 1000.0 + feat_ms_per_img
    svm_m = _compute_metrics(test_y, svm_pred, class_names)
    svm_m.update({
        "train_time_s": round(svm_train_s + feat_time, 2),
        "infer_ms_per_img": round(svm_infer_ms, 2),
    })
    out["PdI_SVM_RBF"] = svm_m
    out["_cache"] = (x_tr_full, y_tr_full, x_te, test_y)
    return out


def _build_backbone(arch: str, num_classes: int) -> nn.Module:
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        # Descongela últimos blocos + cabeça classificadora para fine-tuning rápido e efetivo
        for p in model.features[-3:].parameters():
            p.requires_grad = True
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        for p in model.classifier.parameters():
            p.requires_grad = True
        return model
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        for p in model.fc.parameters():
            p.requires_grad = True
        return model
    raise ValueError(f"Arquitetura desconhecida: {arch}")


def train_and_eval_cnn(
    arch: str,
    train_imgs: List[np.ndarray],
    train_y: np.ndarray,
    val_imgs: List[np.ndarray],
    val_y: np.ndarray,
    test_imgs: List[np.ndarray],
    test_y: np.ndarray,
    class_names: List[str],
    epochs: int = CLS_EPOCHS_HEAD + CLS_EPOCHS_FINETUNE,
    img_size: int = CLS_IMG_SIZE,
    use_clahe: bool = False,
) -> Dict[str, Any]:
    """Treina CNN via transfer learning + fine-tuning parcial e avalia no conjunto de teste."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, eval_tf = _make_transforms(img_size)

    ds_tr = CoffeeImageDataset(train_imgs, train_y.tolist(), transform=train_tf, use_clahe=use_clahe)
    ds_va = CoffeeImageDataset(val_imgs, val_y.tolist(), transform=eval_tf, use_clahe=use_clahe)
    ds_te = CoffeeImageDataset(test_imgs, test_y.tolist(), transform=eval_tf, use_clahe=use_clahe)

    batch_sz = min(CLS_BATCH_SIZE, max(12, len(train_imgs) // 24))
    n_epochs = max(epochs, 10) if arch == "mobilenet_v3_small" else epochs

    dl_tr = DataLoader(ds_tr, batch_size=batch_sz, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=CLS_BATCH_SIZE, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=CLS_BATCH_SIZE, shuffle=False, num_workers=0)

    model = _build_backbone(arch, len(class_names)).to(device)

    # Pesos de classe inversamente proporcionais à frequência para lidar com desbalanceamento real
    counts = np.bincount(train_y, minlength=len(class_names)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(class_names) * counts)
    weights = np.clip(weights, 0.4, 3.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    if arch == "mobilenet_v3_small":
        head_params = list(model.classifier.parameters())
        feat_params = [p for p in model.features.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": feat_params, "lr": 8e-4}, {"params": head_params, "lr": 2.5e-3}],
            weight_decay=1e-4,
        )
    else:
        head_params = list(model.fc.parameters())
        feat_params = [p for p in model.layer4.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": feat_params, "lr": 5e-4}, {"params": head_params, "lr": 1.5e-3}],
            weight_decay=1e-4,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, n_epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        scheduler.step()

        model.eval()
        va_preds, va_true = [], []
        with torch.no_grad():
            for xb, yb in dl_va:
                logits = model(xb.to(device))
                va_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                va_true.extend(yb.numpy().tolist())
        va_acc = float(accuracy_score(va_true, va_preds))
        va_f1 = float(f1_score(va_true, va_preds, average="macro", zero_division=0))
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_seen), 4),
            "val_acc": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
        })
        if va_f1 >= best_val_f1:
            best_val_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    te_preds = []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for xb, _ in dl_te:
            logits = model(xb.to(device))
            te_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    infer_ms = ((time.perf_counter() - t_inf) / max(1, len(test_imgs))) * 1000.0

    metrics = _compute_metrics(test_y, np.array(te_preds), class_names)
    metrics.update({
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms, 2),
        "best_val_f1": round(best_val_f1, 4),
        "history": history,
        "predictions": te_preds,
    })
    return metrics


def run_multispectral_ablation(
    x_rgb_tr: np.ndarray,
    y_tr: np.ndarray,
    x_rgb_te: np.ndarray,
    y_te: np.ndarray,
    ms_tr: np.ndarray,
    ms_te: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Ablação de PdI: compara RGB puro vs. 5 bandas multiespectrais vs. Fusão RGB+Multiespectral."""
    results = {}
    combos = {
        "Somente_RGB_PdI": (x_rgb_tr, x_rgb_te),
        "Somente_Multiespectral_5Bandas": (ms_tr, ms_te),
        "Fusao_RGB_Mais_Multiespectral": (np.hstack([x_rgb_tr, ms_tr]), np.hstack([x_rgb_te, ms_te])),
    }
    for name, (xtr, xte) in combos.items():
        clf = make_pipeline(
            StandardScaler(),
            SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", random_state=SEED),
        )
        clf.fit(xtr, y_tr)
        pred = clf.predict(xte)
        m = _compute_metrics(y_te, pred, class_names)
        m["feature_dim"] = int(xtr.shape[1])
        results[name] = m
    return results


def save_classification_results(results: Dict[str, Any], path: Path | None = None) -> Path:
    out = path or (RESULTS_DIR / "classification_results.json")
    # Remove caches grandes e listas brutas desnecessárias no JSON final
    clean = json.loads(json.dumps(results, default=str))
    out.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
