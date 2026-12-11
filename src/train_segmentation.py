"""Benchmark de segmentação semântica em café (PdI Clássico vs. U-Net vs. FPN).

Avalia:
1) Segmentação multiclasse (6 classes) e binária de maturação da cereja do café
   (InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete)
2) Segmentação binária de lesões foliares (ferrugem / olho-de-galo) e cálculo
   de severidade foliar (% de área lesionada) em cchery2001/pg26038-coffee-leaf-samples.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import FIGURES_DIR, NUM_THREADS, RESULTS_DIR, SEED, SEG_BATCH_SIZE, SEG_EPOCHS, SEG_IMG_SIZE
from src.pdi_features import segment_cherry_pdi_binary, segment_leaf_lesion_pdi

torch.set_num_threads(NUM_THREADS)


def _set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CoffeeSegDataset(Dataset):
    """Dataset PyTorch para pares imagem RGB + máscara inteira."""

    def __init__(
        self,
        images: List[np.ndarray],
        masks: List[np.ndarray],
        img_size: int = SEG_IMG_SIZE,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.masks = masks
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = cv2.resize(self.images[idx], (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(self.masks[idx], (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
            if np.random.rand() < 0.35:
                img = np.ascontiguousarray(img[::-1, :])
                msk = np.ascontiguousarray(msk[::-1, :])
            if np.random.rand() < 0.35:
                k = np.random.choice([1, 2, 3])
                img = np.ascontiguousarray(np.rot90(img, k))
                msk = np.ascontiguousarray(np.rot90(msk, k))
            if np.random.rand() < 0.3:
                alpha = float(np.random.uniform(0.88, 1.12))
                beta = float(np.random.uniform(-12, 12))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(msk.astype(np.int64))


def compute_binary_seg_metrics(y_true_list: List[np.ndarray], y_pred_list: List[np.ndarray]) -> Dict[str, float]:
    """Calcula IoU, Dice, precisão, revocação, acurácia por pixel e MAE de área (%)."""
    tp = fp = fn = tn = 0
    area_errs = []
    for yt, yp in zip(y_true_list, y_pred_list):
        t = (yt > 0).astype(np.uint8)
        p = (yp > 0).astype(np.uint8)
        tp += int(np.sum((t == 1) & (p == 1)))
        fp += int(np.sum((t == 0) & (p == 1)))
        fn += int(np.sum((t == 1) & (p == 0)))
        tn += int(np.sum((t == 0) & (p == 0)))
        area_errs.append(abs(float(t.mean()) - float(p.mean())) * 100.0)

    eps = 1e-6
    iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    pix_acc = (tp + tn) / (tp + fp + fn + tn + eps)
    return {
        "iou_fg": round(float(iou), 4),
        "dice_fg": round(float(dice), 4),
        "precision_fg": round(float(prec), 4),
        "recall_fg": round(float(rec), 4),
        "pixel_acc": round(float(pix_acc), 4),
        "area_mae_pct": round(float(np.mean(area_errs)), 2),
    }


def compute_multiclass_seg_metrics(
    y_true_list: List[np.ndarray],
    y_pred_list: List[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """Calcula mIoU, macro-Dice, IoU por classe e também projeção binária (fruto vs. fundo)."""
    n_cls = len(class_names)
    inter = np.zeros(n_cls, dtype=np.float64)
    union = np.zeros(n_cls, dtype=np.float64)
    denom_dice = np.zeros(n_cls, dtype=np.float64)
    correct_pix = 0
    total_pix = 0

    for yt, yp in zip(y_true_list, y_pred_list):
        correct_pix += int(np.sum(yt == yp))
        total_pix += int(yt.size)
        for c in range(n_cls):
            t_c = yt == c
            p_c = yp == c
            inter[c] += float(np.sum(t_c & p_c))
            union[c] += float(np.sum(t_c | p_c))
            denom_dice[c] += float(np.sum(t_c) + np.sum(p_c))

    per_cls_iou = {}
    per_cls_dice = {}
    valid_ious = []
    valid_dices = []
    for c in range(n_cls):
        if union[c] > 0:
            iou_c = inter[c] / union[c]
            dice_c = (2.0 * inter[c]) / max(1.0, denom_dice[c])
            per_cls_iou[class_names[c]] = round(float(iou_c), 4)
            per_cls_dice[class_names[c]] = round(float(dice_c), 4)
            valid_ious.append(iou_c)
            valid_dices.append(dice_c)

    fg_ious = [v for k, v in per_cls_iou.items() if k != class_names[0]]
    bin_m = compute_binary_seg_metrics(y_true_list, y_pred_list)

    return {
        "mIoU": round(float(np.mean(valid_ious)) if valid_ious else 0.0, 4),
        "mIoU_fg_classes": round(float(np.mean(fg_ious)) if fg_ious else 0.0, 4),
        "macro_Dice": round(float(np.mean(valid_dices)) if valid_dices else 0.0, 4),
        "pixel_acc": round(float(correct_pix / max(1, total_pix)), 4),
        "per_class_iou": per_cls_iou,
        "per_class_dice": per_cls_dice,
        "binary_fg_metrics": bin_m,
    }


def _build_seg_model(arch: str, num_classes: int) -> nn.Module:
    out_ch = 1 if num_classes == 2 else num_classes
    if arch == "unet_mobilenetv2":
        return smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_ch,
        )
    if arch == "fpn_resnet18":
        return smp.FPN(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_ch,
        )
    raise ValueError(f"Arquitetura de segmentação desconhecida: {arch}")


def train_eval_seg_model(
    arch: str,
    train_imgs: List[np.ndarray],
    train_masks: List[np.ndarray],
    val_imgs: List[np.ndarray],
    val_masks: List[np.ndarray],
    test_imgs: List[np.ndarray],
    test_masks: List[np.ndarray],
    class_names: List[str],
    epochs: int = SEG_EPOCHS,
    img_size: int = SEG_IMG_SIZE,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Treina modelo de segmentação (U-Net ou FPN) e retorna métricas e máscaras previstas no teste."""
    _set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = len(class_names)
    is_binary = n_cls == 2
    eff_img_size = max(img_size, 224) if is_binary else img_size
    eff_epochs = max(epochs, 18) if (is_binary and len(train_imgs) <= 120) else epochs

    ds_tr = CoffeeSegDataset(train_imgs, train_masks, img_size=eff_img_size, augment=True)
    ds_va = CoffeeSegDataset(val_imgs, val_masks, img_size=eff_img_size, augment=False)
    ds_te = CoffeeSegDataset(test_imgs, test_masks, img_size=eff_img_size, augment=False)

    dl_tr = DataLoader(ds_tr, batch_size=min(SEG_BATCH_SIZE, max(8, len(ds_tr) // 6)), shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=SEG_BATCH_SIZE, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=SEG_BATCH_SIZE, shuffle=False, num_workers=0)

    model = _build_seg_model(arch, n_cls).to(device)
    # Transfer learning eficiente em CPU: congela encoder pré-treinado ImageNet e treina decoder + cabeça
    for p in model.encoder.parameters():
        p.requires_grad = False

    if is_binary:
        # Calcula pos_weight adaptativo para lesões muito pequenas (<1% da imagem)
        fg_frac = float(np.mean([(m > 0).mean() for m in train_masks]))
        pw = float(np.clip((1.0 - fg_frac) / max(fg_frac, 1e-3), 3.0, 25.0))
        dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
        bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))
    else:
        dice_loss = smp.losses.DiceLoss(mode="multiclass")
        ce_loss = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2.5e-3 if is_binary else 1.5e-3,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=eff_epochs)

    best_score = -1.0
    best_state = None
    best_thr = 0.5
    history = []

    t0 = time.perf_counter()
    for ep in range(1, eff_epochs + 1):
        model.train()
        model.encoder.eval()
        tr_loss = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            if is_binary:
                y_bin = (yb > 0).float().unsqueeze(1)
                loss = 0.35 * bce_loss(out, y_bin) + 0.65 * dice_loss(out, y_bin)
            else:
                loss = 0.5 * ce_loss(out, yb) + 0.5 * dice_loss(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        model.eval()
        va_probs, va_preds, va_gt = [], [], []
        with torch.no_grad():
            for xb, yb in dl_va:
                out = model(xb.to(device))
                if is_binary:
                    prob = torch.sigmoid(out).squeeze(1).cpu().numpy()
                    gt = (yb > 0).numpy().astype(np.uint8)
                    va_probs.extend(list(prob))
                    va_gt.extend(list(gt))
                else:
                    pr = out.argmax(dim=1).cpu().numpy().astype(np.uint8)
                    gt = yb.numpy().astype(np.uint8)
                    va_preds.extend(list(pr))
                    va_gt.extend(list(gt))

        if is_binary:
            # Calibra limiar de probabilidade na validação
            ep_best_d, ep_best_t, ep_best_vm = -1.0, 0.5, None
            for thr in (0.35, 0.50, 0.65):
                cand = [(p > thr).astype(np.uint8) for p in va_probs]
                vm_c = compute_binary_seg_metrics(va_gt, cand)
                if vm_c["dice_fg"] > ep_best_d:
                    ep_best_d, ep_best_t, ep_best_vm = vm_c["dice_fg"], thr, vm_c
            vm = ep_best_vm
            score = vm["dice_fg"]
            history.append({
                "epoch": ep,
                "train_loss": round(tr_loss / max(1, n_seen), 4),
                "val_iou": vm["iou_fg"],
                "val_dice": vm["dice_fg"],
            })
        else:
            vm = compute_multiclass_seg_metrics(va_gt, va_preds, class_names)
            score = vm["mIoU"]
            history.append({
                "epoch": ep,
                "train_loss": round(tr_loss / max(1, n_seen), 4),
                "val_mIoU": vm["mIoU"],
                "val_dice": vm["macro_Dice"],
            })
        print(f"      [{arch}] ep {ep}/{eff_epochs} loss={tr_loss/max(1,n_seen):.4f} val_score={score:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        if score >= best_score:
            best_score = score
            if is_binary:
                best_thr = ep_best_t
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    te_preds, te_gt = [], []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for xb, yb in dl_te:
            out = model(xb.to(device))
            if is_binary:
                pr = (torch.sigmoid(out).squeeze(1) > best_thr).cpu().numpy().astype(np.uint8)
                gt = (yb > 0).numpy().astype(np.uint8)
            else:
                pr = out.argmax(dim=1).cpu().numpy().astype(np.uint8)
                gt = yb.numpy().astype(np.uint8)
            te_preds.extend(list(pr))
            te_gt.extend(list(gt))
    infer_ms = ((time.perf_counter() - t_inf) / max(1, len(test_imgs))) * 1000.0

    if is_binary:
        metrics: Dict[str, Any] = compute_binary_seg_metrics(te_gt, te_preds)
    else:
        metrics = compute_multiclass_seg_metrics(te_gt, te_preds, class_names)

    metrics.update({
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms, 2),
        "history": history,
    })
    return metrics, te_preds


def eval_pdi_seg_baseline(
    dataset_type: str,
    test_imgs: List[np.ndarray],
    test_masks: List[np.ndarray],
    img_size: int = SEG_IMG_SIZE,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Executa baseline clássico de PdI (CIELAB + Otsu + Morfologia) na segmentação."""
    t0 = time.perf_counter()
    preds, gts = [], []
    for im, msk in zip(test_imgs, test_masks):
        im_r = cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_AREA)
        m_r = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        if dataset_type == "leaf_lesion":
            pr = segment_leaf_lesion_pdi(im_r)
        else:
            pr = segment_cherry_pdi_binary(im_r)
        preds.append(pr)
        gts.append((m_r > 0).astype(np.uint8))
    elapsed_ms = ((time.perf_counter() - t0) / max(1, len(test_imgs))) * 1000.0
    m = compute_binary_seg_metrics(gts, preds)
    m["infer_ms_per_img"] = round(elapsed_ms, 2)
    m["train_time_s"] = 0.0
    return m, preds


def render_segmentation_showcase(
    title: str,
    test_imgs: List[np.ndarray],
    test_masks: List[np.ndarray],
    pdi_preds: List[np.ndarray],
    unet_preds: List[np.ndarray],
    fpn_preds: List[np.ndarray],
    out_file: Path,
    multiclass: bool = False,
    n_samples: int = 4,
) -> Path:
    """Gera figura comparativa lado a lado: Original | Máscara Real | PdI Clássico | U-Net | FPN."""
    import matplotlib.pyplot as plt

    # Prioriza imagens que tenham pixels de foreground
    ranked = sorted(range(len(test_masks)), key=lambda i: -float((test_masks[i] > 0).mean()))
    idxs = ranked[:n_samples]

    cmap_mc = np.array([
        [20, 20, 25],     # 0: fundo
        [46, 160, 67],    # 1: verde (unripe)
        [218, 165, 32],   # 2: cana (semi-ripe)
        [210, 35, 35],    # 3: cereja (ripe)
        [135, 35, 85],    # 4: passa (overripe)
        [110, 75, 50],    # 5: seco (dry)
    ], dtype=np.uint8)

    def colorize(img_rgb: np.ndarray, mask: np.ndarray, is_mc: bool) -> np.ndarray:
        im_r = cv2.resize(img_rgb, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
        if is_mc:
            colored = cmap_mc[np.clip(mask, 0, len(cmap_mc) - 1)]
            fg = mask > 0
            out = im_r.copy()
            out[fg] = (0.45 * im_r[fg] + 0.55 * colored[fg]).astype(np.uint8)
            return out
        out = im_r.copy()
        fg = mask > 0
        overlay = np.zeros_like(im_r)
        overlay[:, :, 0] = 220
        overlay[:, :, 1] = 40
        overlay[:, :, 2] = 40
        out[fg] = (0.45 * im_r[fg] + 0.55 * overlay[fg]).astype(np.uint8)
        return out

    fig, axes = plt.subplots(len(idxs), 5, figsize=(15.5, 3.1 * len(idxs)), dpi=200)
    if len(idxs) == 1:
        axes = np.array([axes])

    headers = ["Imagem Original", "Máscara Real (GT)", "PdI Clássico (Otsu/Lab)", "U-Net (MobileNetV2)", "FPN (ResNet18)"]
    for row_i, idx in enumerate(idxs):
        im = test_imgs[idx]
        gt = cv2.resize(test_masks[idx], (unet_preds[idx].shape[1], unet_preds[idx].shape[0]), interpolation=cv2.INTER_NEAREST)
        panels = [
            cv2.resize(im, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA),
            colorize(im, gt, multiclass),
            colorize(im, cv2.resize(pdi_preds[idx], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST), False),
            colorize(im, unet_preds[idx], multiclass),
            colorize(im, fpn_preds[idx], multiclass),
        ]
        for col_i, panel in enumerate(panels):
            axes[row_i, col_i].imshow(panel)
            if row_i == 0:
                axes[row_i, col_i].set_title(headers[col_i], fontsize=10, fontweight="bold")
            axes[row_i, col_i].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_file, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_file


def save_segmentation_results(results: Dict[str, Any], path: Path | None = None) -> Path:
    out = path or (RESULTS_DIR / "segmentation_results.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
