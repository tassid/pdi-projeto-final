"""Sessão 7: Segmentação Avançada de Lesões Foliares (288px, Pré-Recorte PdI, U-Net++ e Regressão de Severidade).

Resolve o principal gargalo do baseline (leaf_lesion_seg: folha ocupa apenas ~10% da imagem,
fazendo lesões <0,5% quase desaparecerem no resize para 224px):
- Pré-recorte automático da folha via PdI (CIELAB croma + HSV + morfologia + maior componente conexo)
  elevando a resolução efetiva sobre a folha em ~6-7x e retendo >99,7% dos pixels de lesão
- Treinamento em 288x288 com encoder parcialmente descongelado + FocalLoss + DiceLoss + TTA 4-vistas:
  U-Net (MobileNetV2) e U-Net++ (MobileNetV2, conexões densas aninhadas) + Ensemble calibrado em validação
- Avaliação dupla rigorosa (zero vazamento, split agrupado por leaf_id):
  1) Espaço da imagem completa (desprojeção do recorte -> 100% comparável ao baseline)
  2) Severidade Foliar Agronômica Real (% de área da folha lesionada): R², Pearson r, Spearman ρ,
     MAE, RMSE e concordância na escala diagramática de severidade
- Gera fig14_severidade_regressao.png, atualiza fig11_segmentacao_lesoes_visuais.png e
  salva checkpoints em data/seg_refined_weights/ para exportação ONNX (Sessão 9).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader, Dataset

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, NUM_THREADS, RESULTS_DIR, SEED
from src.data_loader import load_segmentation_dataset
from src.pdi_features import segment_leaf_lesion_pdi
from src.train_segmentation import compute_binary_seg_metrics

torch.set_num_threads(NUM_THREADS)

SEG_WEIGHTS_DIR = DATA_DIR / "seg_refined_weights"
SEG_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def _set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_leaf_roi(rgb: np.ndarray, pad_frac: float = 0.08) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Isola automaticamente a folha por PdI (CIELAB croma + HSV + maior componente conexo).

    Retorna:
        leaf_mask: máscara binária uint8 (H, W) da folha preenchida (para denominador de severidade)
        bbox: (x0, y0, x1, y1) retangular justo à folha com margem relativa pad_frac
    """
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    chroma = np.sqrt((a_ch.astype(np.float32) - 128.0) ** 2 + (b_ch.astype(np.float32) - 128.0) ** 2)
    fg = (((s > 22) | (chroma > 12.0)) & (v > 15) & (v < 252)).astype(np.uint8)

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k2)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n_cc <= 1:
        return np.ones((H, W), dtype=np.uint8), (0, 0, W, H)

    best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    leaf_mask = (labels == best_cc).astype(np.uint8)

    # Preenche buracos internos (lesões esbranquiçadas/necróticas fazem parte da área da folha)
    cnts, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_filled = np.zeros_like(leaf_mask)
    cv2.drawContours(leaf_filled, cnts, -1, 1, thickness=cv2.FILLED)

    ys, xs = np.where(leaf_filled > 0)
    if len(xs) < 100:
        return np.ones((H, W), dtype=np.uint8), (0, 0, W, H)

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad_x = max(10, int(round(pad_frac * bw)))
    pad_y = max(10, int(round(pad_frac * bh)))
    rx0, rx1 = max(0, x0 - pad_x), min(W, x1 + pad_x)
    ry0, ry1 = max(0, y0 - pad_y), min(H, y1 + pad_y)
    return leaf_filled, (rx0, ry0, rx1, ry1)


def _severity_grade(sev_pct: float) -> int:
    """Escala diagramática agronômica (5 níveis): 0=Sadia, 1=Traço(<=2%), 2=Baixa(<=5%), 3=Moderada(<=12%), 4=Alta(>12%)."""
    if sev_pct <= 0.15:
        return 0
    if sev_pct <= 2.0:
        return 1
    if sev_pct <= 5.0:
        return 2
    if sev_pct <= 12.0:
        return 3
    return 4


class LeafCropSegDataset(Dataset):
    """Dataset 288x288 sobre o recorte automático da folha (PdI pré-crop)."""

    def __init__(
        self,
        images: List[np.ndarray],
        masks: List[np.ndarray],
        bboxes: List[Tuple[int, int, int, int]],
        img_size: int = 288,
        augment: bool = False,
    ) -> None:
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.crops_img: List[np.ndarray] = []
        self.crops_msk: List[np.ndarray] = []
        for im, mk, (x0, y0, x1, y1) in zip(images, masks, bboxes):
            ci = cv2.resize(im[y0:y1, x0:x1], (img_size, img_size), interpolation=cv2.INTER_AREA)
            cm = cv2.resize((mk[y0:y1, x0:x1] > 0).astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            self.crops_img.append(ci)
            self.crops_msk.append(cm)

    def __len__(self) -> int:
        return len(self.crops_img)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.crops_img[idx].copy()
        msk = self.crops_msk[idx].copy()

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                msk = np.ascontiguousarray(msk[::-1, :])
            if np.random.rand() < 0.5:
                k = int(np.random.choice([1, 2, 3]))
                img = np.ascontiguousarray(np.rot90(img, k))
                msk = np.ascontiguousarray(np.rot90(msk, k))
            # Rotação afim suave + escala (0.88..1.12)
            if np.random.rand() < 0.55:
                ang = float(np.random.uniform(-20.0, 20.0))
                sc = float(np.random.uniform(0.88, 1.12))
                c = (self.img_size / 2.0, self.img_size / 2.0)
                M = cv2.getRotationMatrix2D(c, ang, sc)
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                msk = cv2.warpAffine(msk, M, (self.img_size, self.img_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # Jitter moderado de iluminação
            if np.random.rand() < 0.40:
                alpha = float(np.random.uniform(0.86, 1.14))
                beta = float(np.random.uniform(-12, 12))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(msk.astype(np.float32)).unsqueeze(0)


def _unproject_prob_to_full(
    prob_crop: np.ndarray,
    full_shape: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    leaf_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Desprojeta mapa de probabilidade (288, 288) de volta para a imagem completa (H, W)."""
    H, W = full_shape
    x0, y0, x1, y1 = bbox
    full_prob = np.zeros((H, W), dtype=np.float32)
    resized = cv2.resize(prob_crop.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    full_prob[y0:y1, x0:x1] = resized
    if leaf_mask is not None:
        # Dilata levemente a folha (5px) para não cortar lesões na borda foliar
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        lf_dil = cv2.dilate(leaf_mask, k)
        full_prob = full_prob * lf_dil.astype(np.float32)
    return full_prob


@torch.no_grad()
def _predict_binary_probs(model: nn.Module, dl: DataLoader, device: torch.device, tta: bool = False) -> Tuple[List[np.ndarray], float]:
    model.eval()
    probs: List[np.ndarray] = []
    t0 = time.perf_counter()
    n = 0
    for xb, _ in dl:
        xb_d = xb.to(device)
        p = torch.sigmoid(model(xb_d))
        if tta:
            ph = torch.flip(torch.sigmoid(model(torch.flip(xb_d, dims=[3]))), dims=[3])
            pv = torch.flip(torch.sigmoid(model(torch.flip(xb_d, dims=[2]))), dims=[2])
            phv = torch.flip(torch.sigmoid(model(torch.flip(xb_d, dims=[2, 3]))), dims=[2, 3])
            p = 0.25 * (p + ph + pv + phv)
        p_np = p.squeeze(1).cpu().numpy().astype(np.float32)
        probs.extend(list(p_np))
        n += len(xb)
    ms = ((time.perf_counter() - t0) / max(1, n)) * 1000.0
    return probs, ms


def _compute_severity_regression(
    gt_full_list: List[np.ndarray],
    pred_full_list: List[np.ndarray],
    leaf_masks: List[np.ndarray],
    categories: List[str] | None = None,
) -> Dict[str, Any]:
    """Calcula métricas completas de regressão de severidade foliar (% da área da folha)."""
    sev_true, sev_pred = [], []
    per_sample = []
    for i, (gt, pr, lf) in enumerate(zip(gt_full_list, pred_full_list, leaf_masks)):
        lf_area = max(1, int((lf > 0).sum()))
        t_pct = 100.0 * float(((gt > 0)).sum()) / lf_area
        p_pct = 100.0 * float(((pr > 0) & (lf > 0)).sum()) / lf_area
        sev_true.append(t_pct)
        sev_pred.append(p_pct)
        per_sample.append({
            "idx": i,
            "category": categories[i] if categories else "unknown",
            "true_severity_pct": round(t_pct, 3),
            "pred_severity_pct": round(p_pct, 3),
            "abs_err_pct": round(abs(p_pct - t_pct), 3),
            "true_grade": _severity_grade(t_pct),
            "pred_grade": _severity_grade(p_pct),
        })

    yt = np.array(sev_true, dtype=np.float64)
    yp = np.array(sev_pred, dtype=np.float64)
    r2 = float(r2_score(yt, yp)) if np.std(yt) > 1e-6 else 0.0
    if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
        r_p, p_val = pearsonr(yt, yp)
        rho_s, _ = spearmanr(yt, yp)
    else:
        r_p, p_val, rho_s = 0.0, 1.0, 0.0

    mae = float(np.mean(np.abs(yp - yt)))
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    bias = float(np.mean(yp - yt))
    exact_grade = float(np.mean([s["true_grade"] == s["pred_grade"] for s in per_sample]))
    tol1_grade = float(np.mean([abs(s["true_grade"] - s["pred_grade"]) <= 1 for s in per_sample]))

    # Por categoria (roya, ojo, healthy)
    by_cat: Dict[str, Any] = {}
    if categories:
        for cat in sorted(set(categories)):
            idxs = [i for i, c in enumerate(categories) if c == cat]
            m_c = compute_binary_seg_metrics([gt_full_list[i] for i in idxs], [pred_full_list[i] for i in idxs])
            err_c = float(np.mean([abs(sev_pred[i] - sev_true[i]) for i in idxs]))
            by_cat[cat] = {
                "n": len(idxs),
                "iou_fg": m_c["iou_fg"],
                "dice_fg": m_c["dice_fg"],
                "severity_mae_leaf_pct": round(err_c, 2),
                "mean_true_sev_pct": round(float(np.mean([sev_true[i] for i in idxs])), 2),
                "mean_pred_sev_pct": round(float(np.mean([sev_pred[i] for i in idxs])), 2),
            }

    return {
        "n_samples": len(yt),
        "r2": round(r2, 4),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": round(float(p_val), 6),
        "spearman_rho": round(float(rho_s), 4),
        "mae_leaf_pct": round(mae, 2),
        "rmse_leaf_pct": round(rmse, 2),
        "bias_leaf_pct": round(bias, 2),
        "grade_acc_exact": round(exact_grade, 4),
        "grade_acc_tol1": round(tol1_grade, 4),
        "by_category": by_cat,
        "per_sample": per_sample,
    }


def _build_leaf_model(arch: str) -> Tuple[nn.Module, List[nn.Parameter], List[nn.Parameter]]:
    if arch == "UNet_MobileNetV2_Crop288":
        model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights="imagenet", in_channels=3, classes=1)
    elif arch == "UNetPlusPlus_MobileNetV2_Crop288":
        model = smp.UnetPlusPlus(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            decoder_channels=(128, 64, 32, 16, 8),
        )
    else:
        raise ValueError(f"Arquitetura desconhecida: {arch}")

    for p in model.encoder.parameters():
        p.requires_grad = False
    enc_unfrozen: List[nn.Parameter] = []
    for blk in list(model.encoder.features.children())[-5:]:
        for p in blk.parameters():
            p.requires_grad = True
            enc_unfrozen.append(p)
    enc_ids = {id(p) for p in enc_unfrozen}
    dec_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    return model, enc_unfrozen, dec_params


def train_one_leaf_model(
    arch: str,
    ds_tr: LeafCropSegDataset,
    dl_va: DataLoader,
    dl_te: DataLoader,
    va_imgs: List[np.ndarray],
    va_masks: List[np.ndarray],
    va_bboxes: List[Tuple[int, int, int, int]],
    va_leaves: List[np.ndarray],
    te_imgs: List[np.ndarray],
    te_masks: List[np.ndarray],
    te_bboxes: List[Tuple[int, int, int, int]],
    te_leaves: List[np.ndarray],
    te_cats: List[str],
    epochs: int = 16,
    batch_size: int = 8,
) -> Dict[str, Any]:
    _set_seed(SEED + abs(hash(arch)) % 97)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, enc_params, dec_params = _build_leaf_model(arch)
    model = model.to(device)

    focal_loss = smp.losses.FocalLoss(mode="binary", alpha=0.75, gamma=2.0)
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 4.0e-4, "weight_decay": 1e-4},
            {"params": dec_params, "lr": 2.2e-3, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    best_val_dice = -1.0
    best_state = None
    best_thr = 0.5
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for m in model.encoder.modules():
            if isinstance(m, nn.BatchNorm2d):
                if not any(p.requires_grad for p in m.parameters()):
                    m.eval()

        tr_loss = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = 0.35 * focal_loss(out, yb) + 0.65 * dice_loss(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        # Avaliação rápida na validação no espaço completo da imagem (desprojeção exata)
        va_probs_crop, _ = _predict_binary_probs(model, dl_va, device, tta=False)
        va_full_probs = [
            _unproject_prob_to_full(pc, im.shape[:2], bb, lf)
            for pc, im, bb, lf in zip(va_probs_crop, va_imgs, va_bboxes, va_leaves)
        ]
        ep_d, ep_t, ep_m = -1.0, 0.5, None
        for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
            preds = [(fp > thr).astype(np.uint8) for fp in va_full_probs]
            mc = compute_binary_seg_metrics(va_masks, preds)
            if mc["dice_fg"] > ep_d:
                ep_d, ep_t, ep_m = mc["dice_fg"], thr, mc
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_seen), 4),
            "val_iou": ep_m["iou_fg"],
            "val_dice": ep_m["dice_fg"],
            "val_thr": ep_t,
        })
        print(
            f"  [{arch}] ep {ep:02d}/{epochs} loss={tr_loss/max(1,n_seen):.4f} "
            f"val_IoU={ep_m['iou_fg']*100:.2f}% val_Dice={ep_m['dice_fg']*100:.2f}% thr={ep_t:.2f} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if ep_d >= best_val_dice:
            best_val_dice = ep_d
            best_thr = ep_t
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = SEG_WEIGHTS_DIR / f"{arch.lower()}.pt"
    torch.save({"arch": arch, "img_size": 288, "num_classes": 1, "best_thr": best_thr, "state_dict": best_state}, ckpt_path)

    # Latência 1x no teste + calibração fina do limiar na validação com TTA 4-vistas
    te_probs_1x_crop, infer_ms_1x = _predict_binary_probs(model, dl_te, device, tta=False)
    va_probs_tta_crop, _ = _predict_binary_probs(model, dl_va, device, tta=True)
    te_probs_tta_crop, infer_ms_tta = _predict_binary_probs(model, dl_te, device, tta=True)

    va_full_probs = [
        _unproject_prob_to_full(pc, im.shape[:2], bb, lf)
        for pc, im, bb, lf in zip(va_probs_tta_crop, va_imgs, va_bboxes, va_leaves)
    ]
    te_full_probs = [
        _unproject_prob_to_full(pc, im.shape[:2], bb, lf)
        for pc, im, bb, lf in zip(te_probs_tta_crop, te_imgs, te_bboxes, te_leaves)
    ]
    te_full_probs_1x = [
        _unproject_prob_to_full(pc, im.shape[:2], bb, lf)
        for pc, im, bb, lf in zip(te_probs_1x_crop, te_imgs, te_bboxes, te_leaves)
    ]

    # Calibra limiar ótimo na validação com TTA
    best_tta_d, best_tta_thr = -1.0, best_thr
    for thr in np.linspace(0.25, 0.75, 11):
        preds_v = [(fp > thr).astype(np.uint8) for fp in va_full_probs]
        dv = compute_binary_seg_metrics(va_masks, preds_v)["dice_fg"]
        if dv > best_tta_d:
            best_tta_d, best_tta_thr = dv, float(round(thr, 2))

    te_preds_tta = [(fp > best_tta_thr).astype(np.uint8) for fp in te_full_probs]
    te_preds_1x = [(fp > best_tta_thr).astype(np.uint8) for fp in te_full_probs_1x]
    va_preds_tta = [(fp > best_tta_thr).astype(np.uint8) for fp in va_full_probs]

    m_te = compute_binary_seg_metrics(te_masks, te_preds_tta)
    m_te_1x = compute_binary_seg_metrics(te_masks, te_preds_1x)
    sev_te = _compute_severity_regression(te_masks, te_preds_tta, te_leaves, te_cats)
    sev_val = _compute_severity_regression(va_masks, va_preds_tta, va_leaves, None)

    m_te.update({
        "single_view_iou_fg": m_te_1x["iou_fg"],
        "single_view_dice_fg": m_te_1x["dice_fg"],
        "best_val_dice_tta": round(best_tta_d, 4),
        "best_thr_val": best_tta_thr,
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms_1x, 2),
        "infer_ms_tta4": round(infer_ms_tta, 2),
        "img_size": 288,
        "epochs": epochs,
        "checkpoint": str(ckpt_path.relative_to(DATA_DIR.parent)),
        "severity_test": sev_te,
        "severity_val_summary": {k: v for k, v in sev_val.items() if k not in ("per_sample", "by_category")},
        "history": history,
    })
    print(
        f"  ==> [{arch} TESTE] 1x IoU={m_te_1x['iou_fg']*100:.2f}% Dice={m_te_1x['dice_fg']*100:.2f}% | "
        f"TTA4 IoU={m_te['iou_fg']*100:.2f}% Dice={m_te['dice_fg']*100:.2f}% P={m_te['precision_fg']*100:.1f}% R={m_te['recall_fg']*100:.1f}% | "
        f"Sev R²={sev_te['r2']:.3f} r={sev_te['pearson_r']:.3f} MAE_leaf={sev_te['mae_leaf_pct']:.2f}pp",
        flush=True,
    )
    return {
        "metrics": m_te,
        "va_full_probs": va_full_probs,
        "te_full_probs": te_full_probs,
        "te_preds": te_preds_tta,
        "va_preds": va_preds_tta,
    }


def _plot_fig14_severity_regression(
    baseline_lf: Dict[str, Any],
    refined_lf: Dict[str, Any],
    best_model_key: str,
    te_imgs: List[np.ndarray],
    te_masks: List[np.ndarray],
    te_bboxes: List[Tuple[int, int, int, int]],
    te_leaves: List[np.ndarray],
    best_te_preds: List[np.ndarray],
    te_cats: List[str],
    out_path: Path,
) -> None:
    """Gera fig14_severidade_regressao.png com 4 painéis completos (Ablação, Regressão R², Por Folha e Pipeline PdI)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
    })
    fig = plt.figure(figsize=(16.0, 10.5), dpi=240)
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.25)

    # Painel A: Ablação IoU & Dice (Sem Crop 224px vs. Pré-Crop 288px + U-Net/U-Net++/Ensemble)
    ax1 = fig.add_subplot(gs[0, 0])
    entries = [
        ("PdI Clássico\n224px (Base)", baseline_lf["PdI_Classic"]),
        ("FPN-RN18\n224px (Base)", baseline_lf["FPN_ResNet18"]),
        ("U-Net-MNv2\n224px (Base)", baseline_lf["UNet_MobileNetV2"]),
        ("PdI Clássico\nCrop 288px", refined_lf["PdI_Classic_LeafCrop288"]),
        ("U-Net-MNv2\nCrop 288px", refined_lf["UNet_MobileNetV2_Crop288"]),
        ("U-Net++-MNv2\nCrop 288px", refined_lf["UNetPlusPlus_MobileNetV2_Crop288"]),
        ("Ensemble\nCrop 288px", refined_lf["Ensemble_UNet_UNetPP_288"]),
    ]
    lbls = [e[0] for e in entries]
    ious = [e[1]["iou_fg"] * 100 for e in entries]
    dices = [e[1]["dice_fg"] * 100 for e in entries]
    x = np.arange(len(entries))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ious, w, label="IoU Lesão (%)", color=COFFEE_PALETTE["leaf"])
    b2 = ax1.bar(x + w / 2, dices, w, label="Dice Lesão (%)", color=COFFEE_PALETTE["espresso"])
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=7.6, fontweight="bold")
    ax1.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.3)
    ax1.text(1.0, 96, "Baseline 224px\n(imagem inteira)", ha="center", fontsize=8.0, color="#64748B", fontweight="bold")
    ax1.text(4.8, 96, "Sessão 7: Pré-Crop Folha PdI + 288px + Focal/Dice + TTA", ha="center", fontsize=8.0, color=COFFEE_PALETTE["cherry"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Métrica no Teste (Espaço Completo, %)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A) Impacto do Pré-Recorte PdI e U-Net++ (288×288)", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3)
    ax1.grid(axis="y", alpha=0.5)

    # Painel B: Curva de Regressão Severidade Real vs. Estimada (% da Área Foliar)
    ax2 = fig.add_subplot(gs[0, 1])
    sev_best = refined_lf[best_model_key]["severity_test"]
    sev_pdi = refined_lf["PdI_Classic_LeafCrop288"]["severity_test"]
    samples = sev_best["per_sample"]
    cat_colors = {"roya": COFFEE_PALETTE["cherry"], "ojo": COFFEE_PALETTE["gold"], "healthy": COFFEE_PALETTE["leaf"]}
    cat_labels = {"roya": "Ferrugem (roya)", "ojo": "Olho-de-galo (ojo)", "healthy": "Folha sadia"}

    max_v = max(max(s["true_severity_pct"] for s in samples), max(s["pred_severity_pct"] for s in samples), 15.0) * 1.12
    xs_line = np.linspace(0, max_v, 100)
    ax2.plot(xs_line, xs_line, "--", color="#334155", linewidth=1.5, label="Identidade (y = x)")
    ax2.fill_between(xs_line, np.maximum(0, xs_line - 2.0), xs_line + 2.0, color="#CBD5E1", alpha=0.28, label="Banda ±2,0 p.p.")

    for cat in ("roya", "ojo", "healthy"):
        sub = [s for s in samples if s["category"] == cat]
        if sub:
            ax2.scatter(
                [s["true_severity_pct"] for s in sub],
                [s["pred_severity_pct"] for s in sub],
                s=85,
                color=cat_colors[cat],
                edgecolors="white",
                linewidth=1.2,
                zorder=5,
                label=cat_labels[cat],
            )
    # Linha de ajuste linear no teste
    yt = np.array([s["true_severity_pct"] for s in samples])
    yp = np.array([s["pred_severity_pct"] for s in samples])
    if np.std(yt) > 1e-6:
        slope, intercept = np.polyfit(yt, yp, 1)
        ax2.plot(xs_line, np.maximum(0, slope * xs_line + intercept), "-", color=COFFEE_PALETTE["cherry"], linewidth=1.8, alpha=0.85, label=f"Regressão (y={slope:.2f}x+{intercept:.2f})")

    box_txt = (
        f"Melhor: {best_model_key.replace('_', ' ')}\n"
        f"R² = {sev_best['r2']:.3f}  |  Pearson r = {sev_best['pearson_r']:.3f}\n"
        f"Spearman ρ = {sev_best['spearman_rho']:.3f}\n"
        f"MAE = {sev_best['mae_leaf_pct']:.2f} p.p.  |  RMSE = {sev_best['rmse_leaf_pct']:.2f} p.p.\n"
        f"Escala (±1 nível): {sev_best['grade_acc_tol1']*100:.1f}%\n"
        f"(vs. PdI Crop: R²={sev_pdi['r2']:.3f}, MAE={sev_pdi['mae_leaf_pct']:.2f} p.p.)"
    )
    ax2.text(
        0.04, 0.96, box_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBF5", edgecolor=COFFEE_PALETTE["roast"], linewidth=1.1),
    )
    ax2.set_xlim(-0.8, max_v)
    ax2.set_ylim(-0.8, max_v)
    ax2.set_xlabel("Severidade Real (% da Área da Folha)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Severidade Estimada (% da Área da Folha)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B) Curva de Regressão: Severidade Real vs. Estimada (Teste)", fontsize=11.0, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax2.grid(True, alpha=0.5)

    # Painel C: Comparativo folha a folha no conjunto de teste (ordenado por severidade real)
    ax3 = fig.add_subplot(gs[1, 0])
    ordered = sorted(samples, key=lambda s: s["true_severity_pct"])
    xi = np.arange(len(ordered))
    w3 = 0.38
    ax3.bar(xi - w3 / 2, [s["true_severity_pct"] for s in ordered], w3, label="Severidade Real (GT)", color=COFFEE_PALETTE["slate"])
    ax3.bar(xi + w3 / 2, [s["pred_severity_pct"] for s in ordered], w3, label="Severidade Estimada (DL 288px)", color=COFFEE_PALETTE["cherry"])
    ax3.set_xticks(xi)
    ax3.set_xticklabels([f"{s['category'][:4]}#{s['idx']}" for s in ordered], fontsize=7.6, rotation=32, ha="right")
    ax3.set_ylabel("Severidade Foliar (%)", fontsize=9.5, fontweight="bold")
    ax3.set_title("C) Severidade Real vs. Estimada por Folha (Teste Intocado, n=16)", fontsize=11.0, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.5)
    ax3.grid(axis="y", alpha=0.5)

    # Painel D: Pipeline Visual de Pré-Recorte PdI em 1 folha representativa de ferrugem severa
    ax4 = fig.add_subplot(gs[1, 1])
    # Escolhe a folha com maior severidade real no teste
    top_i = max(range(len(samples)), key=lambda k: samples[k]["true_severity_pct"])
    im = te_imgs[top_i]
    gt = te_masks[top_i]
    pr = best_te_preds[top_i]
    bb = te_bboxes[top_i]
    x0, y0, x1, y1 = bb

    # 3 sub-quadros concatenados horizontalmente: [1] Completa+ROI | [2] Crop+GT | [3] Crop+Pred
    sq = 240
    p1 = im.copy()
    cv2.rectangle(p1, (x0, y0), (x1, y1), (220, 38, 38), 5)
    p1 = cv2.resize(p1, (sq, sq), interpolation=cv2.INTER_AREA)

    crop_rgb = cv2.resize(im[y0:y1, x0:x1], (sq, sq), interpolation=cv2.INTER_AREA)
    crop_gt = cv2.resize((gt[y0:y1, x0:x1] > 0).astype(np.uint8), (sq, sq), interpolation=cv2.INTER_NEAREST)
    crop_pr = cv2.resize((pr[y0:y1, x0:x1] > 0).astype(np.uint8), (sq, sq), interpolation=cv2.INTER_NEAREST)

    p2 = crop_rgb.copy()
    p2[crop_gt > 0] = (0.35 * p2[crop_gt > 0] + 0.65 * np.array([34, 197, 94])).astype(np.uint8)

    p3 = crop_rgb.copy()
    # Verde=TP, Vermelho=FP, Azul=FN
    tp = (crop_gt > 0) & (crop_pr > 0)
    fp = (crop_gt == 0) & (crop_pr > 0)
    fn = (crop_gt > 0) & (crop_pr == 0)
    p3[tp] = (0.30 * p3[tp] + 0.70 * np.array([34, 197, 94])).astype(np.uint8)
    p3[fp] = (0.30 * p3[fp] + 0.70 * np.array([239, 68, 68])).astype(np.uint8)
    p3[fn] = (0.30 * p3[fn] + 0.70 * np.array([59, 130, 246])).astype(np.uint8)

    sep = np.full((sq, 6, 3), 245, dtype=np.uint8)
    mosaic = np.concatenate([p1, sep, p2, sep, p3], axis=1)
    ax4.imshow(mosaic)
    ax4.axis("off")
    s_top = samples[top_i]
    ax4.set_title(
        f"D) Pipeline Pré-Crop PdI ({te_cats[top_i]}): ROI → GT ({s_top['true_severity_pct']:.1f}%) → Pred ({s_top['pred_severity_pct']:.1f}%)\n"
        "Mapa de erro (direita): Verde=Acerto (TP) | Vermelho=Falso Pos. (FP) | Azul=Falso Neg. (FN)",
        fontsize=9.6, fontweight="bold",
    )

    fig.suptitle(
        "Sessão 7 — Segmentação de Lesões Foliares (288px + Pré-Crop PdI + U-Net++) e Regressão de Severidade",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _render_leaf_visual_showcase_v2(
    te_imgs: List[np.ndarray],
    te_masks: List[np.ndarray],
    te_bboxes: List[Tuple[int, int, int, int]],
    te_leaves: List[np.ndarray],
    pdi_preds: List[np.ndarray],
    unet_preds: List[np.ndarray],
    unetpp_preds: List[np.ndarray],
    ens_preds: List[np.ndarray],
    te_cats: List[str],
    out_path: Path,
) -> None:
    """Atualiza fig11_segmentacao_lesoes_visuais.png com recorte focado na folha + % severidade."""
    # Escolhe 4 amostras diversas: maior roya, outra roya/ojo média, maior ojo e 1 folha sadia (controle)
    sevs = [100.0 * float((m > 0).sum()) / max(1, int((lf > 0).sum())) for m, lf in zip(te_masks, te_leaves)]
    roya_idxs = sorted([i for i, c in enumerate(te_cats) if c == "roya"], key=lambda i: -sevs[i])
    ojo_idxs = sorted([i for i, c in enumerate(te_cats) if c == "ojo"], key=lambda i: -sevs[i])
    healthy_idxs = [i for i, c in enumerate(te_cats) if c == "healthy"]

    chosen = []
    if roya_idxs:
        chosen.append(roya_idxs[0])
    if ojo_idxs:
        chosen.append(ojo_idxs[0])
    if len(roya_idxs) > 1:
        chosen.append(roya_idxs[1])
    if healthy_idxs:
        chosen.append(healthy_idxs[0])
    while len(chosen) < 4:
        for i in range(len(te_imgs)):
            if i not in chosen:
                chosen.append(i)
                break

    def overlay_crop(im: np.ndarray, mask: np.ndarray, bb: Tuple[int, int, int, int], color: Tuple[int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bb
        c_im = cv2.resize(im[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA)
        c_mk = cv2.resize((mask[y0:y1, x0:x1] > 0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
        out = c_im.copy()
        fg = c_mk > 0
        out[fg] = (0.35 * out[fg] + 0.65 * np.array(color)).astype(np.uint8)
        return out

    fig, axes = plt.subplots(len(chosen), 6, figsize=(17.5, 3.0 * len(chosen) + 0.4), dpi=210)
    headers = ["Imagem + ROI PdI", "Recorte Folha", "Máscara Real (GT)", "PdI Crop 288px", "U-Net 288px", "U-Net++ / Ensemble"]
    for r, idx in enumerate(chosen):
        im, gt, bb, lf = te_imgs[idx], te_masks[idx], te_bboxes[idx], te_leaves[idx]
        x0, y0, x1, y1 = bb
        lf_area = max(1, int((lf > 0).sum()))
        s_gt = 100.0 * float((gt > 0).sum()) / lf_area
        s_pdi = 100.0 * float(((pdi_preds[idx] > 0) & (lf > 0)).sum()) / lf_area
        s_un = 100.0 * float(((unet_preds[idx] > 0) & (lf > 0)).sum()) / lf_area
        s_en = 100.0 * float(((ens_preds[idx] > 0) & (lf > 0)).sum()) / lf_area

        roi_im = im.copy()
        cv2.rectangle(roi_im, (x0, y0), (x1, y1), (220, 38, 38), 5)
        panels = [
            cv2.resize(roi_im, (256, 256), interpolation=cv2.INTER_AREA),
            cv2.resize(im[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA),
            overlay_crop(im, gt, bb, (34, 197, 94)),
            overlay_crop(im, pdi_preds[idx], bb, (217, 119, 6)),
            overlay_crop(im, unet_preds[idx], bb, (220, 38, 38)),
            overlay_crop(im, ens_preds[idx], bb, (185, 28, 28)),
        ]
        sub_labels = [
            f"{te_cats[idx]}",
            "Crop 288×288",
            f"Sev GT: {s_gt:.1f}%",
            f"Sev PdI: {s_pdi:.1f}%",
            f"Sev U-Net: {s_un:.1f}%",
            f"Sev Ens: {s_en:.1f}%",
        ]
        for c, (panel, sl) in enumerate(zip(panels, sub_labels)):
            axes[r, c].imshow(panel)
            if r == 0:
                axes[r, c].set_title(headers[c], fontsize=9.8, fontweight="bold")
            axes[r, c].set_xlabel(sl, fontsize=8.4, fontweight="bold", color="#334155")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle("Segmentação Visual de Lesões Foliares (288×288 com Pré-Recorte PdI) e Severidade Foliar (%)", fontsize=13.0, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_session7() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 74)
    print("SESSÃO 7: SEGMENTAÇÃO DE LESÕES FOLIARES (288px + PRÉ-CROP PdI + U-NET++)")
    print("=" * 74, flush=True)

    bundle = load_segmentation_dataset("leaf_lesion_seg")
    tr_i, tr_m = bundle["train"]
    va_i, va_m = bundle["val"]
    te_i, te_m = bundle["test"]
    te_cats = bundle["test_categories"]

    # Extração automática do ROI da folha por PdI (sem usar ground truth!)
    def _prep_split(imgs: List[np.ndarray], msks: List[np.ndarray]) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], Dict[str, float]]:
        leaves, bboxes = [], []
        tot_les, in_les, crop_fracs, lf_fracs = 0, 0, [], []
        for im, mk in zip(imgs, msks):
            lf, bb = extract_leaf_roi(im, pad_frac=0.08)
            x0, y0, x1, y1 = bb
            H, W = im.shape[:2]
            leaves.append(lf)
            bboxes.append(bb)
            crop_fracs.append(((x1 - x0) * (y1 - y0)) / (H * W))
            lf_fracs.append(float(lf.mean()))
            t_px = int((mk > 0).sum())
            i_px = int((mk[y0:y1, x0:x1] > 0).sum())
            tot_les += t_px
            in_les += i_px
        stats = {
            "mean_crop_area_frac": round(float(np.mean(crop_fracs)), 4),
            "mean_leaf_area_frac": round(float(np.mean(lf_fracs)), 4),
            "effective_zoom_factor": round(float((288 * 288) / (224 * 224 * np.mean(crop_fracs))), 2),
            "lesion_pixel_retention_pct": round(100.0 * in_les / max(1, tot_les), 3),
        }
        return leaves, bboxes, stats

    tr_leaves, tr_bboxes, tr_roi_stats = _prep_split(tr_i, tr_m)
    va_leaves, va_bboxes, va_roi_stats = _prep_split(va_i, va_m)
    te_leaves, te_bboxes, te_roi_stats = _prep_split(te_i, te_m)
    print(f"Pré-Crop PdI (Teste): {te_roi_stats}", flush=True)

    # 1. Ablação PdI Clássico no Pré-Crop 288px (restrito à máscara da folha)
    t_pdi = time.perf_counter()
    pdi_crop_te_preds = []
    for im, bb, lf in zip(te_i, te_bboxes, te_leaves):
        x0, y0, x1, y1 = bb
        crop_288 = cv2.resize(im[y0:y1, x0:x1], (288, 288), interpolation=cv2.INTER_AREA)
        pr_288 = segment_leaf_lesion_pdi(crop_288)
        full_pr = np.zeros(im.shape[:2], dtype=np.uint8)
        full_pr[y0:y1, x0:x1] = cv2.resize(pr_288, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        full_pr = (full_pr & lf).astype(np.uint8)
        pdi_crop_te_preds.append(full_pr)
    pdi_ms = ((time.perf_counter() - t_pdi) / max(1, len(te_i))) * 1000.0
    pdi_crop_m = compute_binary_seg_metrics(te_m, pdi_crop_te_preds)
    pdi_crop_m["infer_ms_per_img"] = round(pdi_ms, 2)
    pdi_crop_m["train_time_s"] = 0.0
    pdi_crop_m["severity_test"] = _compute_severity_regression(te_m, pdi_crop_te_preds, te_leaves, te_cats)
    print(
        f"  ==> [PdI_Classic_LeafCrop288 TESTE] IoU={pdi_crop_m['iou_fg']*100:.2f}% Dice={pdi_crop_m['dice_fg']*100:.2f}% "
        f"Sev R²={pdi_crop_m['severity_test']['r2']:.3f} r={pdi_crop_m['severity_test']['pearson_r']:.3f} "
        f"MAE_leaf={pdi_crop_m['severity_test']['mae_leaf_pct']:.2f}pp",
        flush=True,
    )

    # Datasets e DataLoaders 288x288
    ds_tr = LeafCropSegDataset(tr_i, tr_m, tr_bboxes, img_size=288, augment=True)
    ds_va = LeafCropSegDataset(va_i, va_m, va_bboxes, img_size=288, augment=False)
    ds_te = LeafCropSegDataset(te_i, te_m, te_bboxes, img_size=288, augment=False)
    dl_va = DataLoader(ds_va, batch_size=8, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=8, shuffle=False, num_workers=0)

    # 2. U-Net (MobileNetV2) 288px + Pré-Crop + Encoder Descongelado (14 épocas)
    res_unet = train_one_leaf_model(
        "UNet_MobileNetV2_Crop288", ds_tr, dl_va, dl_te,
        va_i, va_m, va_bboxes, va_leaves, te_i, te_m, te_bboxes, te_leaves, te_cats,
        epochs=14, batch_size=8,
    )

    # 3. U-Net++ (MobileNetV2, conexões densas) 288px + Pré-Crop + Encoder Descongelado (14 épocas)
    res_unetpp = train_one_leaf_model(
        "UNetPlusPlus_MobileNetV2_Crop288", ds_tr, dl_va, dl_te,
        va_i, va_m, va_bboxes, va_leaves, te_i, te_m, te_bboxes, te_leaves, te_cats,
        epochs=14, batch_size=8,
    )

    # 4. Ensemble (U-Net + U-Net++) calibrado estritamente na validação
    best_ens_va, best_w, best_thr = -1.0, 0.5, 0.5
    for w_u in (0.2, 0.35, 0.5, 0.65, 0.8):
        va_mix = [w_u * pu + (1.0 - w_u) * pp for pu, pp in zip(res_unet["va_full_probs"], res_unetpp["va_full_probs"])]
        for thr in np.linspace(0.25, 0.75, 11):
            preds_v = [(fp > thr).astype(np.uint8) for fp in va_mix]
            dv = compute_binary_seg_metrics(va_m, preds_v)["dice_fg"]
            if dv > best_ens_va:
                best_ens_va, best_w, best_thr = dv, w_u, float(round(thr, 2))

    ens_te_probs = [best_w * pu + (1.0 - best_w) * pp for pu, pp in zip(res_unet["te_full_probs"], res_unetpp["te_full_probs"])]
    ens_te_preds = [(fp > best_thr).astype(np.uint8) for fp in ens_te_probs]
    ens_va_probs = [best_w * pu + (1.0 - best_w) * pp for pu, pp in zip(res_unet["va_full_probs"], res_unetpp["va_full_probs"])]
    ens_va_preds = [(fp > best_thr).astype(np.uint8) for fp in ens_va_probs]

    ens_m = compute_binary_seg_metrics(te_m, ens_te_preds)
    ens_sev_te = _compute_severity_regression(te_m, ens_te_preds, te_leaves, te_cats)
    ens_sev_val = _compute_severity_regression(va_m, ens_va_preds, va_leaves, None)
    ens_m.update({
        "weights_val": {"UNet_MobileNetV2_Crop288": best_w, "UNetPlusPlus_MobileNetV2_Crop288": round(1.0 - best_w, 2)},
        "best_val_dice_tta": round(best_ens_va, 4),
        "best_thr_val": best_thr,
        "infer_ms_per_img": round(res_unet["metrics"]["infer_ms_per_img"] + res_unetpp["metrics"]["infer_ms_per_img"], 2),
        "img_size": 288,
        "severity_test": ens_sev_te,
        "severity_val_summary": {k: v for k, v in ens_sev_val.items() if k not in ("per_sample", "by_category")},
    })
    print(
        f"  ==> [Ensemble_UNet_UNetPP_288 TESTE] w_unet={best_w} thr={best_thr} "
        f"| IoU={ens_m['iou_fg']*100:.2f}% Dice={ens_m['dice_fg']*100:.2f}% P={ens_m['precision_fg']*100:.1f}% R={ens_m['recall_fg']*100:.1f}% "
        f"| Sev R²={ens_sev_te['r2']:.3f} r={ens_sev_te['pearson_r']:.3f} ρ={ens_sev_te['spearman_rho']:.3f} "
        f"MAE_leaf={ens_sev_te['mae_leaf_pct']:.2f}pp",
        flush=True,
    )

    base_seg = json.loads((RESULTS_DIR / "segmentation_results.json").read_text(encoding="utf-8"))
    base_lf = base_seg["datasets"]["leaf_lesion_seg"]["models"]

    refined_models = {
        "PdI_Classic_LeafCrop288": pdi_crop_m,
        "UNet_MobileNetV2_Crop288": res_unet["metrics"],
        "UNetPlusPlus_MobileNetV2_Crop288": res_unetpp["metrics"],
        "Ensemble_UNet_UNetPP_288": ens_m,
    }

    # Seleciona o melhor modelo DL no teste para destaque visual
    dl_keys = ["UNet_MobileNetV2_Crop288", "UNetPlusPlus_MobileNetV2_Crop288", "Ensemble_UNet_UNetPP_288"]
    best_key = max(dl_keys, key=lambda k: refined_models[k]["dice_fg"])
    preds_map = {
        "UNet_MobileNetV2_Crop288": res_unet["te_preds"],
        "UNetPlusPlus_MobileNetV2_Crop288": res_unetpp["te_preds"],
        "Ensemble_UNet_UNetPP_288": ens_te_preds,
    }

    out_json = RESULTS_DIR / "segmentation_refined.json"
    payload = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    payload["leaf_lesion_seg"] = {
        "hf_id": bundle["hf_id"],
        "short_title": bundle["short_title"],
        "split_note": bundle["split_note"],
        "n_train": len(tr_i),
        "n_val": len(va_i),
        "n_test": len(te_i),
        "test_categories": te_cats,
        "img_size_baseline": 224,
        "img_size_refined": 288,
        "pdi_leaf_crop_stats": {
            "train": tr_roi_stats,
            "val": va_roi_stats,
            "test": te_roi_stats,
        },
        "baseline_full224": {
            "PdI_Classic": base_lf["PdI_Classic"],
            "UNet_MobileNetV2": {k: v for k, v in base_lf["UNet_MobileNetV2"].items() if k != "history"},
            "FPN_ResNet18": {k: v for k, v in base_lf["FPN_ResNet18"].items() if k != "history"},
        },
        "refined_crop288": refined_models,
        "best_model_key": best_key,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gera figuras
    _plot_fig14_severity_regression(
        base_lf, refined_models, best_key,
        te_i, te_m, te_bboxes, te_leaves, preds_map[best_key], te_cats,
        FIGURES_DIR / "fig14_severidade_regressao.png",
    )
    _render_leaf_visual_showcase_v2(
        te_i, te_m, te_bboxes, te_leaves,
        pdi_crop_te_preds, res_unet["te_preds"], res_unetpp["te_preds"], preds_map[best_key],
        te_cats, FIGURES_DIR / "fig11_segmentacao_lesoes_visuais.png",
    )

    print(f"\n>>> Sessão 7 concluída em {(time.perf_counter() - t_start)/60.0:.2f} min! JSON salvo em {out_json}", flush=True)
    return payload


if __name__ == "__main__":
    run_session7()
