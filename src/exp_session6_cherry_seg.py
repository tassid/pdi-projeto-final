"""Sessão 6: Segmentação Avançada de Cerejas de Café (6 Classes, 224x224).

Refina o baseline de 160px com encoder congelado (mIoU 47,1%, Cana 0,04% na U-Net):
- Resolução 224x224 (1,96x mais pixels por imagem)
- Amostragem balanceada (WeightedRandomSampler) priorizando imagens com classes raras (Verde, Cana)
- Perda composta Weighted CrossEntropy (label_smoothing=0.02) + Multiclass DiceLoss
- Descongelamento parcial do último estágio do encoder com LR diferenciado (encoder vs. decoder)
- Comparação de 3 arquiteturas: U-Net (MobileNetV2), FPN (ResNet18) e DeepLabV3+ (ResNet18)
- TTA (Original + HFlip + VFlip) e Ensemble Soft-Voting calibrado estritamente na validação
- Salva checkpoints em data/seg_refined_weights/ para exportação ONNX (Sessão 9)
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
import matplotlib.patches as mpatches
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, NUM_THREADS, RESULTS_DIR, SEED
from src.data_loader import load_segmentation_dataset
from src.pdi_features import segment_cherry_pdi_binary
from src.train_segmentation import compute_binary_seg_metrics, compute_multiclass_seg_metrics

torch.set_num_threads(NUM_THREADS)

SEG_WEIGHTS_DIR = DATA_DIR / "seg_refined_weights"
SEG_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

CHERRY_CMAP = np.array([
    [25, 25, 32],     # 0: Fundo
    [46, 160, 67],    # 1: Verde
    [224, 172, 28],   # 2: Cana
    [214, 39, 40],    # 3: Cereja
    [138, 43, 98],    # 4: Passa
    [122, 82, 54],    # 5: Seco
], dtype=np.uint8)


def _set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CherrySegDataset224(Dataset):
    """Dataset 224x224 com aumentos geométricos e fotométricos preservadores de matiz."""

    def __init__(
        self,
        images: List[np.ndarray],
        masks: List[np.ndarray],
        img_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # Pré-redimensiona para 256px (treino) ou img_size (val/test) para evitar gargalo de CPU
        cache_sz = 256 if augment else img_size
        self.images = [cv2.resize(im, (cache_sz, cache_sz), interpolation=cv2.INTER_AREA) for im in images]
        self.masks = [cv2.resize(mk, (cache_sz, cache_sz), interpolation=cv2.INTER_NEAREST) for mk in masks]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        msk = self.masks[idx]

        if self.augment:
            h, w = img.shape[:2]
            # Random scale-crop moderado (0.78..1.0)
            if np.random.rand() < 0.65:
                scale = float(np.random.uniform(0.78, 1.0))
                ch, cw = int(h * scale), int(w * scale)
                y0 = int(np.random.randint(0, max(1, h - ch + 1)))
                x0 = int(np.random.randint(0, max(1, w - cw + 1)))
                img = img[y0:y0 + ch, x0:x0 + cw]
                msk = msk[y0:y0 + ch, x0:x0 + cw]
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            msk = cv2.resize(msk, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
            if np.random.rand() < 0.4:
                img = np.ascontiguousarray(img[::-1, :])
                msk = np.ascontiguousarray(msk[::-1, :])
            if np.random.rand() < 0.4:
                k = int(np.random.choice([1, 2, 3]))
                img = np.ascontiguousarray(np.rot90(img, k))
                msk = np.ascontiguousarray(np.rot90(msk, k))
            # Jitter leve de brilho/contraste (preserva cor relativa entre Verde/Cana/Cereja)
            if np.random.rand() < 0.35:
                alpha = float(np.random.uniform(0.88, 1.12))
                beta = float(np.random.uniform(-10, 10))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        else:
            if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
                msk = cv2.resize(msk, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(msk.astype(np.int64))


def _build_refined_model(arch: str, num_classes: int = 6) -> Tuple[nn.Module, List[nn.Parameter], List[nn.Parameter]]:
    """Constrói arquitetura e retorna (modelo, params_encoder_descongelado, params_decoder)."""
    if arch == "UNet_MobileNetV2_224":
        model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights="imagenet", in_channels=3, classes=num_classes)
        for p in model.encoder.parameters():
            p.requires_grad = False
        enc_unfrozen: List[nn.Parameter] = []
        for blk in list(model.encoder.features.children())[-5:]:
            for p in blk.parameters():
                p.requires_grad = True
                enc_unfrozen.append(p)
    elif arch == "FPN_ResNet18_224":
        model = smp.FPN(encoder_name="resnet18", encoder_weights="imagenet", in_channels=3, classes=num_classes)
        for p in model.encoder.parameters():
            p.requires_grad = False
        enc_unfrozen = []
        for p in model.encoder.layer4.parameters():
            p.requires_grad = True
            enc_unfrozen.append(p)
    elif arch == "DeepLabV3Plus_ResNet18_224":
        model = smp.DeepLabV3Plus(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            encoder_output_stride=16,
        )
        for p in model.encoder.parameters():
            p.requires_grad = False
        enc_unfrozen = []
        for p in model.encoder.layer4.parameters():
            p.requires_grad = True
            enc_unfrozen.append(p)
    else:
        raise ValueError(f"Arquitetura desconhecida: {arch}")

    enc_ids = {id(p) for p in enc_unfrozen}
    dec_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    return model, enc_unfrozen, dec_params


def _compute_class_and_sample_weights(train_masks: List[np.ndarray], n_cls: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula pesos de classe suaves e pesos por imagem para oversampling de classes raras."""
    pix = np.zeros(n_cls, dtype=np.float64)
    for m in train_masks:
        for c in range(n_cls):
            pix[c] += float((m == c).sum())
    frac = pix / max(1.0, pix.sum())
    # Peso suavizado: eleva classes raras (Verde/Cana) sem destruir precisão
    raw_w = np.power(1.0 / (frac + 0.015), 0.38)
    raw_w = raw_w / raw_w.mean()
    cls_weights = np.clip(raw_w, 0.35, 2.2).astype(np.float32)

    # Peso por amostra para WeightedRandomSampler
    img_weights = []
    for m in train_masks:
        present = set(np.unique(m).tolist())
        w = 1.0
        if 1 in present or 2 in present:  # Verde ou Cana (raríssimas: ~11% das imagens)
            w = 3.2
        elif 4 in present:  # Passa
            w = 1.8
        elif 3 in present:  # Cereja
            w = 1.4
        img_weights.append(w)
    return cls_weights, np.array(img_weights, dtype=np.float64)


@torch.no_grad()
def _predict_probs(model: nn.Module, dl: DataLoader, device: torch.device, tta: bool = False) -> Tuple[np.ndarray, List[np.ndarray], float]:
    """Retorna array de probabilidades (N, C, H, W), GTs e latência média (ms/img)."""
    model.eval()
    probs_all: List[np.ndarray] = []
    gts_all: List[np.ndarray] = []
    t0 = time.perf_counter()
    n_imgs = 0
    for xb, yb in dl:
        xb_d = xb.to(device)
        out = F.softmax(model(xb_d), dim=1)
        if tta:
            out_h = torch.flip(F.softmax(model(torch.flip(xb_d, dims=[3])), dim=1), dims=[3])
            out_v = torch.flip(F.softmax(model(torch.flip(xb_d, dims=[2])), dim=1), dims=[2])
            out = (out + out_h + out_v) / 3.0
        probs_all.append(out.cpu().numpy().astype(np.float32))
        gts_all.extend(list(yb.numpy().astype(np.uint8)))
        n_imgs += len(xb)
    ms_per_img = ((time.perf_counter() - t0) / max(1, n_imgs)) * 1000.0
    return np.concatenate(probs_all, axis=0), gts_all, ms_per_img


def train_one_cherry_model(
    arch: str,
    ds_tr: CherrySegDataset224,
    dl_va: DataLoader,
    dl_te: DataLoader,
    cls_weights: np.ndarray,
    img_weights: np.ndarray,
    class_names: List[str],
    epochs: int = 8,
    samples_per_epoch: int = 304,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Treina modelo de segmentação 224x224 com encoder parcialmente descongelado e TTA."""
    _set_seed(SEED + abs(hash(arch)) % 97)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, enc_params, dec_params = _build_refined_model(arch, num_classes=len(class_names))
    model = model.to(device)

    w_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=w_tensor, label_smoothing=0.02)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 3.5e-4, "weight_decay": 1e-4},
            {"params": dec_params, "lr": 1.8e-3, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_miou = -1.0
    best_state = None
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        gen = torch.Generator().manual_seed(SEED + ep * 17)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(img_weights, dtype=torch.double),
            num_samples=samples_per_epoch,
            replacement=True,
            generator=gen,
        )
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)

        model.train()
        # Mantém BatchNorm das camadas congeladas em eval() para estabilidade
        for m in model.encoder.modules():
            if isinstance(m, nn.BatchNorm2d):
                any_grad = any(p.requires_grad for p in m.parameters())
                if not any_grad:
                    m.eval()

        tr_loss = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = 0.45 * ce_loss(out, yb) + 0.55 * dice_loss(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        # Validação rápida (sem TTA durante treino)
        va_probs, va_gt, _ = _predict_probs(model, dl_va, device, tta=False)
        va_preds = [p.argmax(axis=0).astype(np.uint8) for p in va_probs]
        vm = compute_multiclass_seg_metrics(va_gt, va_preds, class_names)
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_seen), 4),
            "val_mIoU": vm["mIoU"],
            "val_mIoU_fg": vm["mIoU_fg_classes"],
            "val_dice": vm["macro_Dice"],
        })
        print(
            f"  [{arch}] ep {ep:02d}/{epochs} loss={tr_loss/max(1,n_seen):.4f} "
            f"val_mIoU={vm['mIoU']*100:.2f}% (FG={vm['mIoU_fg_classes']*100:.2f}%) "
            f"Cana={vm['per_class_iou'].get('Cana', 0)*100:.1f}% Verde={vm['per_class_iou'].get('Verde', 0)*100:.1f}% "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if vm["mIoU"] >= best_val_miou:
            best_val_miou = vm["mIoU"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Salva checkpoint para Sessão 9 (ONNX)
    ckpt_path = SEG_WEIGHTS_DIR / f"{arch.lower()}.pt"
    torch.save({"arch": arch, "img_size": 224, "num_classes": len(class_names), "state_dict": best_state}, ckpt_path)

    # Avaliação single-view (mede latência real 1x) e TTA 3-vistas (val e test)
    te_probs_1x, te_gt, infer_ms_1x = _predict_probs(model, dl_te, device, tta=False)
    te_preds_1x = [p.argmax(axis=0).astype(np.uint8) for p in te_probs_1x]
    m_1x = compute_multiclass_seg_metrics(te_gt, te_preds_1x, class_names)

    va_probs_tta, va_gt_tta, _ = _predict_probs(model, dl_va, device, tta=True)
    te_probs_tta, _, infer_ms_tta = _predict_probs(model, dl_te, device, tta=True)
    te_preds_tta = [p.argmax(axis=0).astype(np.uint8) for p in te_probs_tta]
    m_tta = compute_multiclass_seg_metrics(te_gt, te_preds_tta, class_names)

    m_tta.update({
        "single_view_mIoU": m_1x["mIoU"],
        "single_view_mIoU_fg": m_1x["mIoU_fg_classes"],
        "best_val_mIoU": round(best_val_miou, 4),
        "train_time_s": round(train_time_s, 2),
        "infer_ms_per_img": round(infer_ms_1x, 2),
        "infer_ms_tta3": round(infer_ms_tta, 2),
        "img_size": 224,
        "epochs": epochs,
        "samples_per_epoch": samples_per_epoch,
        "checkpoint": str(ckpt_path.relative_to(DATA_DIR.parent)),
        "history": history,
    })
    print(
        f"  ==> [{arch} TESTE] 1x mIoU={m_1x['mIoU']*100:.2f}% | TTA3 mIoU={m_tta['mIoU']*100:.2f}% "
        f"| FG-mIoU={m_tta['mIoU_fg_classes']*100:.2f}% | BinDice={m_tta['binary_fg_metrics']['dice_fg']*100:.2f}% "
        f"| infer={infer_ms_1x:.1f}ms | per_cls={m_tta['per_class_iou']}",
        flush=True,
    )
    return {
        "metrics": m_tta,
        "va_probs": va_probs_tta,
        "va_gt": va_gt_tta,
        "te_probs": te_probs_tta,
        "te_gt": te_gt,
        "te_preds": te_preds_tta,
    }


def _plot_cherry_refined_summary(
    baseline_models: Dict[str, Any],
    refined_models: Dict[str, Any],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Gera fig10b_segmentacao_cerejas_224_deeplab.png com 3 painéis completos."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=240)

    # Painel A: Baseline 160px vs. Refinado 224px (mIoU 6-cls, mIoU FG 5-cls, Dice Binário)
    ax = axes[0]
    entries = [
        ("U-Net\n160px (Base)", baseline_models["UNet_MobileNetV2"]),
        ("FPN\n160px (Base)", baseline_models["FPN_ResNet18"]),
        ("U-Net\n224px (S6)", refined_models["UNet_MobileNetV2_224"]),
        ("FPN\n224px (S6)", refined_models["FPN_ResNet18_224"]),
        ("DeepLabV3+\n224px (S6)", refined_models["DeepLabV3Plus_ResNet18_224"]),
        ("Ensemble\n224px (S6)", refined_models["Ensemble_Seg_224"]),
    ]
    labels_a = [e[0] for e in entries]
    v_miou = [e[1]["mIoU"] * 100 for e in entries]
    v_fg = [e[1]["mIoU_fg_classes"] * 100 for e in entries]
    v_bin = [e[1]["binary_fg_metrics"]["dice_fg"] * 100 for e in entries]

    x = np.arange(len(entries))
    w = 0.26
    b1 = ax.bar(x - w, v_miou, w, label="mIoU 6 Classes (%)", color=COFFEE_PALETTE["espresso"])
    b2 = ax.bar(x, v_fg, w, label="mIoU 5 Frutos FG (%)", color=COFFEE_PALETTE["cherry"])
    b3 = ax.bar(x + w, v_bin, w, label="Dice Binário Fruto (%)", color=COFFEE_PALETTE["caramel"])
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.axvline(1.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax.text(0.5, 102, "Baseline 160px\n(congelado)", ha="center", fontsize=8.0, color="#64748B", fontweight="bold")
    ax.text(3.5, 102, "Sessão 6: 224px + Encoder Parcial + Pesos + TTA", ha="center", fontsize=8.0, color=COFFEE_PALETTE["leaf"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Desempenho no Teste Oficial (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("A) Evolução Global: 160px vs. 224px", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax.grid(axis="y", alpha=0.5)

    # Painel B: IoU por Classe de Maturação (Base vs. Melhores 224px)
    ax2 = axes[1]
    fg_classes = class_names[1:]  # Verde, Cana, Cereja, Passa, Seco
    xc = np.arange(len(fg_classes))
    wc = 0.20
    series = [
        ("U-Net 160px (Base)", baseline_models["UNet_MobileNetV2"]["per_class_iou"], "#94A3B8"),
        ("FPN 160px (Base)", baseline_models["FPN_ResNet18"]["per_class_iou"], "#CBD5E1"),
        ("DeepLabV3+ 224px", refined_models["DeepLabV3Plus_ResNet18_224"]["per_class_iou"], COFFEE_PALETTE["leaf"]),
        ("Ensemble 224px", refined_models["Ensemble_Seg_224"]["per_class_iou"], COFFEE_PALETTE["cherry"]),
    ]
    for i, (slbl, pmap, col) in enumerate(series):
        vals = [pmap.get(c, 0.0) * 100 for c in fg_classes]
        bars = ax2.bar(xc + (i - 1.5) * wc, vals, wc, label=slbl, color=col, edgecolor="white", linewidth=0.5)
        if i == 3:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=7.3, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax2.set_xticks(xc)
    ax2.set_xticklabels(fg_classes, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("IoU por Classe no Teste (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B) Resgate das Classes Raras (Verde & Cana)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6)
    ax2.grid(axis="y", alpha=0.5)

    # Painel C: Curvas de Validação (mIoU por época)
    ax3 = axes[2]
    curve_specs = [
        ("UNet_MobileNetV2_224", "U-Net (MobileNetV2) 224px", COFFEE_PALETTE["caramel"], "o"),
        ("FPN_ResNet18_224", "FPN (ResNet18) 224px", COFFEE_PALETTE["roast"], "s"),
        ("DeepLabV3Plus_ResNet18_224", "DeepLabV3+ (ResNet18) 224px", COFFEE_PALETTE["leaf"], "^"),
    ]
    for mk, lbl, col, mk_sym in curve_specs:
        hist = refined_models[mk]["history"]
        eps = [h["epoch"] for h in hist]
        vals = [h["val_mIoU"] * 100 for h in hist]
        ax3.plot(eps, vals, marker=mk_sym, linewidth=2.2, markersize=5.5, color=col, label=lbl)
    ax3.axhline(baseline_models["FPN_ResNet18"]["mIoU"] * 100, color="#94A3B8", linestyle="--", linewidth=1.4, label=f"Melhor Baseline 160px ({baseline_models['FPN_ResNet18']['mIoU']*100:.1f}%)")
    ax3.set_xlabel("Época (amostragem balanceada)", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("val mIoU 6 Classes (%)", fontsize=9.5, fontweight="bold")
    ax3.set_title("C) Convergência em Validação (224px)", fontsize=10.8, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=7.7)
    ax3.grid(True, alpha=0.5)

    fig.suptitle("Sessão 6 — Segmentação Avançada de Maturação de Cerejas (6 Classes, 224×224)", fontsize=13.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _render_cherry_visual_showcase_v2(
    test_imgs: List[np.ndarray],
    test_masks: List[np.ndarray],
    pdi_preds: List[np.ndarray],
    unet_preds: List[np.ndarray],
    dlv3_preds: List[np.ndarray],
    ens_preds: List[np.ndarray],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Atualiza fig10_segmentacao_cerejas_visuais.png com exemplos ricos em múltiplos estágios (incl. Verde/Cana)."""
    # Seleciona 4 imagens diversas com maior variedade de classes (priorizando presença de Verde/Cana/Cereja/Passa)
    def richness(m: np.ndarray) -> Tuple[int, float]:
        uniq = set(np.unique(m).tolist()) - {0}
        bonus = (2 if 1 in uniq else 0) + (2 if 2 in uniq else 0)
        return (len(uniq) + bonus, float((m > 0).mean()))

    ranked = sorted(range(len(test_masks)), key=lambda i: richness(test_masks[i]), reverse=True)
    idxs = ranked[:4]

    def colorize(img_rgb: np.ndarray, mask: np.ndarray, is_mc: bool) -> np.ndarray:
        im_r = cv2.resize(img_rgb, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
        out = im_r.copy()
        fg = mask > 0
        if is_mc:
            colored = CHERRY_CMAP[np.clip(mask, 0, len(CHERRY_CMAP) - 1)]
            out[fg] = (0.40 * im_r[fg] + 0.60 * colored[fg]).astype(np.uint8)
        else:
            overlay = np.zeros_like(im_r)
            overlay[:, :, 0] = 220
            overlay[:, :, 1] = 45
            overlay[:, :, 2] = 45
            out[fg] = (0.45 * im_r[fg] + 0.55 * overlay[fg]).astype(np.uint8)
        return out

    fig, axes = plt.subplots(len(idxs), 6, figsize=(17.5, 3.0 * len(idxs) + 0.7), dpi=210)
    headers = ["Original", "Máscara Real (GT)", "PdI Clássico (Bin.)", "U-Net 224px", "DeepLabV3+ 224px", "Ensemble 224px"]
    for r, idx in enumerate(idxs):
        im = test_imgs[idx]
        sz = unet_preds[idx].shape[0]
        gt = cv2.resize(test_masks[idx], (sz, sz), interpolation=cv2.INTER_NEAREST)
        pdi_r = cv2.resize(pdi_preds[idx], (sz, sz), interpolation=cv2.INTER_NEAREST)
        panels = [
            cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA),
            colorize(im, gt, True),
            colorize(im, pdi_r, False),
            colorize(im, unet_preds[idx], True),
            colorize(im, dlv3_preds[idx], True),
            colorize(im, ens_preds[idx], True),
        ]
        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel)
            if r == 0:
                axes[r, c].set_title(headers[c], fontsize=9.8, fontweight="bold")
            axes[r, c].axis("off")

    patches = [
        mpatches.Patch(color=CHERRY_CMAP[i] / 255.0, label=class_names[i])
        for i in range(1, len(class_names))
    ]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Segmentação Semântica Real (224×224): Maturação de Cerejas de Café (6 Classes)", fontsize=13.0, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0.04, 1, 0.965])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_session6() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 74)
    print("SESSÃO 6: SEGMENTAÇÃO AVANÇADA DE CEREJAS (6 CLASSES, 224x224)")
    print("=" * 74, flush=True)

    bundle = load_segmentation_dataset("cherry_maturity_seg")
    tr_i, tr_m = bundle["train"]
    va_i, va_m = bundle["val"]
    te_i, te_m = bundle["test"]
    class_names = bundle["class_names"]

    cls_weights, img_weights = _compute_class_and_sample_weights(tr_m, len(class_names))
    print(f"Pesos de classe suaves: {dict(zip(class_names, [round(float(x), 3) for x in cls_weights]))}", flush=True)

    ds_tr = CherrySegDataset224(tr_i, tr_m, img_size=224, augment=True)
    ds_va = CherrySegDataset224(va_i, va_m, img_size=224, augment=False)
    ds_te = CherrySegDataset224(te_i, te_m, img_size=224, augment=False)
    dl_va = DataLoader(ds_va, batch_size=16, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=16, shuffle=False, num_workers=0)

    # PdI clássico em 224px apenas para painel visual e referência pareada
    pdi_preds = [segment_cherry_pdi_binary(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)) for im in te_i]
    pdi_gts = [(cv2.resize(mk, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) for mk in te_m]
    pdi_m_224 = compute_binary_seg_metrics(pdi_gts, pdi_preds)

    # Treina as 3 arquiteturas (8 épocas x 288 amostras balanceadas/época -> ~9 min total)
    res_unet = train_one_cherry_model("UNet_MobileNetV2_224", ds_tr, dl_va, dl_te, cls_weights, img_weights, class_names, epochs=8, samples_per_epoch=288)
    res_fpn = train_one_cherry_model("FPN_ResNet18_224", ds_tr, dl_va, dl_te, cls_weights, img_weights, class_names, epochs=8, samples_per_epoch=288)
    res_dlv3 = train_one_cherry_model("DeepLabV3Plus_ResNet18_224", ds_tr, dl_va, dl_te, cls_weights, img_weights, class_names, epochs=8, samples_per_epoch=288)

    # Ensemble Soft-Voting calibrado estritamente na validação (zero vazamento do teste)
    va_gt = res_unet["va_gt"]
    te_gt = res_unet["te_gt"]
    best_w = (0.34, 0.33, 0.33)
    best_ens_va = -1.0
    for wu in (0.15, 0.25, 0.34, 0.45, 0.55):
        for wf in (0.15, 0.25, 0.33, 0.45):
            wd = round(1.0 - wu - wf, 2)
            if wd < 0.10 or wd > 0.70:
                continue
            p_va = wu * res_unet["va_probs"] + wf * res_fpn["va_probs"] + wd * res_dlv3["va_probs"]
            preds_va = [p.argmax(axis=0).astype(np.uint8) for p in p_va]
            m_va = compute_multiclass_seg_metrics(va_gt, preds_va, class_names)
            if m_va["mIoU"] > best_ens_va:
                best_ens_va = m_va["mIoU"]
                best_w = (wu, wf, wd)

    wu, wf, wd = best_w
    ens_te_probs = wu * res_unet["te_probs"] + wf * res_fpn["te_probs"] + wd * res_dlv3["te_probs"]
    ens_te_preds = [p.argmax(axis=0).astype(np.uint8) for p in ens_te_probs]
    ens_metrics = compute_multiclass_seg_metrics(te_gt, ens_te_preds, class_names)
    ens_metrics.update({
        "weights_val": {"UNet_MobileNetV2_224": wu, "FPN_ResNet18_224": wf, "DeepLabV3Plus_ResNet18_224": wd},
        "best_val_mIoU": round(best_ens_va, 4),
        "infer_ms_per_img": round(
            res_unet["metrics"]["infer_ms_per_img"] + res_fpn["metrics"]["infer_ms_per_img"] + res_dlv3["metrics"]["infer_ms_per_img"],
            2,
        ),
        "img_size": 224,
    })
    print(
        f"  ==> [Ensemble_Seg_224 TESTE] weights={best_w} val_mIoU={best_ens_va*100:.2f}% "
        f"| TEST mIoU={ens_metrics['mIoU']*100:.2f}% | FG-mIoU={ens_metrics['mIoU_fg_classes']*100:.2f}% "
        f"| BinDice={ens_metrics['binary_fg_metrics']['dice_fg']*100:.2f}% | per_cls={ens_metrics['per_class_iou']}",
        flush=True,
    )

    # Carrega baseline para comparação pareada
    base_seg = json.loads((RESULTS_DIR / "segmentation_results.json").read_text(encoding="utf-8"))
    base_ch = base_seg["datasets"]["cherry_maturity_seg"]["models"]

    refined_models = {
        "PdI_Classic_224": pdi_m_224,
        "UNet_MobileNetV2_224": res_unet["metrics"],
        "FPN_ResNet18_224": res_fpn["metrics"],
        "DeepLabV3Plus_ResNet18_224": res_dlv3["metrics"],
        "Ensemble_Seg_224": ens_metrics,
    }

    # Salva ou mescla em results/segmentation_refined.json
    out_json = RESULTS_DIR / "segmentation_refined.json"
    payload = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    payload["cherry_maturity_seg"] = {
        "hf_id": bundle["hf_id"],
        "short_title": bundle["short_title"],
        "class_names": class_names,
        "n_train": len(tr_i),
        "n_val": len(va_i),
        "n_test": len(te_i),
        "img_size_baseline": 160,
        "img_size_refined": 224,
        "class_weights": {c: round(float(w), 3) for c, w in zip(class_names, cls_weights)},
        "baseline_160px": {
            "PdI_Classic": base_ch["PdI_Classic"],
            "UNet_MobileNetV2": {k: v for k, v in base_ch["UNet_MobileNetV2"].items() if k != "history"},
            "FPN_ResNet18": {k: v for k, v in base_ch["FPN_ResNet18"].items() if k != "history"},
        },
        "refined_224px": refined_models,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gera figuras
    _plot_cherry_refined_summary(base_ch, refined_models, class_names, FIGURES_DIR / "fig10b_segmentacao_cerejas_224_deeplab.png")
    _render_cherry_visual_showcase_v2(
        te_i, te_m, pdi_preds, res_unet["te_preds"], res_dlv3["te_preds"], ens_te_preds,
        class_names, FIGURES_DIR / "fig10_segmentacao_cerejas_visuais.png",
    )

    print(f"\n>>> Sessão 6 concluída em {(time.perf_counter() - t_start)/60.0:.2f} min! JSON salvo em {out_json}", flush=True)
    return payload


if __name__ == "__main__":
    run_session6()
