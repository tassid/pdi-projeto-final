"""Sessão 5 de Refinamento Contínuo (5h): Interpretabilidade Visual (Grad-CAM & Grad-CAM++)
+ Auditoria de Fidelidade (Deletion/Insertion AUC, Foco na Folha/Lesão, In-Domain vs. Zero-Shot)
+ Importância de Atributos de PdI (Permutation Importance, Group Importance e Ablação LOFO).

Objetivo científico:
1. Abrir a "caixa-preta" das redes convolucionais (ResNet18-192 e EfficientNet-B0-192) em toda
   a cadeia do café: folhas (Doenças 5-cls, RoCoLe campo, Zero-Shot JMuBEN), cerejas
   (maturação 5-cls, treinando checkpoints 192px dedicados) e grãos (qualidade/peneira 9-cls).
2. Validar quantitativamente os mapas de ativação via:
   - Curvas de Fidelidade por Perturbação (Deletion AUC ↓ e Insertion AUC ↑) comparando
     Grad-CAM, Grad-CAM++ e máscara aleatória;
   - Auditoria Espacial guiada por PdI: fração de atenção sobre a folha/fruto (% Foreground),
     enriquecimento sobre o objeto vs. área e enriquecimento específico em pixels de lesão;
   - Conexão direta com a Sessão 4: comparar visual e quantitativamente onde ResNet18-192 vs.
     EfficientNet-B0-192 concentram atenção no domínio original vs. Zero-Shot (JMuBEN).
3. Explicar o PdI clássico (118 atributos nomeados em 5 famílias: RGB, HSV, CIELAB, Textura
   LBP+Bordas e Índices Agronômicos) nos 5 estágios da cadeia produtiva:
   - Permutation Importance individual (PdI-SVM e PdI-RF, correlação de Spearman entre modelos);
   - Ranking consolidado Top-20 e Top-10 por estágio;
   - Group Permutation Importance, Ablação Leave-One-Family-Out (LOFO) e Poder Isolado por Família.
4. Salvar `results/interpretability_results.json` e gerar duas figuras de alta resolução:
   - `results/figures/fig13_gradcam_e_importancia_pdi.png`
   - `results/figures/fig13b_gradcam_fidelidade_e_arquiteturas.png`
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision import transforms

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.data_loader import load_classification_dataset
from src.exp_session3_classification_192 import (
    CoffeeRefinedDataset,
    WEIGHTS_DIR,
    build_refined_backbone,
    compute_metrics,
    make_transforms_192,
    predict_probs_cnn,
    set_seed,
)
from src.pdi_features import (
    extract_pdi_features,
    get_pdi_feature_groups,
    get_pdi_feature_names,
    segment_cherry_pdi_binary,
    segment_leaf_lesion_pdi,
)

NUM_CPU_THREADS = os.cpu_count() or 8
torch.set_num_threads(NUM_CPU_THREADS)

BRT = timezone(timedelta(hours=-3))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

FAMILY_COLORS = {
    "Cor CIELAB": "#B67332",
    "Cor HSV": "#D97706",
    "Índices Agronômicos": "#2E7D32",
    "Textura (LBP+Bordas)": "#334155",
    "Cor RGB": "#B91C1C",
}

PRETTY_FEATURE_LABELS = {
    "LAB_a_mean": "CIELAB a* (média verde↔verm.)",
    "LAB_b_mean": "CIELAB b* (média azul↔amar.)",
    "LAB_L_mean": "CIELAB L* (luminosidade média)",
    "LAB_a_std": "CIELAB a* (desvio padrão)",
    "LAB_b_std": "CIELAB b* (desvio padrão)",
    "LAB_L_std": "CIELAB L* (desvio padrão)",
    "Agro_yellow_orange_ratio": "Agro: Razão Amarelo/Laranja",
    "Agro_green_ratio": "Agro: Razão Verde Foliar",
    "Agro_red_cherry_ratio": "Agro: Razão Vermelho Cereja",
    "Agro_dark_ratio": "Agro: Razão Pixels Escuros",
    "Sobel_mag_mean": "Textura: Gradiente Sobel (média)",
    "Sobel_mag_std": "Textura: Gradiente Sobel (std)",
    "Laplacian_abs_mean": "Textura: Laplaciano |Δ| (média)",
    "Laplacian_var": "Textura: Variância Laplaciano",
}


def pretty_feature_name(raw: str) -> str:
    if raw in PRETTY_FEATURE_LABELS:
        return PRETTY_FEATURE_LABELS[raw]
    if raw.startswith("Agro_"):
        return raw.replace("Agro_", "Agro: ").replace("_", " ")
    if raw.startswith("LAB_"):
        return raw.replace("LAB_", "CIELAB ").replace("_b", " bin ")
    if raw.startswith("HSV_"):
        return raw.replace("HSV_", "HSV ").replace("_b", " bin ")
    if raw.startswith("LBP_"):
        return raw.replace("LBP_b", "LBP Textura bin ")
    if raw.startswith("RGB_"):
        return raw.replace("_", " ")
    return raw


def _disable_inplace(module: nn.Module) -> None:
    """Desativa ativações inplace para garantir backward hooks limpos no Grad-CAM."""
    for m in module.modules():
        if hasattr(m, "inplace") and isinstance(m.inplace, bool) and m.inplace:
            m.inplace = False


def get_eval_transform(img_size: int = 192) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_or_train_192_model(
    dataset_key: str,
    arch: str,
    ds_bundle: Optional[Dict[str, Any]] = None,
    epochs: int = 8,
    fast_tail: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Carrega checkpoint 192px salvo ou treina e persiste (ex.: cherry_ripening)."""
    ckpt_path = WEIGHTS_DIR / f"{dataset_key}_{arch}.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        class_names = ckpt["class_names"]
        model, _ = build_refined_backbone(arch, len(class_names), fast_tail=False)
        model.load_state_dict(ckpt["state_dict"])
        _disable_inplace(model)
        model.eval()
        meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        meta["loaded_from_cache"] = True
        return model, meta

    if ds_bundle is None:
        raise RuntimeError(f"Checkpoint ausente ({ckpt_path}) e ds_bundle não fornecido.")

    print(f"  [Treino 192px] {dataset_key} | {arch} | {epochs} épocas | fast_tail={fast_tail}", flush=True)
    t0 = time.perf_counter()
    set_seed(SEED)
    device = torch.device("cpu")
    img_size = 192
    tr_imgs, tr_y = ds_bundle["train"]
    va_imgs, va_y = ds_bundle["val"]
    te_imgs, te_y = ds_bundle["test"]
    class_names = ds_bundle["class_names"]

    train_tf, eval_tf = make_transforms_192(dataset_key, img_size=img_size)
    ds_tr = CoffeeRefinedDataset(tr_imgs, tr_y, transform=train_tf)
    ds_va = CoffeeRefinedDataset(va_imgs, va_y, transform=eval_tf)
    ds_te = CoffeeRefinedDataset(te_imgs, te_y, transform=eval_tf)

    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=32, shuffle=False, num_workers=0)

    model, param_groups = build_refined_backbone(arch, len(class_names), fast_tail=fast_tail)
    model = model.to(device)

    counts = np.maximum(np.bincount(tr_y, minlength=len(class_names)).astype(np.float32), 1.0)
    weights = np.clip(counts.sum() / (len(class_names) * counts), 0.45, 2.8)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=2e-4)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.5
        progress = ep_idx / max(1, epochs - 1)
        return float(0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
        va_probs, _ = predict_probs_cnn(model, dl_va, device, use_tta=False)
        va_f1 = float(f1_score(va_y, va_probs.argmax(axis=1), average="macro", zero_division=0))
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te_probs, infer_ms = predict_probs_cnn(model, dl_te, device, use_tta=False)
    te_metrics = compute_metrics(te_y, te_probs.argmax(axis=1), class_names)
    elapsed_s = time.perf_counter() - t0
    print(
        f"    -> Concluído em {elapsed_s:.1f}s | best_ep={best_epoch} | "
        f"val_f1={best_val_f1*100:.1f}% | test_f1={te_metrics['f1_macro']*100:.1f}%",
        flush=True,
    )

    ckpt_payload = {
        "arch": arch,
        "dataset_key": dataset_key,
        "img_size": img_size,
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_val_f1, 4),
        "test_f1_macro": te_metrics["f1_macro"],
        "test_accuracy": te_metrics["accuracy"],
        "infer_ms": round(infer_ms, 2),
        "train_seconds": round(elapsed_s, 1),
        "state_dict": model.state_dict(),
    }
    torch.save(ckpt_payload, ckpt_path)
    _disable_inplace(model)
    model.eval()
    meta = {k: v for k, v in ckpt_payload.items() if k != "state_dict"}
    meta["loaded_from_cache"] = False
    return model, meta


# ---------------------------------------------------------------------------
# GRAD-CAM & GRAD-CAM++ (PyTorch puro, zero dependências extras)
# ---------------------------------------------------------------------------

class GradCAMExtractor:
    """Extrai mapas Grad-CAM e Grad-CAM++ da última camada convolucional."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model
        self.arch = arch
        _disable_inplace(self.model)
        self.model.eval()
        # Habilita gradientes no backbone para que backward propague até a camada alvo
        for p in self.model.parameters():
            p.requires_grad_(True)

        if arch.startswith("resnet"):
            self.target_layer = self.model.layer4[-1]
        elif arch.startswith("efficientnet"):
            self.target_layer = self.model.features[-1]
        else:
            raise ValueError(f"Arquitetura não suportada para Grad-CAM: {arch}")

        self._acts: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None
        self._handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, output: torch.Tensor) -> None:
        self._acts = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._grads = grad

    def remove(self) -> None:
        self._handle.remove()

    def compute(
        self,
        x_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        out_size: int = 192,
    ) -> Dict[str, Any]:
        """Computa Grad-CAM e Grad-CAM++ para um tensor [1, 3, H, W]."""
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            self._acts = None
            self._grads = None

            logits = self.model(x_tensor)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
            pred_cls = int(np.argmax(probs))
            cls_idx = pred_cls if target_class is None else int(target_class)

            score = logits[0, cls_idx]
            score.backward(retain_graph=False)

        acts = self._acts.detach()[0]   # [C, h, w]
        grads = self._grads.detach()[0] # [C, h, w]

        # 1. Grad-CAM padrão (Selvaraju et al., ICCV 2017)
        weights_gc = grads.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        cam_gc = F.relu((weights_gc * acts).sum(dim=0))

        # 2. Grad-CAM++ (Chattopadhay et al., WACV 2018)
        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = acts.sum(dim=(1, 2), keepdim=True)
        denom = 2.0 * grads_sq + sum_acts * grads_cu + 1e-7
        alpha = grads_sq / denom
        alpha = torch.where(grads != 0, alpha, torch.zeros_like(alpha))
        weights_pp = (alpha * F.relu(grads)).sum(dim=(1, 2), keepdim=True)
        cam_pp = F.relu((weights_pp * acts).sum(dim=0))

        def _upsample_norm(cam_2d: torch.Tensor) -> np.ndarray:
            arr = cam_2d.cpu().numpy().astype(np.float32)
            up = cv2.resize(arr, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
            up = np.maximum(up, 0.0)
            mx = float(up.max())
            mn = float(up.min())
            if mx - mn > 1e-7:
                up = (up - mn) / (mx - mn)
            else:
                up = np.zeros((out_size, out_size), dtype=np.float32)
            return up

        return {
            "pred_class": pred_cls,
            "target_class": cls_idx,
            "pred_prob": float(probs[pred_cls]),
            "target_prob": float(probs[cls_idx]),
            "probs": probs,
            "gradcam": _upsample_norm(cam_gc),
            "gradcam_pp": _upsample_norm(cam_pp),
        }


def overlay_heatmap(rgb_192: np.ndarray, heatmap: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Sobrepõe mapa Grad-CAM (colormap Turbo/Jet) sobre imagem RGB 192x192."""
    hm_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(rgb_192, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blend


def extract_object_and_lesion_masks(rgb_192: np.ndarray, domain_kind: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extrai máscara de objeto (folha/cereja/grão) e máscara de lesão via PdI clássico."""
    if domain_kind == "leaf":
        hsv = cv2.cvtColor(rgb_192, cv2.COLOR_RGB2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        fg = ((s > 28) & (v > 25) & (v < 248)).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
        lesion = segment_leaf_lesion_pdi(rgb_192)
        return fg, lesion

    if domain_kind == "cherry":
        fg = segment_cherry_pdi_binary(rgb_192)
        return fg, None

    # Grãos (fundo geralmente claro ou escuro uniforme -> Otsu na saturação/luminância invertida)
    gray = cv2.cvtColor(rgb_192, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb_192, cv2.COLOR_RGB2HSV)
    # Decide se o fundo das bordas é claro ou escuro
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.median(border)) > 140.0:
        _, fg = cv2.threshold(255 - gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        fg = ((gray > 35) | (hsv[:, :, 1] > 35)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    return fg, None


def evaluate_faithfulness_and_localization(
    model: nn.Module,
    arch: str,
    imgs: List[np.ndarray],
    labels: np.ndarray,
    class_names: List[str],
    domain_kind: str,
    healthy_class_names: Tuple[str, ...] = ("Healthy", "healthy"),
    max_eval: int = 60,
    n_steps: int = 11,
    class_remap_target_to_model: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Avalia Deletion AUC, Insertion AUC, Drop@20% e auditoria espacial (Folha/Lesão)."""
    rng = np.random.default_rng(SEED)
    eval_tf = get_eval_transform(192)

    # Amostragem estratificada determinística das imagens de teste
    uniq = np.unique(labels)
    per_cls = max(1, max_eval // max(1, len(uniq)))
    sel_indices: List[int] = []
    for c in uniq:
        c_idx = np.where(labels == c)[0]
        take = min(per_cls, len(c_idx))
        sel_indices.extend(c_idx[:take].tolist())
    if len(sel_indices) < min(max_eval, len(imgs)):
        rest = [i for i in range(len(imgs)) if i not in set(sel_indices)]
        sel_indices.extend(rest[: max_eval - len(sel_indices)])
    sel_indices = sel_indices[:max_eval]

    extractor = GradCAMExtractor(model, arch)
    fracs = np.linspace(0.0, 1.0, n_steps)

    curves: Dict[str, Dict[str, List[np.ndarray]]] = {
        "gradcam": {"del": [], "ins": []},
        "gradcam_pp": {"del": [], "ins": []},
        "random": {"del": [], "ins": []},
    }
    fg_shares: List[float] = []
    fg_areas: List[float] = []
    fg_enrichments: List[float] = []
    lesion_enrichments: List[float] = []
    lesion_shares: List[float] = []
    correct_flags: List[int] = []
    per_sample_records: List[Dict[str, Any]] = []

    for idx in sel_indices:
        rgb_192 = cv2.resize(imgs[idx], (192, 192), interpolation=cv2.INTER_AREA)
        x = eval_tf(rgb_192).unsqueeze(0)
        res = extractor.compute(x, target_class=None, out_size=192)
        pred_c = res["pred_class"]
        true_c = int(labels[idx])
        expected_model_c = (
            class_remap_target_to_model.get(true_c, true_c)
            if class_remap_target_to_model is not None
            else true_c
        )
        is_correct = int(pred_c == expected_model_c)
        correct_flags.append(is_correct)

        # Baseline desfocado (GaussianBlur forte) para perturbações Deletion/Insertion
        blurred_rgb = cv2.GaussianBlur(rgb_192, (31, 31), sigmaX=12.0)
        x_orig = x[0]                                # [3, 192, 192]
        x_blur = eval_tf(blurred_rgb)                # [3, 192, 192]

        rand_map = rng.random((192, 192), dtype=np.float32)
        rand_map = cv2.GaussianBlur(rand_map, (21, 21), sigmaX=6.0)

        maps_dict = {
            "gradcam": res["gradcam"],
            "gradcam_pp": res["gradcam_pp"],
            "random": rand_map,
        }

        # Monta mini-lote de todas as perturbações de uma vez (3 métodos × 2 direções × n_steps)
        batch_tensors: List[torch.Tensor] = []
        batch_keys: List[Tuple[str, str]] = []
        n_pix = 192 * 192
        for mname, hmap in maps_dict.items():
            order = np.argsort(hmap.ravel())[::-1]  # mais importante primeiro
            # Deletion: substitui top-k% por blurred
            for f in fracs:
                k = int(round(f * n_pix))
                mask = np.ones(n_pix, dtype=np.float32)
                if k > 0:
                    mask[order[:k]] = 0.0
                mask_t = torch.from_numpy(mask.reshape(1, 192, 192))
                batch_tensors.append(x_orig * mask_t + x_blur * (1.0 - mask_t))
                batch_keys.append((mname, "del"))
            # Insertion: revela top-k% a partir de blurred
            for f in fracs:
                k = int(round(f * n_pix))
                mask = np.zeros(n_pix, dtype=np.float32)
                if k > 0:
                    mask[order[:k]] = 1.0
                mask_t = torch.from_numpy(mask.reshape(1, 192, 192))
                batch_tensors.append(x_orig * mask_t + x_blur * (1.0 - mask_t))
                batch_keys.append((mname, "ins"))

        # Inferência batched (sem gradientes)
        xb = torch.stack(batch_tensors, dim=0)
        with torch.no_grad():
            probs_b = F.softmax(model(xb), dim=1)[:, pred_c].cpu().numpy()

        pos = 0
        for mname in ("gradcam", "gradcam_pp", "random"):
            del_curve = probs_b[pos : pos + n_steps]
            pos += n_steps
            ins_curve = probs_b[pos : pos + n_steps]
            pos += n_steps
            curves[mname]["del"].append(del_curve)
            curves[mname]["ins"].append(ins_curve)

        # Auditoria espacial (Foreground & Lesion Focus) no mapa Grad-CAM
        hm = res["gradcam"]
        hm_sum = float(hm.sum()) + 1e-7
        fg_mask, lesion_mask = extract_object_and_lesion_masks(rgb_192, domain_kind)
        fg_area = float(fg_mask.mean())
        if fg_area >= 0.05:
            fg_share = float((hm * fg_mask).sum() / hm_sum)
            fg_shares.append(fg_share)
            fg_areas.append(fg_area)
            fg_enrichments.append(fg_share / (fg_area + 1e-6))
        else:
            fg_share = float("nan")

        true_name = class_names[true_c] if true_c < len(class_names) else str(true_c)
        les_enr = float("nan")
        if (
            domain_kind == "leaf"
            and lesion_mask is not None
            and true_name not in healthy_class_names
        ):
            les_pixels = lesion_mask > 0
            healthy_leaf_pixels = (fg_mask > 0) & (~les_pixels)
            if les_pixels.sum() >= 35 and healthy_leaf_pixels.sum() >= 100:
                mean_les = float(hm[les_pixels].mean())
                mean_hl = float(hm[healthy_leaf_pixels].mean()) + 1e-6
                les_enr = mean_les / mean_hl
                lesion_enrichments.append(les_enr)
                lesion_shares.append(float((hm * les_pixels).sum() / hm_sum))

        per_sample_records.append({
            "idx": int(idx),
            "true_c": true_c,
            "pred_c": pred_c,
            "pred_prob": res["pred_prob"],
            "correct": is_correct,
            "fg_share": None if np.isnan(fg_share) else round(fg_share, 4),
            "lesion_enrichment": None if np.isnan(les_enr) else round(les_enr, 4),
        })

    extractor.remove()

    # Agrega métricas finais
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    summary_curves: Dict[str, Any] = {}
    for mname in ("gradcam", "gradcam_pp", "random"):
        del_mean = np.mean(curves[mname]["del"], axis=0)
        ins_mean = np.mean(curves[mname]["ins"], axis=0)
        del_auc = float(_trapz(del_mean, fracs))
        ins_auc = float(_trapz(ins_mean, fracs))
        idx_20 = int(np.argmin(np.abs(fracs - 0.20)))
        drop_20 = float(del_mean[0] - del_mean[idx_20])
        gain_20 = float(ins_mean[idx_20] - ins_mean[0])
        summary_curves[mname] = {
            "deletion_auc": round(del_auc, 4),
            "insertion_auc": round(ins_auc, 4),
            "ins_minus_del_auc": round(ins_auc - del_auc, 4),
            "drop_at_20pct": round(drop_20, 4),
            "gain_at_20pct": round(gain_20, 4),
            "deletion_curve": [round(float(v), 4) for v in del_mean],
            "insertion_curve": [round(float(v), 4) for v in ins_mean],
        }

    return {
        "n_evaluated": len(sel_indices),
        "subset_accuracy": round(float(np.mean(correct_flags)), 4),
        "fracs": [round(float(f), 3) for f in fracs],
        "faithfulness": summary_curves,
        "spatial_audit": {
            "fg_attention_share_mean": round(float(np.mean(fg_shares)), 4) if fg_shares else None,
            "fg_area_share_mean": round(float(np.mean(fg_areas)), 4) if fg_areas else None,
            "fg_enrichment_mean": round(float(np.mean(fg_enrichments)), 4) if fg_enrichments else None,
            "lesion_enrichment_mean": round(float(np.mean(lesion_enrichments)), 4) if lesion_enrichments else None,
            "lesion_enrichment_median": round(float(np.median(lesion_enrichments)), 4) if lesion_enrichments else None,
            "lesion_attention_share_mean": round(float(np.mean(lesion_shares)), 4) if lesion_shares else None,
            "n_diseased_with_lesion_mask": len(lesion_enrichments),
        },
    }


def select_best_showcase_sample(
    model: nn.Module,
    arch: str,
    imgs: List[np.ndarray],
    labels: np.ndarray,
    target_class: int,
    domain_kind: str,
) -> Dict[str, Any]:
    """Seleciona uma imagem de teste bem classificada e visualmente nítida para o mosaico Grad-CAM."""
    eval_tf = get_eval_transform(192)
    extractor = GradCAMExtractor(model, arch)
    cand_idxs = np.where(labels == target_class)[0][:25]
    best = None
    best_score = -1e9
    for idx in cand_idxs:
        rgb_192 = cv2.resize(imgs[idx], (192, 192), interpolation=cv2.INTER_AREA)
        x = eval_tf(rgb_192).unsqueeze(0)
        res = extractor.compute(x, target_class=None, out_size=192)
        fg_mask, lesion_mask = extract_object_and_lesion_masks(rgb_192, domain_kind)
        fg_share = float((res["gradcam"] * fg_mask).sum() / (res["gradcam"].sum() + 1e-7))
        correct_bonus = 2.0 if res["pred_class"] == target_class else -1.0
        # Prefere imagem bem classificada, confiante e com boa fração de foco no objeto
        score = correct_bonus + res["pred_prob"] + 0.6 * fg_share
        if score > best_score:
            best_score = score
            best = {
                "idx": int(idx),
                "rgb_192": rgb_192,
                "gradcam": res["gradcam"],
                "gradcam_pp": res["gradcam_pp"],
                "pred_class": res["pred_class"],
                "pred_prob": res["pred_prob"],
                "true_class": int(target_class),
                "fg_share": fg_share,
                "fg_mask": fg_mask,
                "lesion_mask": lesion_mask,
            }
    extractor.remove()
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# INTERPRETABILIDADE DO PdI CLÁSSICO (118 ATRIBUTOS + 5 FAMÍLIAS)
# ---------------------------------------------------------------------------

def run_pdi_interpretability(
    datasets_map: Dict[str, Dict[str, Any]],
    n_repeats_feat: int = 18,
    n_repeats_group: int = 30,
) -> Dict[str, Any]:
    """Executa Permutation Importance (SVM & RF), Group Importance e Ablação LOFO em 5 bases."""
    feat_names = get_pdi_feature_names()
    feat_groups = get_pdi_feature_groups()
    assert len(feat_names) == 118, f"Esperado 118 nomes, obtido {len(feat_names)}"

    per_dataset: Dict[str, Any] = {}
    norm_imp_matrix: List[np.ndarray] = []

    for dkey, ds in datasets_map.items():
        t0 = time.perf_counter()
        print(f"  [PdI Importance] {dkey} ({ds['short_title']})...", flush=True)
        tr_imgs, tr_y = ds["train"]
        va_imgs, va_y = ds["val"]
        te_imgs, te_y = ds["test"]

        tr_all_imgs = list(tr_imgs) + list(va_imgs)
        tr_all_y = np.concatenate([tr_y, va_y])

        X_tr = np.vstack([extract_pdi_features(im, resize_to=128) for im in tr_all_imgs])
        X_te = np.vstack([extract_pdi_features(im, resize_to=128) for im in te_imgs])
        assert X_tr.shape[1] == len(feat_names)

        # 1. PdI-SVM (RBF) — mesmo modelo de referência do benchmark
        svm_pipe = make_pipeline(
            StandardScaler(),
            SVC(C=4.0, kernel="rbf", class_weight="balanced", random_state=SEED),
        )
        svm_pipe.fit(X_tr, tr_all_y)
        svm_pred = svm_pipe.predict(X_te)
        svm_f1 = float(f1_score(te_y, svm_pred, average="macro", zero_division=0))
        svm_acc = float(accuracy_score(te_y, svm_pred))

        pi_svm = permutation_importance(
            svm_pipe, X_te, te_y,
            scoring="f1_macro",
            n_repeats=n_repeats_feat,
            random_state=SEED,
            n_jobs=-1,
        )

        # 2. PdI-RandomForest — validação cruzada entre famílias de classificadores
        rf_clf = RandomForestClassifier(
            n_estimators=260, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
        rf_clf.fit(X_tr, tr_all_y)
        rf_pred = rf_clf.predict(X_te)
        rf_f1 = float(f1_score(te_y, rf_pred, average="macro", zero_division=0))
        pi_rf = permutation_importance(
            rf_clf, X_te, te_y,
            scoring="f1_macro",
            n_repeats=n_repeats_feat,
            random_state=SEED,
            n_jobs=-1,
        )

        rho_svm_rf, p_svm_rf = spearmanr(pi_svm.importances_mean, pi_rf.importances_mean)
        rho_rf_gini, _ = spearmanr(pi_rf.importances_mean, rf_clf.feature_importances_)
        rho_svm_rf_val = None if np.isnan(rho_svm_rf) else round(float(rho_svm_rf), 4)
        p_svm_rf_val = None if np.isnan(p_svm_rf) else float(f"{p_svm_rf:.2e}")
        rho_rf_gini_val = None if np.isnan(rho_rf_gini) else round(float(rho_rf_gini), 4)

        # 3. Group Permutation Importance (evita diluição por colinearidade entre bins)
        rng = np.random.default_rng(SEED)
        group_perm: Dict[str, Any] = {}
        lofo_ablation: Dict[str, Any] = {}
        solo_family: Dict[str, Any] = {}

        for gname, g_idx in feat_groups.items():
            drops = []
            for _ in range(n_repeats_group):
                X_perm = X_te.copy()
                perm_order = rng.permutation(len(X_te))
                X_perm[:, g_idx] = X_perm[perm_order][:, g_idx]
                f1_p = float(f1_score(te_y, svm_pipe.predict(X_perm), average="macro", zero_division=0))
                drops.append(svm_f1 - f1_p)
            group_perm[gname] = {
                "mean_drop": round(float(np.mean(drops)), 4),
                "std_drop": round(float(np.std(drops)), 4),
                "n_features": len(g_idx),
            }

            # Leave-One-Family-Out (LOFO) retraining
            keep_idx = [i for i in range(X_tr.shape[1]) if i not in set(g_idx)]
            svm_lofo = make_pipeline(
                StandardScaler(),
                SVC(C=4.0, kernel="rbf", class_weight="balanced", random_state=SEED),
            )
            svm_lofo.fit(X_tr[:, keep_idx], tr_all_y)
            f1_lofo = float(f1_score(te_y, svm_lofo.predict(X_te[:, keep_idx]), average="macro", zero_division=0))
            lofo_ablation[gname] = {
                "f1_without_family": round(f1_lofo, 4),
                "delta_f1_drop": round(svm_f1 - f1_lofo, 4),
            }

            # Família Isolada (Standalone F1)
            svm_solo = make_pipeline(
                StandardScaler(),
                SVC(C=4.0, kernel="rbf", class_weight="balanced", random_state=SEED),
            )
            svm_solo.fit(X_tr[:, g_idx], tr_all_y)
            f1_solo = float(f1_score(te_y, svm_solo.predict(X_te[:, g_idx]), average="macro", zero_division=0))
            solo_family[gname] = {
                "f1_only_family": round(f1_solo, 4),
                "retention_vs_full_pct": round(100.0 * f1_solo / max(svm_f1, 1e-6), 1),
            }

        # Top-20 do dataset (SVM)
        order_svm = np.argsort(pi_svm.importances_mean)[::-1]
        feat_to_group = {
            feat_names[i]: gname for gname, idxs in feat_groups.items() for i in idxs
        }
        top20 = []
        for idx in order_svm[:20]:
            fname = feat_names[int(idx)]
            top20.append({
                "feature": fname,
                "label": pretty_feature_name(fname),
                "family": feat_to_group[fname],
                "svm_imp_mean": round(float(pi_svm.importances_mean[idx]), 5),
                "svm_imp_std": round(float(pi_svm.importances_std[idx]), 5),
                "rf_imp_mean": round(float(pi_rf.importances_mean[idx]), 5),
            })

        # Normaliza importâncias positivas para média entre bases
        pos_imp = np.maximum(pi_svm.importances_mean, 0.0)
        norm_imp = pos_imp / (pos_imp.max() + 1e-9)
        norm_imp_matrix.append(norm_imp)

        per_dataset[dkey] = {
            "short_title": ds["short_title"],
            "stage": ds["stage"],
            "n_classes": len(ds["class_names"]),
            "class_names": ds["class_names"],
            "svm_f1_macro": round(svm_f1, 4),
            "svm_accuracy": round(svm_acc, 4),
            "rf_f1_macro": round(rf_f1, 4),
            "spearman_svm_vs_rf": rho_svm_rf_val,
            "spearman_svm_vs_rf_pval": p_svm_rf_val,
            "spearman_rf_perm_vs_gini": rho_rf_gini_val,
            "top20_svm": top20,
            "group_permutation": group_perm,
            "lofo_ablation": lofo_ablation,
            "solo_family": solo_family,
            "all_svm_means": [round(float(v), 6) for v in pi_svm.importances_mean],
            "all_svm_stds": [round(float(v), 6) for v in pi_svm.importances_std],
        }
        print(
            f"    -> SVM F1={svm_f1*100:.1f}% | RF F1={rf_f1*100:.1f}% | "
            f"Spearman(SVM,RF)={rho_svm_rf:.3f} | Top-1={top20[0]['feature']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Consenso Global Top-20 (média da importância bruta em ΔF1 e normalizada nas 5 bases)
    raw_means = np.mean(
        [np.array(per_dataset[k]["all_svm_means"], dtype=np.float64) for k in datasets_map],
        axis=0,
    )
    raw_stds = np.std(
        [np.array(per_dataset[k]["all_svm_means"], dtype=np.float64) for k in datasets_map],
        axis=0,
    )
    norm_means = np.mean(norm_imp_matrix, axis=0)
    feat_to_group = {feat_names[i]: gname for gname, idxs in feat_groups.items() for i in idxs}
    order_global = np.argsort(raw_means)[::-1]

    global_top20 = []
    for idx in order_global[:20]:
        fname = feat_names[int(idx)]
        global_top20.append({
            "feature": fname,
            "label": pretty_feature_name(fname),
            "family": feat_to_group[fname],
            "mean_delta_f1": round(float(raw_means[idx]), 5),
            "std_across_datasets": round(float(raw_stds[idx]), 5),
            "mean_norm_score": round(float(norm_means[idx]), 4),
        })

    # Média global por família (Group Perm, LOFO e Solo)
    family_summary: Dict[str, Any] = {}
    for gname in feat_groups:
        gp_vals = [per_dataset[k]["group_permutation"][gname]["mean_drop"] for k in datasets_map]
        lofo_vals = [per_dataset[k]["lofo_ablation"][gname]["delta_f1_drop"] for k in datasets_map]
        solo_vals = [per_dataset[k]["solo_family"][gname]["f1_only_family"] for k in datasets_map]
        family_summary[gname] = {
            "n_features": len(feat_groups[gname]),
            "mean_group_perm_drop": round(float(np.mean(gp_vals)), 4),
            "mean_lofo_drop": round(float(np.mean(lofo_vals)), 4),
            "mean_solo_f1": round(float(np.mean(solo_vals)), 4),
        }

    # Remove arrays gigantes antes de salvar no JSON principal (mantém JSON enxuto e legível)
    for k in per_dataset:
        per_dataset[k].pop("all_svm_means", None)
        per_dataset[k].pop("all_svm_stds", None)

    return {
        "n_features": len(feat_names),
        "feature_groups_sizes": {g: len(idxs) for g, idxs in feat_groups.items()},
        "n_repeats_feature": n_repeats_feat,
        "n_repeats_group": n_repeats_group,
        "datasets": per_dataset,
        "global_top20": global_top20,
        "family_summary": family_summary,
    }


# ---------------------------------------------------------------------------
# GERAÇÃO DAS FIGURAS DE ALTA RESOLUÇÃO
# ---------------------------------------------------------------------------

def plot_fig13_gradcam_and_pdi(
    showcase_row1: List[Dict[str, Any]],
    showcase_row2: List[Dict[str, Any]],
    pdi_res: Dict[str, Any],
    out_path: Path,
) -> None:
    """Gera fig13_gradcam_e_importancia_pdi.png: Mosaico Grad-CAM (10 casos) + Top-20 PdI + Heatmap Famílias."""
    fig = plt.figure(figsize=(19.0, 13.8), dpi=180, facecolor="white")
    fig.suptitle(
        "Interpretabilidade Visual (Grad-CAM na ResNet18-192) e Importância de Atributos Clássicos de PdI",
        fontsize=15.5, fontweight="bold", color=COFFEE_PALETTE["espresso"], y=0.978,
    )
    fig.text(
        0.5, 0.949,
        "Superior: Mapas de ativação reais (Original | Grad-CAM) em Folhas (Doenças 5 cls), Cerejas (Maturação) e Grão (Peneira)  •  "
        "Inferior: Permutation Importance (118 atributos PdI-SVM) nos 5 estágios do café",
        ha="center", fontsize=10.2, color=COFFEE_PALETTE["muted"],
    )

    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.05, 1.08], hspace=0.25,
        top=0.918, bottom=0.055, left=0.035, right=0.975,
    )

    # --- BLOCO SUPERIOR: 2 linhas × 5 colunas (cada célula = Original | Grad-CAM) ---
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=outer[0], wspace=0.08, hspace=0.34)
    all_rows = [showcase_row1, showcase_row2]
    for r_idx, row_items in enumerate(all_rows):
        for c_idx, item in enumerate(row_items):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            orig = item["rgb_192"]
            over = overlay_heatmap(orig, item["gradcam"], alpha=0.48)
            divider = np.full((192, 5, 3), 255, dtype=np.uint8)
            comp = np.hstack([orig, divider, over])
            ax.imshow(comp)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(1.1)

            ok = item["pred_class"] == item["true_class"]
            tag_color = "#166534" if ok else "#B91C1C"
            status = "✓" if ok else "✗"
            ax.set_title(
                f"{item['panel_title']}\n"
                f"{status} Pred: {item['pred_label']} ({item['pred_prob']*100:.0f}%) | Foco obj: {item['fg_share']*100:.0f}%",
                fontsize=8.6, fontweight="bold", color=tag_color, pad=4,
            )
            # Etiquetas sutis nos cantos inferiores
            ax.text(
                6, 184, "Original", fontsize=7.2, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=(0, 0, 0, 0.55), edgecolor="none"),
            )
            ax.text(
                203, 184, "Grad-CAM", fontsize=7.2, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=(0, 0, 0, 0.55), edgecolor="none"),
            )

    # --- BLOCO INFERIOR: Top-20 PdI (esquerda) + Heatmap Famílias por Estágio (direita) ---
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.30, 1.0], wspace=0.28
    )

    # Esquerda: Top-20 Global (média em ΔF1-Macro em p.p. nos 5 datasets)
    ax_bar = fig.add_subplot(gs_bot[0, 0])
    top20 = pdi_res["global_top20"][::-1]  # invertido para maior no topo
    labels_y = [t["label"] for t in top20]
    vals_pp = [t["mean_delta_f1"] * 100.0 for t in top20]
    errs_pp = [t["std_across_datasets"] * 100.0 for t in top20]
    colors_bar = [FAMILY_COLORS[t["family"]] for t in top20]

    y_pos = np.arange(len(top20))
    bars = ax_bar.barh(
        y_pos, vals_pp, color=colors_bar, alpha=0.90, edgecolor="#1E293B", linewidth=0.5, height=0.74
    )
    ax_bar.errorbar(
        vals_pp, y_pos, xerr=np.minimum(errs_pp, vals_pp), fmt="none",
        ecolor="#475569", elinewidth=0.9, capsize=2.2, alpha=0.7,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels_y, fontsize=8.3, color="#1E293B")
    ax_bar.set_xlabel("Queda Média em F1-Macro ao Permutar o Atributo — ΔF1 (p.p., média em 5 bases)", fontsize=9.2, fontweight="bold")
    ax_bar.set_title(
        "Top-20 Atributos Clássicos de PdI (Permutation Importance no PdI-SVM, 118 atributos)",
        fontsize=10.8, fontweight="bold", color=COFFEE_PALETTE["espresso"], pad=8,
    )
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.set_xlim(0, max(vals_pp) * 1.30)
    for bar, v in zip(bars, vals_pp):
        ax_bar.text(
            v + max(vals_pp) * 0.015, bar.get_y() + bar.get_height() / 2,
            f"+{v:.2f} p.p.", va="center", ha="left", fontsize=7.6, color="#0F172A", fontweight="bold",
        )

    # Legenda das 5 famílias
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="#1E293B", label=f) for f, c in FAMILY_COLORS.items()]
    ax_bar.legend(handles=handles, title="Família de PdI", loc="lower right", fontsize=8.0, title_fontsize=8.3, framealpha=0.95)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Direita: Heatmap Group Permutation Importance (Família × Estágio da Cadeia do Café)
    ax_hm = fig.add_subplot(gs_bot[0, 1])
    ds_keys_order = ["coffee_leaf_multi", "rocole_leaf", "cherry_ripening", "bean_quality", "bean_roast"]
    ds_col_labels = [
        "Folha Arábica\n(Doenças 5 cls)",
        "Folha Robusta\n(RoCoLe Campo)",
        "Cerejas\n(Maturação 5 cls)",
        "Grão Cru\n(Peneira 9 cls)",
        "Grão Torrado\n(Torra 4 cls)",
    ]
    fam_order = [
        "Cor CIELAB",
        "Cor HSV",
        "Índices Agronômicos",
        "Textura (LBP+Bordas)",
        "Cor RGB",
    ]
    mat = np.zeros((len(fam_order), len(ds_keys_order)), dtype=np.float32)
    for i, f in enumerate(fam_order):
        for j, dk in enumerate(ds_keys_order):
            mat[i, j] = pdi_res["datasets"][dk]["group_permutation"][f]["mean_drop"] * 100.0

    im = ax_hm.imshow(mat, cmap="YlOrBr", aspect="auto", vmin=0.0, vmax=max(1.0, float(mat.max())))
    ax_hm.set_xticks(np.arange(len(ds_col_labels)))
    ax_hm.set_xticklabels(ds_col_labels, fontsize=8.6, fontweight="bold", color="#1E293B")
    ax_hm.set_yticks(np.arange(len(fam_order)))
    ax_hm.set_yticklabels(
        [f"{f}\n({pdi_res['feature_groups_sizes'][f]} attrs)" for f in fam_order],
        fontsize=8.7, fontweight="bold", color="#1E293B",
    )
    ax_hm.set_title(
        "Importância por Família de PdI ao Longo da Cadeia do Café\n(Group Permutation ΔF1-Macro em p.p. — maior = mais crítico)",
        fontsize=10.5, fontweight="bold", color=COFFEE_PALETTE["espresso"], pad=10,
    )

    thresh = float(mat.max()) * 0.55
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            solo_v = pdi_res["datasets"][ds_keys_order[j]]["solo_family"][fam_order[i]]["f1_only_family"] * 100.0
            txt_c = "white" if val > thresh else "#1E293B"
            ax_hm.text(
                j, i, f"Δ {val:.1f} p.p.\n(solo {solo_v:.0f}%)",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_c,
            )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.set_label("Queda de F1-Macro (p.p.)", fontsize=8.8)

    # Rodapé com diagnóstico honesto de colinearidade (individual vs. grupo)
    rhos = [
        pdi_res["datasets"][k]["spearman_svm_vs_rf"]
        for k in ds_keys_order
        if pdi_res["datasets"][k].get("spearman_svm_vs_rf") is not None
        and not np.isnan(pdi_res["datasets"][k]["spearman_svm_vs_rf"])
    ]
    rho_mean = float(np.mean(rhos)) if rhos else 0.0
    fig.text(
        0.5, 0.012,
        f"Nota metodológica (colinearidade entre bins): por haver redundância entre histogramas RGB/HSV/CIELAB, a correlação individual "
        f"SVM vs. RF é baixa (ρ médio={rho_mean:.2f}, faixa {min(rhos):.2f}–{max(rhos):.2f}; Torra saturada em 100%), "
        f"confirmando o valor da importância por família (à direita) e da ablação LOFO.",
        ha="center", fontsize=8.5, style="italic", color=COFFEE_PALETTE["slate"],
    )

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig13b_faithfulness_and_arch_compare(
    gradcam_res: Dict[str, Any],
    pdi_res: Dict[str, Any],
    arch_compare_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Gera fig13b_gradcam_fidelidade_e_arquiteturas.png: Deletion/Insertion + Espacial + Visual RN18 vs EffNet + LOFO."""
    fig = plt.figure(figsize=(19.2, 12.6), dpi=180, facecolor="white")
    fig.suptitle(
        "Auditoria Quantitativa de Explicabilidade (XAI): Fidelidade Grad-CAM, ResNet18 vs. EfficientNet-B0 e Ablação PdI",
        fontsize=15.0, fontweight="bold", color=COFFEE_PALETTE["espresso"], y=0.978,
    )
    fig.text(
        0.5, 0.948,
        "Perturbação Deletion/Insertion AUC  •  Foco Espacial em Folhas/Lesões (In-Domain vs. Zero-Shot JMuBEN)  •  "
        "Diagnóstico Visual ResNet18 vs. EfficientNet-B0  •  Ablação Leave-One-Family-Out (LOFO)",
        ha="center", fontsize=10.0, color=COFFEE_PALETTE["muted"],
    )

    outer = gridspec.GridSpec(
        2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.12, 1.0],
        hspace=0.32, wspace=0.20, top=0.905, bottom=0.06, left=0.055, right=0.975,
    )

    # --- PAINEL A (Topo-Esq): Curvas Deletion & Insertion em coffee_leaf_multi ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.22)
    ax_del = fig.add_subplot(gs_a[0, 0])
    ax_ins = fig.add_subplot(gs_a[0, 1])

    clm = gradcam_res["suites"]["coffee_leaf_multi"]
    rn_f = clm["resnet18_192"]["faithfulness"]
    ef_f = clm["efficientnet_b0"]["faithfulness"]
    fracs_pct = [f * 100.0 for f in clm["resnet18_192"]["fracs"]]

    line_specs = [
        ("ResNet18 Grad-CAM", rn_f["gradcam"], "#2E7D32", "-", "o"),
        ("ResNet18 Grad-CAM++", rn_f["gradcam_pp"], "#689F38", "--", "s"),
        ("EfficientNet-B0 Grad-CAM", ef_f["gradcam"], "#B67332", "-", "^"),
        ("Máscara Aleatória (RN18)", rn_f["random"], "#94A3B8", ":", "x"),
    ]
    for lbl, d, col, ls, mk in line_specs:
        ax_del.plot(
            fracs_pct, d["deletion_curve"], label=f"{lbl} (AUC={d['deletion_auc']:.3f})",
            color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=2.0,
        )
        ax_ins.plot(
            fracs_pct, d["insertion_curve"], label=f"{lbl} (AUC={d['insertion_auc']:.3f})",
            color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=2.0,
        )

    ax_del.set_title("A1. Curva Deletion (↓ menor AUC = mais fiel)", fontsize=9.8, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_del.set_xlabel("% pixels top-Grad-CAM removidos", fontsize=8.6)
    ax_del.set_ylabel("Probabilidade média da classe predita", fontsize=8.6)
    ax_del.set_ylim(0.0, 1.02)
    ax_del.grid(True, linestyle="--", alpha=0.35)
    ax_del.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
    ax_del.spines["top"].set_visible(False)
    ax_del.spines["right"].set_visible(False)

    ax_ins.set_title("A2. Curva Insertion (↑ maior AUC = mais fiel)", fontsize=9.8, fontweight="bold", color=COFFEE_PALETTE["espresso"])
    ax_ins.set_xlabel("% pixels top-Grad-CAM inseridos", fontsize=8.6)
    ax_ins.set_ylabel("Probabilidade média da classe predita", fontsize=8.6)
    ax_ins.set_ylim(0.0, 1.02)
    ax_ins.grid(True, linestyle="--", alpha=0.35)
    ax_ins.legend(fontsize=7.3, loc="lower right", framealpha=0.92)
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)

    # --- PAINEL B (Topo-Dir): Foco Espacial na Folha/Objeto & Fidelidade (Ins-Del AUC) ---
    ax_sp = fig.add_subplot(outer[0, 1])
    suite_order = [
        ("coffee_leaf_multi", "Doenças 5-cls\n(In-Domain)"),
        ("rocole_leaf", "RoCoLe Campo\n(In-Domain)"),
        ("zero_shot_jmuben", "Zero-Shot\nJMuBEN (S4)"),
        ("cherry_ripening", "Cerejas\n(Maturação)"),
        ("bean_quality", "Grão Cru\n(Peneira)"),
    ]
    x = np.arange(len(suite_order))
    w = 0.26

    rn_fg = [
        (gradcam_res["suites"][k]["resnet18_192"]["spatial_audit"]["fg_attention_share_mean"] or 0.0) * 100.0
        for k, _ in suite_order
    ]
    ef_fg = [
        (gradcam_res["suites"][k]["efficientnet_b0"]["spatial_audit"]["fg_attention_share_mean"] or 0.0) * 100.0
        for k, _ in suite_order
    ]
    bg_area = [
        (gradcam_res["suites"][k]["resnet18_192"]["spatial_audit"]["fg_area_share_mean"] or 0.0) * 100.0
        for k, _ in suite_order
    ]

    b1 = ax_sp.bar(x - w, rn_fg, width=w, label="ResNet18-192 (% atenção no objeto)", color="#2E7D32", edgecolor="#1E293B", linewidth=0.6)
    b2 = ax_sp.bar(x, ef_fg, width=w, label="EfficientNet-B0-192 (% atenção no objeto)", color="#B67332", edgecolor="#1E293B", linewidth=0.6)
    b3 = ax_sp.bar(x + w, bg_area, width=w, label="Área real do objeto (baseline acaso)", color="#CBD5E1", edgecolor="#475569", linewidth=0.6, hatch="//")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_sp.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax_sp.set_xticks(x)
    ax_sp.set_xticklabels([lbl for _, lbl in suite_order], fontsize=8.6, fontweight="bold")
    ax_sp.set_ylabel("% da Energia Grad-CAM sobre Folha/Fruto/Grão", fontsize=8.8, fontweight="bold")
    ax_sp.set_ylim(0, 108)
    ax_sp.set_title(
        "B. Auditoria de Foco Espacial (PdI Mask): Objeto vs. Fundo (In-Domain e Zero-Shot)",
        fontsize=10.2, fontweight="bold", color=COFFEE_PALETTE["espresso"], pad=8,
    )
    ax_sp.grid(axis="y", linestyle="--", alpha=0.35)
    ax_sp.legend(fontsize=7.8, loc="upper right", framealpha=0.94)
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)

    # --- PAINEL C (Inf-Esq): Galeria Comparativa ResNet18 vs. EfficientNet-B0 + Máscara PdI ---
    gs_c = gridspec.GridSpecFromSubplotSpec(
        len(arch_compare_rows), 4, subplot_spec=outer[1, 0], wspace=0.06, hspace=0.28
    )
    col_titles = ["Imagem Original", "ResNet18-192 Grad-CAM", "EfficientNet-B0 Grad-CAM", "Máscara PdI (Lesão)"]
    for r_i, row in enumerate(arch_compare_rows):
        imgs_4 = [
            row["rgb_192"],
            overlay_heatmap(row["rgb_192"], row["rn_cam"], alpha=0.48),
            overlay_heatmap(row["rgb_192"], row["ef_cam"], alpha=0.48),
            row["pdi_lesion_vis"],
        ]
        sub_labels = [
            row["row_label"],
            f"{row['rn_tag']} | Obj {row['rn_fg']*100:.0f}%",
            f"{row['ef_tag']} | Obj {row['ef_fg']*100:.0f}%",
            f"Lesão PdI: {row['lesion_pct']:.1f}%",
        ]
        for c_i in range(4):
            ax = fig.add_subplot(gs_c[r_i, c_i])
            ax.imshow(imgs_4[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(1.0)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=8.8, fontweight="bold", color=COFFEE_PALETTE["espresso"], pad=4)
            ax.set_xlabel(sub_labels[c_i], fontsize=7.6, fontweight="bold", color="#1E293B", labelpad=2)

    # --- PAINEL D (Inf-Dir): Ablação LOFO vs. Poder Isolado por Família de PdI ---
    ax_lofo = fig.add_subplot(outer[1, 1])
    fam_order = [
        "Cor CIELAB",
        "Cor HSV",
        "Índices Agronômicos",
        "Textura (LBP+Bordas)",
        "Cor RGB",
    ]
    fs = pdi_res["family_summary"]
    solo_f1 = [fs[f]["mean_solo_f1"] * 100.0 for f in fam_order]
    gp_drop = [fs[f]["mean_group_perm_drop"] * 100.0 for f in fam_order]
    lofo_drop = [fs[f]["mean_lofo_drop"] * 100.0 for f in fam_order]

    y = np.arange(len(fam_order))
    h_bar = 0.26
    ax_lofo.barh(y - h_bar, solo_f1, height=h_bar, label="F1-Macro Isolado (usando SÓ esta família)", color="#2E7D32", alpha=0.88, edgecolor="#1E293B", linewidth=0.5)
    ax_lofo.barh(y, gp_drop, height=h_bar, label="Group Permutation ΔF1 (p.p., no modelo completo)", color="#D97706", alpha=0.90, edgecolor="#1E293B", linewidth=0.5)
    ax_lofo.barh(y + h_bar, lofo_drop, height=h_bar, label="LOFO Retreino ΔF1 (p.p., contribuição não-redundante)", color="#B91C1C", alpha=0.85, edgecolor="#1E293B", linewidth=0.5)

    for idx_y in range(len(fam_order)):
        ax_lofo.text(solo_f1[idx_y] + 1.0, y[idx_y] - h_bar, f"{solo_f1[idx_y]:.1f}%", va="center", fontsize=7.8, fontweight="bold", color="#14532D")
        ax_lofo.text(max(0.0, gp_drop[idx_y]) + 1.0, y[idx_y], f"{gp_drop[idx_y]:+.1f} p.p.", va="center", fontsize=7.8, fontweight="bold", color="#92400E")
        ax_lofo.text(max(0.0, lofo_drop[idx_y]) + 1.0, y[idx_y] + h_bar, f"{lofo_drop[idx_y]:+.1f} p.p.", va="center", fontsize=7.8, fontweight="bold", color="#7F1D1D")

    ax_lofo.set_yticks(y)
    ax_lofo.set_yticklabels(
        [f"{f}\n({fs[f]['n_features']} attrs)" for f in fam_order],
        fontsize=8.8, fontweight="bold", color="#1E293B",
    )
    ax_lofo.invert_yaxis()
    ax_lofo.set_xlabel("Média nos 5 Estágios do Café (% F1-Macro ou ΔF1 em p.p.)", fontsize=8.8, fontweight="bold")
    ax_lofo.set_xlim(min(-2.0, min(lofo_drop) - 2.0), max(solo_f1) * 1.18)
    ax_lofo.axvline(0.0, color="#475569", linewidth=0.9)
    ax_lofo.set_title(
        "D. Ablação por Família de PdI: Poder Preditivo Isolado vs. Redundância (LOFO)",
        fontsize=10.2, fontweight="bold", color=COFFEE_PALETTE["espresso"], pad=8,
    )
    ax_lofo.grid(axis="x", linestyle="--", alpha=0.35)
    ax_lofo.legend(fontsize=7.8, loc="lower right", framealpha=0.94)
    ax_lofo.spines["top"].set_visible(False)
    ax_lofo.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_lesion_overlay_vis(rgb_192: np.ndarray, lesion_mask: np.ndarray) -> np.ndarray:
    """Visualiza a máscara PdI de lesão foliar em destaque vermelho/âmbar sobre a imagem."""
    vis = rgb_192.copy()
    if lesion_mask is not None and lesion_mask.any():
        overlay = vis.copy()
        overlay[lesion_mask > 0] = [220, 38, 38]
        vis = cv2.addWeighted(vis, 0.55, overlay, 0.45, 0.0)
        contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 230, 0), 1)
    return vis


def main() -> None:
    t_start = time.perf_counter()
    print("=== SESSÃO 5: INTERPRETABILIDADE VISUAL (GRAD-CAM) + IMPORTÂNCIA PdI ===", flush=True)
    set_seed(SEED)

    # 1. Carregamento dos datasets
    print("\n[1/5] Carregando datasets de classificação do café...", flush=True)
    ds_keys = ["coffee_leaf_multi", "rocole_leaf", "cherry_ripening", "bean_quality", "bean_roast"]
    datasets_map: Dict[str, Dict[str, Any]] = {}
    for k in ds_keys:
        datasets_map[k] = load_classification_dataset(k)
        print(f"  + {k}: test={len(datasets_map[k]['test'][0])}, classes={datasets_map[k]['class_names']}", flush=True)
    ds_jmuben = load_classification_dataset("jmuben_leaf")
    print(f"  + jmuben_leaf (Zero-Shot audit): test={len(ds_jmuben['test'][0])}, classes={ds_jmuben['class_names']}", flush=True)

    # 2. Carrega checkpoints 192px existentes e treina checkpoints 192px de cherry_ripening
    print("\n[2/5] Carregando checkpoints 192px (e treinando cherry_ripening 192px)...", flush=True)
    models_192: Dict[str, Dict[str, nn.Module]] = {}
    models_meta: Dict[str, Dict[str, Any]] = {}
    for k in ("coffee_leaf_multi", "rocole_leaf", "cherry_ripening", "bean_quality"):
        models_192[k] = {}
        models_meta[k] = {}
        for arch, ft in (("resnet18_192", False), ("efficientnet_b0", True)):
            ep = 8 if k == "cherry_ripening" else 10
            m, meta = load_or_train_192_model(k, arch, ds_bundle=datasets_map[k], epochs=ep, fast_tail=ft)
            models_192[k][arch] = m
            models_meta[k][arch] = meta
            print(
                f"  * {k} | {arch} | cache={meta.get('loaded_from_cache')} | "
                f"val_f1={meta.get('best_val_f1')}",
                flush=True,
            )

    # Avalia teste completo dos modelos de cherry_ripening (para registrar antes -> depois)
    cherry_eval_summary = {}
    eval_tf = get_eval_transform(192)
    te_ch_imgs, te_ch_y = datasets_map["cherry_ripening"]["test"]
    dl_ch_te = DataLoader(CoffeeRefinedDataset(te_ch_imgs, te_ch_y, transform=eval_tf), batch_size=32, shuffle=False)
    for arch in ("resnet18_192", "efficientnet_b0"):
        probs_ch, ms_ch = predict_probs_cnn(models_192["cherry_ripening"][arch], dl_ch_te, torch.device("cpu"))
        met_ch = compute_metrics(te_ch_y, probs_ch.argmax(axis=1), datasets_map["cherry_ripening"]["class_names"])
        cherry_eval_summary[arch] = {
            "f1_macro": met_ch["f1_macro"],
            "accuracy": met_ch["accuracy"],
            "per_class_f1": met_ch["per_class_f1"],
            "infer_ms": round(ms_ch, 2),
        }
        print(f"  [Cherry 192px Test] {arch}: F1={met_ch['f1_macro']*100:.1f}%, Acc={met_ch['accuracy']*100:.1f}%", flush=True)

    # 3. Auditoria Quantitativa Grad-CAM & Grad-CAM++ (Faithfulness + Spatial Audit)
    print(f"\n[3/5] Executando Auditoria Grad-CAM / Grad-CAM++ (t={time.perf_counter()-t_start:.0f}s)...", flush=True)
    # Mapeamento de classes compartilhadas JMuBEN -> coffee_leaf_multi para Zero-Shot audit
    # coffee_leaf_multi: ['Healthy', 'Miner', 'Phoma', 'Red Spider Mite', 'Rust']
    # jmuben_leaf:       ['Cerscospora', 'Healthy', 'Leaf rust', 'Miner', 'Phoma']
    jm_imgs_all, jm_y_all = ds_jmuben["test"]
    jm_cnames = ds_jmuben["class_names"]
    clm_cnames = datasets_map["coffee_leaf_multi"]["class_names"]
    jm_to_clm = {
        jm_cnames.index("Healthy"): clm_cnames.index("Healthy"),
        jm_cnames.index("Leaf rust"): clm_cnames.index("Rust"),
        jm_cnames.index("Miner"): clm_cnames.index("Miner"),
        jm_cnames.index("Phoma"): clm_cnames.index("Phoma"),
    }
    jm_keep = [i for i, y in enumerate(jm_y_all) if int(y) in jm_to_clm]
    jm_imgs_zs = [jm_imgs_all[i] for i in jm_keep]
    jm_y_zs = np.array([int(jm_y_all[i]) for i in jm_keep], dtype=np.int64)

    audit_specs = [
        ("coffee_leaf_multi", "coffee_leaf_multi", datasets_map["coffee_leaf_multi"]["test"], clm_cnames, "leaf", None, 60),
        ("rocole_leaf", "rocole_leaf", datasets_map["rocole_leaf"]["test"], datasets_map["rocole_leaf"]["class_names"], "leaf", None, 60),
        ("zero_shot_jmuben", "coffee_leaf_multi", (jm_imgs_zs, jm_y_zs), jm_cnames, "leaf", jm_to_clm, 60),
        ("cherry_ripening", "cherry_ripening", datasets_map["cherry_ripening"]["test"], datasets_map["cherry_ripening"]["class_names"], "cherry", None, 50),
        ("bean_quality", "bean_quality", datasets_map["bean_quality"]["test"], datasets_map["bean_quality"]["class_names"], "bean", None, 54),
    ]

    gradcam_suites: Dict[str, Any] = {}
    for suite_key, model_ds_key, (t_imgs, t_y), t_cnames, dom_kind, remap, max_ev in audit_specs:
        gradcam_suites[suite_key] = {}
        for arch in ("resnet18_192", "efficientnet_b0"):
            ts = time.perf_counter()
            res_ev = evaluate_faithfulness_and_localization(
                models_192[model_ds_key][arch],
                arch,
                t_imgs,
                t_y,
                t_cnames,
                domain_kind=dom_kind,
                max_eval=max_ev,
                n_steps=11,
                class_remap_target_to_model=remap,
            )
            gradcam_suites[suite_key][arch] = res_ev
            gc_f = res_ev["faithfulness"]["gradcam"]
            sp = res_ev["spatial_audit"]
            print(
                f"  * {suite_key:18s} | {arch:15s} | DelAUC={gc_f['deletion_auc']:.3f} | "
                f"InsAUC={gc_f['insertion_auc']:.3f} | FG={sp['fg_attention_share_mean']} | "
                f"LesEnr={sp['lesion_enrichment_mean']} ({time.perf_counter()-ts:.1f}s)",
                flush=True,
            )

    # 4. Interpretabilidade do PdI Clássico (Permutation Importance + Group + LOFO)
    print(f"\n[4/5] Executando Permutation Importance & Ablação PdI em 5 bases (t={time.perf_counter()-t_start:.0f}s)...", flush=True)
    pdi_res = run_pdi_interpretability(datasets_map, n_repeats_feat=18, n_repeats_group=30)

    # 5. Seleção dos casos visuais + Geração das 2 Figuras + JSON
    print(f"\n[5/5] Montando galerias Grad-CAM e gerando figuras (t={time.perf_counter()-t_start:.0f}s)...", flush=True)

    # Row 1: Folhas (todas as 5 classes de coffee_leaf_multi na ResNet18-192)
    clm_pt_map = {
        "Rust": "Folha: Ferrugem",
        "Miner": "Folha: Bicho-Mineiro",
        "Phoma": "Folha: Phoma",
        "Red Spider Mite": "Folha: Ácaro",
        "Healthy": "Folha: Sadia",
    }
    clm_order = ["Rust", "Miner", "Phoma", "Red Spider Mite", "Healthy"]
    te_clm_imgs, te_clm_y = datasets_map["coffee_leaf_multi"]["test"]
    showcase_row1 = []
    for cname in clm_order:
        cidx = clm_cnames.index(cname)
        samp = select_best_showcase_sample(
            models_192["coffee_leaf_multi"]["resnet18_192"], "resnet18_192",
            te_clm_imgs, te_clm_y, cidx, "leaf",
        )
        samp["panel_title"] = clm_pt_map[cname]
        samp["pred_label"] = clm_cnames[samp["pred_class"]]
        showcase_row1.append(samp)

    # Row 2: 4 estágios de Cerejas (Verdes, Pintones, Maduros, Secos) + 1 Grão Qualidade (AAA)
    ch_cnames = datasets_map["cherry_ripening"]["class_names"]
    ch_pt_map = {
        "Verdes": "Cereja: Verde",
        "Pintones": "Cereja: Pintão",
        "Maduros": "Cereja: Madura",
        "Secos": "Cereja: Seca/Passa",
    }
    showcase_row2 = []
    for cname in ("Verdes", "Pintones", "Maduros", "Secos"):
        cidx = ch_cnames.index(cname)
        samp = select_best_showcase_sample(
            models_192["cherry_ripening"]["resnet18_192"], "resnet18_192",
            te_ch_imgs, te_ch_y, cidx, "cherry",
        )
        samp["panel_title"] = ch_pt_map[cname]
        samp["pred_label"] = ch_cnames[samp["pred_class"]]
        showcase_row2.append(samp)

    # 5º item da linha 2: Grão Qualidade/Peneira (classe AAA ou AA)
    bq_cnames = datasets_map["bean_quality"]["class_names"]
    te_bq_imgs, te_bq_y = datasets_map["bean_quality"]["test"]
    bq_target = bq_cnames.index("AAA") if "AAA" in bq_cnames else 0
    samp_bq = select_best_showcase_sample(
        models_192["bean_quality"]["resnet18_192"], "resnet18_192",
        te_bq_imgs, te_bq_y, bq_target, "bean",
    )
    samp_bq["panel_title"] = f"Grão Cru: Peneira {bq_cnames[bq_target]}"
    samp_bq["pred_label"] = bq_cnames[samp_bq["pred_class"]]
    showcase_row2.append(samp_bq)

    # Casos comparativos ResNet18 vs. EfficientNet-B0 para fig13b (Painel C):
    # 1) Doenças 5-cls (Ferrugem), 2) RoCoLe Campo (Ferrugem), 3) Zero-Shot JMuBEN (Ferrugem)
    arch_compare_rows: List[Dict[str, Any]] = []

    def _build_compare_row(
        row_label: str,
        model_ds_key: str,
        rgb_img: np.ndarray,
        true_name: str,
        expected_model_c: int,
        model_cnames: List[str],
    ) -> Dict[str, Any]:
        rgb_192 = cv2.resize(rgb_img, (192, 192), interpolation=cv2.INTER_AREA)
        x = eval_tf(rgb_192).unsqueeze(0)
        fg_mask, les_mask = extract_object_and_lesion_masks(rgb_192, "leaf")
        ex_rn = GradCAMExtractor(models_192[model_ds_key]["resnet18_192"], "resnet18_192")
        ex_ef = GradCAMExtractor(models_192[model_ds_key]["efficientnet_b0"], "efficientnet_b0")
        r_rn = ex_rn.compute(x, target_class=None, out_size=192)
        r_ef = ex_ef.compute(x, target_class=None, out_size=192)
        ex_rn.remove()
        ex_ef.remove()
        rn_fg = float((r_rn["gradcam"] * fg_mask).sum() / (r_rn["gradcam"].sum() + 1e-7))
        ef_fg = float((r_ef["gradcam"] * fg_mask).sum() / (r_ef["gradcam"].sum() + 1e-7))
        rn_ok = "✓" if r_rn["pred_class"] == expected_model_c else "✗"
        ef_ok = "✓" if r_ef["pred_class"] == expected_model_c else "✗"
        les_pct = float(les_mask.mean() * 100.0) if les_mask is not None else 0.0
        return {
            "row_label": row_label,
            "rgb_192": rgb_192,
            "rn_cam": r_rn["gradcam"],
            "ef_cam": r_ef["gradcam"],
            "rn_fg": rn_fg,
            "ef_fg": ef_fg,
            "rn_tag": f"{rn_ok} {model_cnames[r_rn['pred_class']]} ({r_rn['pred_prob']*100:.0f}%)",
            "ef_tag": f"{ef_ok} {model_cnames[r_ef['pred_class']]} ({r_ef['pred_prob']*100:.0f}%)",
            "pdi_lesion_vis": make_lesion_overlay_vis(rgb_192, les_mask),
            "lesion_pct": les_pct,
        }

    # Linha 1: Doenças 5-cls (Ferrugem — já selecionada em showcase_row1[0])
    rust_clm_idx = clm_cnames.index("Rust")
    arch_compare_rows.append(
        _build_compare_row(
            "Doenças 5-cls: Ferrugem",
            "coffee_leaf_multi",
            showcase_row1[0]["rgb_192"],
            "Rust",
            rust_clm_idx,
            clm_cnames,
        )
    )
    # Linha 2: RoCoLe Campo (Ferrugem)
    rc_cnames = datasets_map["rocole_leaf"]["class_names"]
    te_rc_imgs, te_rc_y = datasets_map["rocole_leaf"]["test"]
    rc_rust_idx = rc_cnames.index("rust")
    samp_rc = select_best_showcase_sample(
        models_192["rocole_leaf"]["resnet18_192"], "resnet18_192",
        te_rc_imgs, te_rc_y, rc_rust_idx, "leaf",
    )
    arch_compare_rows.append(
        _build_compare_row(
            "RoCoLe Campo: Ferrugem",
            "rocole_leaf",
            samp_rc["rgb_192"],
            "rust",
            rc_rust_idx,
            rc_cnames,
        )
    )
    # Linha 3: Zero-Shot JMuBEN (Ferrugem — escolhe um caso onde ResNet18 acerta e mostra o contraste com EfficientNet)
    jm_rust_orig_c = jm_cnames.index("Leaf rust")
    jm_rust_indices = np.where(jm_y_zs == jm_rust_orig_c)[0][:25]
    best_zs_img = jm_imgs_zs[int(jm_rust_indices[0])]
    ex_rn_zs = GradCAMExtractor(models_192["coffee_leaf_multi"]["resnet18_192"], "resnet18_192")
    ex_ef_zs = GradCAMExtractor(models_192["coffee_leaf_multi"]["efficientnet_b0"], "efficientnet_b0")
    best_zs_score = -1e9
    for zi in jm_rust_indices:
        rgb_c = cv2.resize(jm_imgs_zs[int(zi)], (192, 192), interpolation=cv2.INTER_AREA)
        xc = eval_tf(rgb_c).unsqueeze(0)
        rr = ex_rn_zs.compute(xc, target_class=None, out_size=192)
        re = ex_ef_zs.compute(xc, target_class=None, out_size=192)
        _, lm = extract_object_and_lesion_masks(rgb_c, "leaf")
        lp = float(lm.mean()) if lm is not None else 0.0
        # Prefere imagem com lesão visível onde ResNet18 acerta Ferrugem e mostra divergência real
        sc = (
            (3.0 if rr["pred_class"] == rust_clm_idx else 0.0)
            + (1.5 if re["pred_class"] != rust_clm_idx else 0.0)
            + rr["pred_prob"]
            + min(lp * 8.0, 1.0)
        )
        if sc > best_zs_score:
            best_zs_score = sc
            best_zs_img = jm_imgs_zs[int(zi)]
    ex_rn_zs.remove()
    ex_ef_zs.remove()

    arch_compare_rows.append(
        _build_compare_row(
            "Zero-Shot JMuBEN: Ferrugem",
            "coffee_leaf_multi",
            best_zs_img,
            "Leaf rust",
            rust_clm_idx,
            clm_cnames,
        )
    )

    # Monta resumo consolidado Grad-CAM
    suite_keys_all = list(gradcam_suites.keys())
    rn_del_mean = float(np.mean([gradcam_suites[k]["resnet18_192"]["faithfulness"]["gradcam"]["deletion_auc"] for k in suite_keys_all]))
    rn_ins_mean = float(np.mean([gradcam_suites[k]["resnet18_192"]["faithfulness"]["gradcam"]["insertion_auc"] for k in suite_keys_all]))
    rn_pp_ins_mean = float(np.mean([gradcam_suites[k]["resnet18_192"]["faithfulness"]["gradcam_pp"]["insertion_auc"] for k in suite_keys_all]))
    ef_del_mean = float(np.mean([gradcam_suites[k]["efficientnet_b0"]["faithfulness"]["gradcam"]["deletion_auc"] for k in suite_keys_all]))
    ef_ins_mean = float(np.mean([gradcam_suites[k]["efficientnet_b0"]["faithfulness"]["gradcam"]["insertion_auc"] for k in suite_keys_all]))
    rand_del_mean = float(np.mean([gradcam_suites[k]["resnet18_192"]["faithfulness"]["random"]["deletion_auc"] for k in suite_keys_all]))
    rand_ins_mean = float(np.mean([gradcam_suites[k]["resnet18_192"]["faithfulness"]["random"]["insertion_auc"] for k in suite_keys_all]))

    gradcam_res = {
        "models_meta": models_meta,
        "cherry_ripening_192px_test": cherry_eval_summary,
        "suites": gradcam_suites,
        "aggregate_faithfulness": {
            "resnet18_gradcam_del_auc_mean": round(rn_del_mean, 4),
            "resnet18_gradcam_ins_auc_mean": round(rn_ins_mean, 4),
            "resnet18_gradcam_pp_ins_auc_mean": round(rn_pp_ins_mean, 4),
            "efficientnet_gradcam_del_auc_mean": round(ef_del_mean, 4),
            "efficientnet_gradcam_ins_auc_mean": round(ef_ins_mean, 4),
            "random_baseline_del_auc_mean": round(rand_del_mean, 4),
            "random_baseline_ins_auc_mean": round(rand_ins_mean, 4),
        },
        "showcase_summary": [
            {
                "panel": it["panel_title"],
                "pred_label": it["pred_label"],
                "pred_prob": round(float(it["pred_prob"]), 4),
                "correct": bool(it["pred_class"] == it["true_class"]),
                "fg_share": round(float(it["fg_share"]), 4),
            }
            for it in (showcase_row1 + showcase_row2)
        ],
    }

    fig13_path = FIGURES_DIR / "fig13_gradcam_e_importancia_pdi.png"
    fig13b_path = FIGURES_DIR / "fig13b_gradcam_fidelidade_e_arquiteturas.png"
    plot_fig13_gradcam_and_pdi(showcase_row1, showcase_row2, pdi_res, fig13_path)
    plot_fig13b_faithfulness_and_arch_compare(gradcam_res, pdi_res, arch_compare_rows, fig13b_path)
    print(f"  + Figuras salvas:\n    - {fig13_path}\n    - {fig13b_path}", flush=True)

    # Salva JSON consolidado
    total_s = time.perf_counter() - t_start
    payload = {
        "session_id": 5,
        "generated_at": datetime.now(BRT).isoformat(timespec="seconds"),
        "runtime_seconds": round(total_s, 1),
        "gradcam": gradcam_res,
        "pdi_importance": pdi_res,
        "figures": [
            "results/figures/fig13_gradcam_e_importancia_pdi.png",
            "results/figures/fig13b_gradcam_fidelidade_e_arquiteturas.png",
        ],
    }
    out_json = RESULTS_DIR / "interpretability_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SESSÃO 5 CONCLUÍDA EM {total_s/60.0:.1f} min -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
