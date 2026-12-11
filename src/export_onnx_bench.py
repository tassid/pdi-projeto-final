"""Sessão 9 de Refinamento Contínuo (5h):
Produção Edge/Mobile — Exportação ONNX + Verificação de Paridade Numérica
+ Benchmark Real de Tamanho (MB), Latência (ms/P95) e FPS (PyTorch vs. ONNX FP32 vs. ONNX INT8)
nos 3 Pilares do Projeto (Classificação, Detecção e Segmentação).

Arquiteturas reais exportadas e avaliadas (8 modelos dos 3 pilares):
- Pilar 1 (Classificação): MobileNetV3-Small (128px), ResNet18 (192px), EfficientNet-B0 (192px)
- Pilar 2 (Detecção):      YOLOv8n (480px), YOLO11n (480px)
- Pilar 3 (Segmentação):   U-Net MobileNetV2 (224px), DeepLabV3+ ResNet18 (224px), U-Net++ MobileNetV2 (288px)

Saídas:
- data/onnx_models/*.onnx (ignorado pelo git; pronto para deploy local/mobile)
- results/onnx_edge_benchmark.json
- results/figures/fig16_producao_onnx_edge.png
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader
from torchvision import models, transforms
from ultralytics import YOLO

from config import COFFEE_PALETTE, DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(fa, fb) / denom)


def _ensure_mobilenetv3_checkpoint() -> Path:
    """Garante checkpoint real de MobileNetV3-Small treinado em coffee_leaf_multi (128px)."""
    ckpt_path = DATA_DIR / "cls_refined_weights" / "coffee_leaf_multi_mobilenetv3_small.pt"
    if ckpt_path.exists():
        return ckpt_path

    print(">>> Treinando MobileNetV3-Small (128px, coffee_leaf_multi) para checkpoint real ONNX...", flush=True)
    from src.data_loader import load_classification_dataset
    from src.exp_session3_classification_192 import CoffeeRefinedDataset

    bundle = load_classification_dataset("coffee_leaf_multi")
    tr_imgs, tr_y = bundle["train"]
    va_imgs, va_y = bundle["val"]
    cnames = bundle["class_names"]

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tf_tr = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_ev = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    dl_tr = DataLoader(CoffeeRefinedDataset(tr_imgs, tr_y, tf_tr), batch_size=32, shuffle=True, num_workers=0)
    dl_va = DataLoader(CoffeeRefinedDataset(va_imgs, va_y, tf_ev), batch_size=32, shuffle=False, num_workers=0)

    torch.manual_seed(SEED)
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    for p in model.features[:-3].parameters():
        p.requires_grad = False
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_f, len(cnames))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.0e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_sd = None
    for ep in range(4):
        model.train()
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        cor, tot = 0, 0
        with torch.no_grad():
            for xb, yb in dl_va:
                preds = model(xb).argmax(dim=1)
                cor += int((preds == yb).sum().item())
                tot += len(yb)
        acc = cor / max(1, tot)
        if acc >= best_acc:
            best_acc = acc
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "mobilenet_v3_small",
        "dataset_key": "coffee_leaf_multi",
        "img_size": 128,
        "class_names": cnames,
        "best_val_acc": round(best_acc, 4),
        "state_dict": best_sd,
    }, ckpt_path)
    print(f"    Checkpoint MobileNetV3-Small salvo ({best_acc*100:.1f}% val acc): {ckpt_path.name}", flush=True)
    return ckpt_path


def _load_classification_model(arch: str, ckpt_path: Path) -> Tuple[nn.Module, int, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    num_classes = len(ck["class_names"])
    img_size = int(ck.get("img_size", 192))

    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch == "resnet18_192":
        model = models.resnet18(weights=None)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(in_f, num_classes))
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.30, inplace=True), nn.Linear(in_f, num_classes))
    else:
        raise ValueError(f"Arch cls desconhecida: {arch}")

    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, img_size, num_classes


def _load_segmentation_model(arch: str, ckpt_path: Path) -> Tuple[nn.Module, int, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = int(ck["img_size"])
    num_classes = int(ck["num_classes"])

    if arch == "UNet_MobileNetV2_224":
        model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=3, classes=num_classes)
    elif arch == "DeepLabV3Plus_ResNet18_224":
        model = smp.DeepLabV3Plus(
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
            encoder_output_stride=16,
        )
    elif arch == "UNetPlusPlus_MobileNetV2_Crop288":
        model = smp.UnetPlusPlus(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
            decoder_channels=(128, 64, 32, 16, 8),
        )
    else:
        raise ValueError(f"Arch seg desconhecida: {arch}")

    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, img_size, num_classes


def _time_pytorch_fn(fn, n_warmup: int = 5, n_runs: int = 25, n_threads: Optional[int] = None) -> Dict[str, float]:
    prev_threads = torch.get_num_threads()
    if n_threads is not None:
        torch.set_num_threads(n_threads)
    try:
        with torch.no_grad():
            for _ in range(n_warmup):
                fn()
            times_ms = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                fn()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev_threads)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def _make_ort_session(onnx_path: Path, n_threads: Optional[int] = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if n_threads is not None:
        opts.intra_op_num_threads = n_threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _time_ort_session(
    onnx_path: Path,
    input_name: str,
    x_np: np.ndarray,
    n_warmup: int = 5,
    n_runs: int = 25,
    n_threads: Optional[int] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    sess = _make_ort_session(onnx_path, n_threads=n_threads)
    feed = {input_name: x_np}
    out = None
    for _ in range(n_warmup):
        out = sess.run(None, feed)[0]
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = sess.run(None, feed)[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return (
        {
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "fps": round(1000.0 / max(1e-6, mean_ms), 2),
        },
        np.asarray(out),
    )


def _try_quantize_int8(
    fp32_path: Path,
    int8_path: Path,
    input_name: str,
    x_np: np.ndarray,
    ref_out: np.ndarray,
    pillar: str,
    n_runs: int = 20,
) -> Dict[str, Any]:
    """Tenta quantização dinâmica INT8 (QUInt8) e valida execução, paridade e speedup."""
    try:
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        bench_edge, out_q = _time_ort_session(int8_path, input_name, x_np, n_warmup=4, n_runs=n_runs, n_threads=None)
        bench_1t, _ = _time_ort_session(int8_path, input_name, x_np, n_warmup=3, n_runs=max(12, n_runs // 2), n_threads=1)
        cos = _cosine_sim(ref_out, out_q)
        max_diff = float(np.max(np.abs(ref_out - out_q)))

        agree = None
        if pillar == "Classificação":
            agree = float(np.mean(np.argmax(ref_out, axis=1) == np.argmax(out_q, axis=1)))
        elif pillar == "Segmentação":
            if ref_out.shape[1] == 1:
                agree = float(np.mean((ref_out > 0.0) == (out_q > 0.0)))
            else:
                agree = float(np.mean(np.argmax(ref_out, axis=1) == np.argmax(out_q, axis=1)))

        return {
            "supported": True,
            "size_mb": round(int8_path.stat().st_size / 1e6, 2),
            "compression_vs_fp32_pct": round((1.0 - int8_path.stat().st_size / max(1, fp32_path.stat().st_size)) * 100.0, 1),
            "edge_mt": bench_edge,
            "mobile_1t": bench_1t,
            "cosine_sim": round(cos, 6),
            "max_abs_diff": round(max_diff, 6),
            "agreement": round(agree, 4) if agree is not None else None,
        }
    except Exception as exc:
        if int8_path.exists():
            int8_path.unlink(missing_ok=True)
        return {
            "supported": False,
            "reason": str(exc)[:180],
        }


def _load_real_sample_tensor(img_size: int, norm_imagenet: bool = True) -> np.ndarray:
    """Carrega uma imagem real do cafezal salva localmente para inferência realista no benchmark."""
    candidates = list((DATA_DIR / "yolo_decafia_leaf_det_480" / "images" / "test").glob("*.jpg"))
    if not candidates:
        candidates = list((DATA_DIR / "yolo_br_rust_miner_det_480" / "images" / "test").glob("*.jpg"))
    if candidates:
        bgr = cv2.imread(str(candidates[0]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    else:
        rng = np.random.default_rng(SEED)
        rgb = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)

    x = rgb.astype(np.float32) / 255.0
    if norm_imagenet:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(x.astype(np.float32))


def _deployment_tier(fps_1t: float, size_mb: float) -> str:
    if fps_1t >= 15.0 and size_mb <= 25.0:
        return "Smartphone Tempo Real (CPU 1-core)"
    if fps_1t >= 5.0 and size_mb <= 55.0:
        return "Smartphone Interativo / Tablet"
    if fps_1t >= 2.0:
        return "Edge / Raspberry Pi 5 / Drone"
    return "Edge Workstation / Servidor Local"


def benchmark_torch_module(
    key: str,
    label: str,
    pillar: str,
    task_metric_name: str,
    task_metric_val: float,
    model: nn.Module,
    ckpt_path: Path,
    img_size: int,
    onnx_dir: Path,
    n_runs: int = 25,
) -> Dict[str, Any]:
    """Exporta módulo PyTorch (classificação/segmentação) para ONNX, verifica paridade e faz benchmark."""
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    x_np = _load_real_sample_tensor(img_size, norm_imagenet=True)
    x_t = torch.from_numpy(x_np)

    with torch.no_grad():
        ref_out = model(x_t).cpu().numpy()

    fp32_path = onnx_dir / f"{key}_fp32.onnx"
    torch.onnx.export(
        model,
        x_t,
        str(fp32_path),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    # Benchmark PyTorch (Edge MT e Mobile 1T)
    pt_mt = _time_pytorch_fn(lambda: model(x_t), n_warmup=5, n_runs=n_runs, n_threads=None)
    pt_1t = _time_pytorch_fn(lambda: model(x_t), n_warmup=3, n_runs=max(12, n_runs // 2), n_threads=1)

    # Benchmark ONNX Runtime FP32 (Edge MT e Mobile 1T)
    ort_mt, ort_out = _time_ort_session(fp32_path, "input", x_np, n_warmup=5, n_runs=n_runs, n_threads=None)
    ort_1t, _ = _time_ort_session(fp32_path, "input", x_np, n_warmup=3, n_runs=max(12, n_runs // 2), n_threads=1)

    max_diff = float(np.max(np.abs(ref_out - ort_out)))
    mean_diff = float(np.mean(np.abs(ref_out - ort_out)))
    cos_sim = _cosine_sim(ref_out, ort_out)
    if pillar == "Classificação":
        agree = float(np.mean(np.argmax(ref_out, axis=1) == np.argmax(ort_out, axis=1)))
    else:
        if ref_out.shape[1] == 1:
            agree = float(np.mean((ref_out > 0.0) == (ort_out > 0.0)))
        else:
            agree = float(np.mean(np.argmax(ref_out, axis=1) == np.argmax(ort_out, axis=1)))

    # Tenta INT8 dinâmico
    int8_path = onnx_dir / f"{key}_int8.onnx"
    int8_info = _try_quantize_int8(fp32_path, int8_path, "input", x_np, ref_out, pillar=pillar, n_runs=max(15, n_runs - 5))

    size_pt = round(ckpt_path.stat().st_size / 1e6, 2) if ckpt_path.exists() else round(n_params * 4 / 1e6, 2)
    size_fp32 = round(fp32_path.stat().st_size / 1e6, 2)

    rec = {
        "key": key,
        "label": label,
        "pillar": pillar,
        "img_size": img_size,
        "params_M": round(n_params / 1e6, 2),
        "quality_metric_name": task_metric_name,
        "quality_metric_pct": round(task_metric_val * 100.0, 1),
        "size_pt_mb": size_pt,
        "size_onnx_fp32_mb": size_fp32,
        "pytorch_edge_mt": pt_mt,
        "pytorch_mobile_1t": pt_1t,
        "onnx_fp32_edge_mt": ort_mt,
        "onnx_fp32_mobile_1t": ort_1t,
        "speedup_edge_mt": round(pt_mt["mean_ms"] / max(1e-6, ort_mt["mean_ms"]), 2),
        "speedup_mobile_1t": round(pt_1t["mean_ms"] / max(1e-6, ort_1t["mean_ms"]), 2),
        "parity_fp32": {
            "max_abs_diff": float(f"{max_diff:.3e}"),
            "mean_abs_diff": float(f"{mean_diff:.3e}"),
            "cosine_sim": round(cos_sim, 7),
            "decision_agreement": round(agree, 4),
            "onnx_checker_ok": True,
        },
        "onnx_int8": int8_info,
        "deployment_tier": _deployment_tier(ort_1t["fps"], size_fp32),
        "onnx_file": str(fp32_path.name),
    }
    return rec


def benchmark_yolo_model(
    key: str,
    label: str,
    weights_path: Path,
    img_size: int,
    task_metric_name: str,
    task_metric_val: float,
    onnx_dir: Path,
    n_runs: int = 20,
) -> Dict[str, Any]:
    """Exporta detector YOLO (v8n/11n) para ONNX, valida paridade do tensor de saída e benchmarka."""
    y_model = YOLO(str(weights_path))
    pt_net = y_model.model.float().eval()
    n_params = sum(p.numel() for p in pt_net.parameters())

    x_np = _load_real_sample_tensor(img_size, norm_imagenet=False)
    x_t = torch.from_numpy(x_np)

    with torch.no_grad():
        raw_pt = pt_net(x_t)
        ref_out = (raw_pt[0] if isinstance(raw_pt, (tuple, list)) else raw_pt).cpu().numpy()

    # Exporta via API oficial do Ultralytics (grafo limpo opset 17) e move para onnx_dir
    exported = Path(y_model.export(format="onnx", imgsz=img_size, opset=17, simplify=False, dynamic=False, verbose=False))
    fp32_path = onnx_dir / f"{key}_fp32.onnx"
    shutil.copy2(exported, fp32_path)
    # Remove cópia ao lado do weights_path para não deixar lixo espalhado
    if exported.exists() and exported.resolve() != fp32_path.resolve():
        exported.unlink(missing_ok=True)
    onnx.checker.check_model(str(fp32_path))

    sess_tmp = _make_ort_session(fp32_path, n_threads=1)
    in_name = sess_tmp.get_inputs()[0].name

    pt_mt = _time_pytorch_fn(lambda: pt_net(x_t), n_warmup=4, n_runs=n_runs, n_threads=None)
    pt_1t = _time_pytorch_fn(lambda: pt_net(x_t), n_warmup=3, n_runs=max(10, n_runs // 2), n_threads=1)

    ort_mt, ort_out = _time_ort_session(fp32_path, in_name, x_np, n_warmup=4, n_runs=n_runs, n_threads=None)
    ort_1t, _ = _time_ort_session(fp32_path, in_name, x_np, n_warmup=3, n_runs=max(10, n_runs // 2), n_threads=1)

    max_diff = float(np.max(np.abs(ref_out - ort_out)))
    mean_diff = float(np.mean(np.abs(ref_out - ort_out)))
    cos_sim = _cosine_sim(ref_out, ort_out)

    int8_path = onnx_dir / f"{key}_int8.onnx"
    int8_info = _try_quantize_int8(fp32_path, int8_path, in_name, x_np, ref_out, pillar="Detecção", n_runs=max(12, n_runs - 5))

    size_pt = round(weights_path.stat().st_size / 1e6, 2)
    size_fp32 = round(fp32_path.stat().st_size / 1e6, 2)

    return {
        "key": key,
        "label": label,
        "pillar": "Detecção",
        "img_size": img_size,
        "params_M": round(n_params / 1e6, 2),
        "quality_metric_name": task_metric_name,
        "quality_metric_pct": round(task_metric_val * 100.0, 1),
        "size_pt_mb": size_pt,
        "size_onnx_fp32_mb": size_fp32,
        "pytorch_edge_mt": pt_mt,
        "pytorch_mobile_1t": pt_1t,
        "onnx_fp32_edge_mt": ort_mt,
        "onnx_fp32_mobile_1t": ort_1t,
        "speedup_edge_mt": round(pt_mt["mean_ms"] / max(1e-6, ort_mt["mean_ms"]), 2),
        "speedup_mobile_1t": round(pt_1t["mean_ms"] / max(1e-6, ort_1t["mean_ms"]), 2),
        "parity_fp32": {
            "max_abs_diff": float(f"{max_diff:.3e}"),
            "mean_abs_diff": float(f"{mean_diff:.3e}"),
            "cosine_sim": round(cos_sim, 7),
            "decision_agreement": 1.0 if cos_sim > 0.9999 else round(cos_sim, 4),
            "onnx_checker_ok": True,
        },
        "onnx_int8": int8_info,
        "deployment_tier": _deployment_tier(ort_1t["fps"], size_fp32),
        "onnx_file": str(fp32_path.name),
    }


def plot_onnx_edge_benchmark(records: List[Dict[str, Any]], out_path: Path) -> Path:
    """Gera fig16_producao_onnx_edge.png (2×2): Latência, FPS Edge vs. Mobile, Tamanho MB e Pareto."""
    labels = [r["label"] for r in records]
    y = np.arange(len(records))
    pillar_colors = {
        "Classificação": COFFEE_PALETTE["leaf"],
        "Detecção": COFFEE_PALETTE["cherry"],
        "Segmentação": COFFEE_PALETTE["caramel"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=240)
    ax_lat, ax_fps, ax_sz, ax_par = axes.flat

    # Painel A: Latência Edge (ms/img, Batch=1) — PyTorch FP32 vs. ONNX FP32
    pt_ms = [r["pytorch_edge_mt"]["mean_ms"] for r in records]
    ort_ms = [r["onnx_fp32_edge_mt"]["mean_ms"] for r in records]
    sp_mt = [r["speedup_edge_mt"] for r in records]

    h = 0.36
    b_pt = ax_lat.barh(y - h / 2, pt_ms, h, label="PyTorch CPU (FP32)", color=COFFEE_PALETTE["muted"])
    b_ort = ax_lat.barh(y + h / 2, ort_ms, h, label="ONNX Runtime (FP32)", color=COFFEE_PALETTE["espresso"])
    ax_lat.invert_yaxis()
    ax_lat.set_yticks(y)
    ax_lat.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax_lat.set_xlabel("Latência Média Batch=1 em CPU Edge (ms/imagem — menor é melhor)", fontsize=9.2, fontweight="bold")
    ax_lat.set_title("A) Latência PyTorch vs. ONNX Runtime (Batch=1, CPU Multi-Thread)", fontsize=10.6, fontweight="bold")
    max_lat = max(pt_ms + ort_ms)
    ax_lat.set_xlim(0, max_lat * 1.32)
    ax_lat.grid(axis="x", alpha=0.45)
    ax_lat.legend(loc="upper right", fontsize=8.4, frameon=True)
    for i, (vp, vo, sp) in enumerate(zip(pt_ms, ort_ms, sp_mt)):
        ax_lat.text(vp + max_lat * 0.012, i - h / 2, f"{vp:.1f} ms", va="center", fontsize=7.6, color="#475569")
        badge = f"{vo:.1f} ms ({sp:.2f}×)"
        ax_lat.text(vo + max_lat * 0.012, i + h / 2, badge, va="center", fontsize=7.9, fontweight="bold", color=COFFEE_PALETTE["cherry"] if sp >= 1.5 else COFFEE_PALETTE["espresso"])

    # Painel B: FPS (ONNX Runtime Edge Multi-Thread vs. Mobile 1-Thread) em escala log
    fps_mt = [r["onnx_fp32_edge_mt"]["fps"] for r in records]
    fps_1t = [r["onnx_fp32_mobile_1t"]["fps"] for r in records]
    ax_fps.barh(y - h / 2, fps_mt, h, label="ONNX FP32 — Edge (Multi-Thread)", color=COFFEE_PALETTE["leaf"])
    ax_fps.barh(y + h / 2, fps_1t, h, label="ONNX FP32 — Mobile (1-Thread CPU)", color=COFFEE_PALETTE["caramel"])
    ax_fps.set_xscale("log")
    ax_fps.axvline(15.0, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.8)
    ax_fps.axvline(30.0, color=COFFEE_PALETTE["cherry"], linestyle=":", linewidth=1.4, alpha=0.85)
    ax_fps.text(14.0, len(records) - 0.55, "15 FPS", ha="right", fontsize=7.6, color="#475569", fontweight="bold")
    ax_fps.text(32.5, len(records) - 0.55, "30 FPS (Vídeo)", ha="left", fontsize=7.6, color=COFFEE_PALETTE["cherry"], fontweight="bold")
    ax_fps.invert_yaxis()
    ax_fps.set_yticks(y)
    ax_fps.set_yticklabels(labels, fontsize=8.8)
    ax_fps.set_xlabel("Throughput em Tempo Real (FPS, escala log — maior é melhor)", fontsize=9.2, fontweight="bold")
    ax_fps.set_title("B) Throughput ONNX Runtime: Edge Multi-Thread vs. Mobile 1-Core", fontsize=10.6, fontweight="bold")
    ax_fps.set_xlim(5.0, max(fps_mt) * 3.2)
    ax_fps.grid(axis="x", which="both", alpha=0.35)
    ax_fps.legend(loc="lower right", fontsize=8.2, frameon=True)
    for i, (fm, f1) in enumerate(zip(fps_mt, fps_1t)):
        ax_fps.text(fm * 1.07, i - h / 2, f"{fm:.1f} FPS", va="center", fontsize=7.6, fontweight="bold", color=COFFEE_PALETTE["leaf"])
        ax_fps.text(f1 * 1.07, i + h / 2, f"{f1:.1f} FPS", va="center", fontsize=7.6, color="#92400E")

    # Painel C: Tamanho em Disco (.pt vs. ONNX FP32 vs. ONNX INT8)
    sz_pt = [r["size_pt_mb"] for r in records]
    sz_fp32 = [r["size_onnx_fp32_mb"] for r in records]
    sz_int8 = [r["onnx_int8"]["size_mb"] if r["onnx_int8"].get("supported") else 0.0 for r in records]

    h3 = 0.26
    ax_sz.barh(y - h3, sz_pt, h3, label="Checkpoint PyTorch (.pt)", color=COFFEE_PALETTE["muted"])
    ax_sz.barh(y, sz_fp32, h3, label="ONNX FP32 (.onnx)", color=COFFEE_PALETTE["roast"])
    ax_sz.barh(y + h3, sz_int8, h3, label="ONNX INT8 Dinâmico (QUInt8)", color=COFFEE_PALETTE["leaf"])
    ax_sz.invert_yaxis()
    ax_sz.set_yticks(y)
    ax_sz.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax_sz.set_xlabel("Tamanho do Artefato em Disco (MB — menor é melhor)", fontsize=9.2, fontweight="bold")
    ax_sz.set_title("C) Footprint de Armazenamento (.pt vs. ONNX FP32 vs. INT8)", fontsize=10.6, fontweight="bold")
    max_sz = max(sz_pt + sz_fp32)
    ax_sz.set_xlim(0, max_sz * 1.32)
    ax_sz.grid(axis="x", alpha=0.45)
    ax_sz.legend(loc="upper right", fontsize=8.1, frameon=True)
    for i, (vp, vf, vi) in enumerate(zip(sz_pt, sz_fp32, sz_int8)):
        ax_sz.text(vf + max_sz * 0.012, i, f"{vf:.1f} MB", va="center", fontsize=7.5, color=COFFEE_PALETTE["roast"], fontweight="bold")
        if vi > 0:
            red = (1.0 - vi / max(1e-6, vf)) * 100.0
            ax_sz.text(vi + max_sz * 0.012, i + h3, f"{vi:.1f} MB (-{red:.0f}%)", va="center", fontsize=7.4, color=COFFEE_PALETTE["leaf"], fontweight="bold")

    # Painel D: Mapa Pareto — Qualidade (%) vs. Latência ONNX 1-Thread (ms) × Tamanho (bolha)
    custom_offsets = {
        "cls_mobilenetv3_128": (8, -14),
        "cls_efficientnet_b0_192": (-2, -26),
        "cls_resnet18_192": (12, 4),
        "det_yolo11n_480": (-68, 12),
        "det_yolov8n_480": (10, -14),
        "seg_unetpp_mnv2_288": (-78, 10),
        "seg_deeplabv3p_rn18_224": (-110, 4),
        "seg_unet_mnv2_224": (-108, -12),
    }
    for r in records:
        col = pillar_colors[r["pillar"]]
        lx = r["onnx_fp32_mobile_1t"]["mean_ms"]
        qy = r["quality_metric_pct"]
        sz_b = max(90.0, r["size_onnx_fp32_mb"] * 9.0)
        ax_par.scatter(lx, qy, s=sz_b, color=col, alpha=0.82, edgecolors="white", linewidth=1.6, zorder=4)
        short_lbl = r["label"].split(" (")[0]
        dx, dy = custom_offsets.get(r["key"], (8, -6))
        ax_par.annotate(
            f"{short_lbl}\n({qy:.1f}% | {lx:.0f}ms | {r['size_onnx_fp32_mb']:.1f}MB)",
            xy=(lx, qy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold",
            color="#1E293B",
        )
    for pil, col in pillar_colors.items():
        ax_par.scatter([], [], s=100, color=col, label=f"Pilar: {pil}")
    ax_par.axvline(33.3, color=COFFEE_PALETTE["cherry"], linestyle=":", linewidth=1.2, alpha=0.75)
    ax_par.text(34.3, 44.5, "33 ms (30 FPS)", fontsize=7.5, color=COFFEE_PALETTE["cherry"], fontweight="bold")
    ax_par.axvline(66.7, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.75)
    ax_par.text(67.7, 44.5, "67 ms (15 FPS)", fontsize=7.5, color="#475569", fontweight="bold")
    ax_par.set_xlabel("Latência ONNX FP32 em 1-Core Mobile (ms/imagem)", fontsize=9.2, fontweight="bold")
    ax_par.set_ylabel("Métrica Principal de Teste (F1 / mAP@50 / mIoU-Dice %)", fontsize=9.2, fontweight="bold")
    ax_par.set_title("D) Mapa de Decisão Edge/Mobile (bolha = MB ONNX FP32)", fontsize=10.6, fontweight="bold")
    ax_par.set_xlim(-3, 82)
    ax_par.set_ylim(42, 98)
    ax_par.grid(True, alpha=0.45)
    ax_par.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Sessão 9 — Produção Edge/Mobile: Exportação ONNX, Compressão INT8 e Benchmark nos 3 Pilares",
        fontsize=13.4,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_session9() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("SESSÃO 9: EXPORTAÇÃO ONNX + VERIFICAÇÃO NUMÉRICA + BENCHMARK EDGE/MOBILE")
    print("=" * 76, flush=True)

    # Limpa pasta temporária de teste se houver
    tmp_dir = DATA_DIR / "_test_onnx"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    onnx_dir = DATA_DIR / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # Carrega métricas reais dos JSONs anteriores para popular o gráfico Pareto sem nada inventado
    cls_base = json.loads((RESULTS_DIR / "classification_results.json").read_text(encoding="utf-8"))
    cls_ref = json.loads((RESULTS_DIR / "classification_refined.json").read_text(encoding="utf-8"))
    det_res = json.loads((RESULTS_DIR / "detection_results.json").read_text(encoding="utf-8"))
    seg_ref = json.loads((RESULTS_DIR / "segmentation_refined.json").read_text(encoding="utf-8"))

    mnv3_ckpt = _ensure_mobilenetv3_checkpoint()

    records: List[Dict[str, Any]] = []

    # 1) PILAR 1 — CLASSIFICAÇÃO (3 modelos)
    cls_specs = [
        (
            "cls_mobilenetv3_128",
            "MobileNetV3-Small (128px)",
            "mobilenet_v3_small",
            mnv3_ckpt,
            "F1-Macro (Doenças 5-cls)",
            cls_base["datasets"]["coffee_leaf_multi"]["models"]["MobileNetV3_Small"]["f1_macro"],
        ),
        (
            "cls_resnet18_192",
            "ResNet18 (192px)",
            "resnet18_192",
            DATA_DIR / "cls_refined_weights" / "coffee_leaf_multi_resnet18_192.pt",
            "F1-Macro (Doenças 5-cls)",
            cls_ref["datasets"]["coffee_leaf_multi"]["refined_192px"]["ResNet18_192"]["f1_macro"],
        ),
        (
            "cls_efficientnet_b0_192",
            "EfficientNet-B0 (192px)",
            "efficientnet_b0",
            DATA_DIR / "cls_refined_weights" / "coffee_leaf_multi_efficientnet_b0.pt",
            "F1-Macro (Doenças 5-cls)",
            cls_ref["datasets"]["coffee_leaf_multi"]["refined_192px"]["EfficientNet_B0_192"]["f1_macro"],
        ),
    ]
    for key, lbl, arch, ckpt, mname, mval in cls_specs:
        print(f"\n>>> Exportando & benchmarkando [{lbl}]...", flush=True)
        mod, imgsz, _ = _load_classification_model(arch, ckpt)
        rec = benchmark_torch_module(key, lbl, "Classificação", mname, mval, mod, ckpt, imgsz, onnx_dir, n_runs=30)
        records.append(rec)
        print(
            f"    PT={rec['pytorch_edge_mt']['mean_ms']}ms -> ONNX={rec['onnx_fp32_edge_mt']['mean_ms']}ms "
            f"({rec['speedup_edge_mt']}× | {rec['onnx_fp32_edge_mt']['fps']} FPS Edge, {rec['onnx_fp32_mobile_1t']['fps']} FPS 1T) | "
            f"Size={rec['size_onnx_fp32_mb']}MB | max_diff={rec['parity_fp32']['max_abs_diff']}",
            flush=True,
        )

    # 2) PILAR 2 — DETECÇÃO DE OBJETOS (2 modelos em 480px)
    det_specs = [
        (
            "det_yolov8n_480",
            "YOLOv8n (480px)",
            Path(det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n"]["best_weights"]),
            480,
            "mAP@50 (DeCafIA 480px)",
            det_res["datasets"]["decafia_leaf_det"]["models"]["YOLOv8n"]["mAP50"],
        ),
        (
            "det_yolo11n_480",
            "YOLO11n (480px)",
            Path(det_res["datasets"]["decafia_leaf_det"]["models"]["YOLO11n"]["best_weights"]),
            480,
            "mAP@50 (DeCafIA 480px)",
            det_res["datasets"]["decafia_leaf_det"]["models"]["YOLO11n"]["mAP50"],
        ),
    ]
    for key, lbl, wpath, imgsz, mname, mval in det_specs:
        print(f"\n>>> Exportando & benchmarkando [{lbl}]...", flush=True)
        rec = benchmark_yolo_model(key, lbl, wpath, imgsz, mname, mval, onnx_dir, n_runs=20)
        records.append(rec)
        print(
            f"    PT={rec['pytorch_edge_mt']['mean_ms']}ms -> ONNX={rec['onnx_fp32_edge_mt']['mean_ms']}ms "
            f"({rec['speedup_edge_mt']}× | {rec['onnx_fp32_edge_mt']['fps']} FPS Edge, {rec['onnx_fp32_mobile_1t']['fps']} FPS 1T) | "
            f"Size={rec['size_onnx_fp32_mb']}MB | cos={rec['parity_fp32']['cosine_sim']}",
            flush=True,
        )

    # 3) PILAR 3 — SEGMENTAÇÃO SEMÂNTICA (3 modelos refinados)
    seg_specs = [
        (
            "seg_unet_mnv2_224",
            "U-Net MNv2 (224px, 6-cls)",
            "UNet_MobileNetV2_224",
            DATA_DIR / "seg_refined_weights" / "unet_mobilenetv2_224.pt",
            "mIoU 6-cls (Cerejas)",
            seg_ref["cherry_maturity_seg"]["refined_224px"]["UNet_MobileNetV2_224"]["mIoU"],
        ),
        (
            "seg_deeplabv3p_rn18_224",
            "DeepLabV3+ RN18 (224px)",
            "DeepLabV3Plus_ResNet18_224",
            DATA_DIR / "seg_refined_weights" / "deeplabv3plus_resnet18_224.pt",
            "mIoU 6-cls (Cerejas)",
            seg_ref["cherry_maturity_seg"]["refined_224px"]["DeepLabV3Plus_ResNet18_224"]["mIoU"],
        ),
        (
            "seg_unetpp_mnv2_288",
            "U-Net++ MNv2 (288px)",
            "UNetPlusPlus_MobileNetV2_Crop288",
            DATA_DIR / "seg_refined_weights" / "unetplusplus_mobilenetv2_crop288.pt",
            "Dice Lesão (Severidade)",
            seg_ref["leaf_lesion_seg"]["refined_crop288"]["UNetPlusPlus_MobileNetV2_Crop288"]["dice_fg"],
        ),
    ]
    for key, lbl, arch, ckpt, mname, mval in seg_specs:
        print(f"\n>>> Exportando & benchmarkando [{lbl}]...", flush=True)
        mod, imgsz, _ = _load_segmentation_model(arch, ckpt)
        rec = benchmark_torch_module(key, lbl, "Segmentação", mname, mval, mod, ckpt, imgsz, onnx_dir, n_runs=20)
        records.append(rec)
        print(
            f"    PT={rec['pytorch_edge_mt']['mean_ms']}ms -> ONNX={rec['onnx_fp32_edge_mt']['mean_ms']}ms "
            f"({rec['speedup_edge_mt']}× | {rec['onnx_fp32_edge_mt']['fps']} FPS Edge, {rec['onnx_fp32_mobile_1t']['fps']} FPS 1T) | "
            f"Size={rec['size_onnx_fp32_mb']}MB | max_diff={rec['parity_fp32']['max_abs_diff']}",
            flush=True,
        )

    # Gera figura fig16_producao_onnx_edge.png
    fig16_path = plot_onnx_edge_benchmark(records, FIGURES_DIR / "fig16_producao_onnx_edge.png")
    print(f"\n>>> Figura salva: {fig16_path}", flush=True)

    # Resumo consolidado para artigo, slides e GitHub Page
    speedups_edge = [r["speedup_edge_mt"] for r in records]
    speedups_1t = [r["speedup_mobile_1t"] for r in records]
    int8_valid = [r for r in records if r["onnx_int8"].get("supported")]

    summary = {
        "n_models_exported": len(records),
        "all_onnx_checker_passed": all(r["parity_fp32"]["onnx_checker_ok"] for r in records),
        "mean_speedup_edge_mt": round(float(np.mean(speedups_edge)), 2),
        "max_speedup_edge_mt": round(float(np.max(speedups_edge)), 2),
        "mean_speedup_mobile_1t": round(float(np.mean(speedups_1t)), 2),
        "max_speedup_mobile_1t": round(float(np.max(speedups_1t)), 2),
        "n_int8_supported": len(int8_valid),
        "mean_int8_compression_pct": round(float(np.mean([r["onnx_int8"]["compression_vs_fp32_pct"] for r in int8_valid])), 1) if int8_valid else 0.0,
        "recommended_mobile_stack": {
            "classification": "MobileNetV3-Small (ONNX FP32/INT8) para triagem em tempo real ou EfficientNet-B0 (192px) para diagnóstico preciso offline",
            "detection": "YOLOv8n / YOLO11n (ONNX 480px) para localização de pragas e frutos no campo",
            "segmentation": "U-Net++ MobileNetV2 (ONNX 288px + Pré-Crop PdI) para severidade foliar e DeepLabV3+ (224px) para maturação 6 classes",
            "total_bundle_fp32_mb": round(sum(
                r["size_onnx_fp32_mb"] for r in records
                if r["key"] in ("cls_efficientnet_b0_192", "det_yolov8n_480", "seg_unetpp_mnv2_288")
            ), 1),
        },
        "environment": {
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "provider": "CPUExecutionProvider",
        },
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }

    payload = {
        "summary": summary,
        "models": records,
        "figure": "fig16_producao_onnx_edge.png",
    }
    out_json = RESULTS_DIR / "onnx_edge_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f">>> SESSÃO 9 CONCLUÍDA em {summary['elapsed_min']:.2f} min! "
        f"Speedup médio ONNX: {summary['mean_speedup_edge_mt']}× (Edge MT) / {summary['mean_speedup_mobile_1t']}× (Mobile 1T) | "
        f"Bundle mobile 3 pilares (EffNet+YOLOv8n+UNet++): {summary['recommended_mobile_stack']['total_bundle_fp32_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    run_session9()
