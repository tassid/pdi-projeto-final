"""Configurações centrais do projeto de Processamento de Imagens e Visão Computacional para Café."""

import os
from pathlib import Path

# Evita travamentos do cliente hf_xet em downloads HTTPS no Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DELIVERABLES_DIR = BASE_DIR / "deliverables"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, DELIVERABLES_DIR, NOTEBOOKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_THREADS = min(8, os.cpu_count() or 8)

# Parâmetros padronizados dos experimentos (otimizados para reprodutibilidade e rigor em CPU/GPU)
CLS_IMG_SIZE = 128
CLS_MAX_SAMPLES = 900  # Limite máximo estratificado para datasets gigantes (ex.: JMuBEN 58k)
CLS_EPOCHS_HEAD = 2
CLS_EPOCHS_FINETUNE = 4
CLS_BATCH_SIZE = 32

DET_IMG_SIZE = 320
DET_EPOCHS = 8
DET_BATCH_SIZE = 16

SEG_IMG_SIZE = 160
SEG_EPOCHS = 8
SEG_BATCH_SIZE = 16

# Paleta visual inspirada na cadeia produtiva do café (para gráficos, slides e figuras)
COFFEE_PALETTE = {
    "espresso": "#3B2314",
    "roast": "#6F4E37",
    "caramel": "#B67332",
    "cream": "#F5EFE6",
    "cherry": "#B91C1C",
    "leaf": "#2E7D32",
    "lime": "#689F38",
    "gold": "#D97706",
    "slate": "#334155",
    "muted": "#64748B",
}
