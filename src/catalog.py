"""Catálogo sistemático dos datasets públicos de visão computacional de café no Hugging Face Hub."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from config import RESULTS_DIR


@dataclass
class CoffeeDatasetInfo:
    key: str
    hf_id: str
    url: str
    task: str  # classificacao | deteccao | segmentacao | auxiliar
    stage: str  # Folha / Campo | Fruto / Cereja | Grao Cru | Grao Torrado
    species: str  # Arabica | Robusta | Misto
    num_samples_total: int
    num_classes: int
    classes_desc: str
    format_hf: str
    included_in_experiments: bool
    inclusion_note: str


COFFEE_DATASET_CATALOG: List[CoffeeDatasetInfo] = [
    # --- CLASSIFICAÇÃO ---
    CoffeeDatasetInfo(
        key="coffee_leaf_multi",
        hf_id="brainer-fp66/coffee-leaf-diseases",
        url="https://huggingface.co/datasets/brainer-fp66/coffee-leaf-diseases",
        task="classificacao",
        stage="Folha / Fitossanidade",
        species="Arabica + Robusta",
        num_samples_total=2164,
        num_classes=5,
        classes_desc="Healthy, Miner (Bicho-mineiro), Phoma, Red Spider Mite (Acaro), Rust (Ferrugem)",
        format_hf="Parquet (splits oficiais)",
        included_in_experiments=True,
        inclusion_note="Executado com splits oficiais train/validation/test + ablacao CLAHE.",
    ),
    CoffeeDatasetInfo(
        key="rocole_leaf",
        hf_id="InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification",
        task="classificacao",
        stage="Folha / Fitossanidade",
        species="Robusta",
        num_samples_total=1560,
        num_classes=3,
        classes_desc="Saudavel, Acaro-vermelho (Red Spider Mite), Ferrugem (Rust)",
        format_hf="Parquet",
        included_in_experiments=True,
        inclusion_note="Executado com amostra estratificada balanceada (ate 1.200 imgs).",
    ),
    CoffeeDatasetInfo(
        key="rust_multispec",
        hf_id="Project-AgML/coffee_rust_multispec_classification",
        url="https://huggingface.co/datasets/Project-AgML/coffee_rust_multispec_classification",
        task="classificacao",
        stage="Folha / Multiespectral",
        species="Arabica",
        num_samples_total=1120,
        num_classes=2,
        classes_desc="NoRust (Sem Ferrugem), Rust (Com Ferrugem) — RGB + 5 bandas espectrais",
        format_hf="Parquet (RGB + tensor 5 bandas)",
        included_in_experiments=True,
        inclusion_note="Executado na integra com ablacao especial RGB vs. 5 bandas multiespectrais.",
    ),
    CoffeeDatasetInfo(
        key="jmuben_leaf",
        hf_id="InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification",
        task="classificacao",
        stage="Folha / Fitossanidade",
        species="Arabica",
        num_samples_total=58549,
        num_classes=5,
        classes_desc="Cerscospora, Healthy, Leaf rust, Miner, Phoma",
        format_hf="Parquet (streaming)",
        included_in_experiments=True,
        inclusion_note="Carregado via streaming com amostra estratificada de 1.200 imgs (240/classe).",
    ),
    CoffeeDatasetInfo(
        key="cherry_ripening",
        hf_id="InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio",
        task="classificacao",
        stage="Fruto / Maturacao",
        species="Arabica",
        num_samples_total=3795,
        num_classes=5,
        classes_desc="Verdes, Pintones (Cana), Maduros (Cereja), Sobremaduros (Passa), Secos",
        format_hf="Parquet",
        included_in_experiments=True,
        inclusion_note="Executado com amostra estratificada de 1.200 imagens.",
    ),
    CoffeeDatasetInfo(
        key="bean_quality",
        hf_id="Project-AgML/coffee_bean_quality_classification",
        url="https://huggingface.co/datasets/Project-AgML/coffee_bean_quality_classification",
        task="classificacao",
        stage="Grao Cru / Qualidade",
        species="Misto",
        num_samples_total=464,
        num_classes=9,
        classes_desc="Peneiras/Tipos comerciais: A, AA, AAA, AB, Bits, Bulk, C, PB-I, PB-II",
        format_hf="Parquet",
        included_in_experiments=True,
        inclusion_note="Executado na integra (464 amostras em 9 classes comerciais).",
    ),
    CoffeeDatasetInfo(
        key="bean_roast",
        hf_id="InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification",
        task="classificacao",
        stage="Grao Torrado / Torra",
        species="Robusta",
        num_samples_total=1600,
        num_classes=4,
        classes_desc="Green (Cru), Light (Clara), Medium (Media), Dark (Escura)",
        format_hf="Parquet (split oficial)",
        included_in_experiments=True,
        inclusion_note="Executado na integra com split oficial + ablacao de pre-processamento CLAHE.",
    ),
    CoffeeDatasetInfo(
        key="bean_species_roast",
        hf_id="turasa22/coffee-beans-2000-raw",
        url="https://huggingface.co/datasets/turasa22/coffee-beans-2000-raw",
        task="classificacao",
        stage="Grao Torrado / Especie+Torra",
        species="Arabica + Robusta + Liberika + Ekselsa",
        num_samples_total=2000,
        num_classes=16,
        classes_desc="4 especies x 4 niveis de torra (Green/Light/Medium/Dark)",
        format_hf="Parquet com links hf:// externos (2.000 JPGs)",
        included_in_experiments=False,
        inclusion_note="Catalogado; parquet referencia 2.000 JPGs externos via hf:// (sujeito a HTTP 429 anonimo; torra executada via Parquet embutido).",
    ),
    # --- DETECÇÃO DE OBJETOS ---
    CoffeeDatasetInfo(
        key="decafia_leaf_det",
        hf_id="InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec",
        task="deteccao",
        stage="Folha / Campo",
        species="Arabica",
        num_samples_total=2315,
        num_classes=3,
        classes_desc="roya (ferrugem), coco (cochonilha/broca), minador (bicho-mineiro)",
        format_hf="Parquet (bbox COCO)",
        included_in_experiments=True,
        inclusion_note="Dataset principal de deteccao fitossanitaria: comparativo YOLOv8n vs. YOLO11n + CLAHE.",
    ),
    CoffeeDatasetInfo(
        key="agml_coffee_det",
        hf_id="Project-AgML/coffee_detection",
        url="https://huggingface.co/datasets/Project-AgML/coffee_detection",
        task="deteccao",
        stage="Fruto / Lavoura",
        species="Arabica",
        num_samples_total=3254,
        num_classes=5,
        classes_desc="unripe, ripening, ripe, spoiled, coffee_tree",
        format_hf="Parquet (streaming, bbox COCO)",
        included_in_experiments=True,
        inclusion_note="Amostra estratificada via streaming (450 imgs 640x480) para comparativo YOLOv8n vs. YOLO11n.",
    ),
    CoffeeDatasetInfo(
        key="br_rust_miner_det",
        hf_id="InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete",
        task="deteccao",
        stage="Folha / Lavoura (PT-BR)",
        species="Arabica (Brasil)",
        num_samples_total=542,
        num_classes=2,
        classes_desc="bicho_mineiro, ferrugem (unificando typo 'ferrugemw' -> 'ferrugem')",
        format_hf="Parquet (streaming, bbox COCO)",
        included_in_experiments=True,
        inclusion_note="Amostra via streaming (260 imgs redimensionadas de 4000x2250) com limpeza de rotulo.",
    ),
    # --- SEGMENTAÇÃO ---
    CoffeeDatasetInfo(
        key="cherry_maturity_seg",
        hf_id="InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete",
        task="segmentacao",
        stage="Fruto / Maturacao",
        species="Arabica",
        num_samples_total=859,
        num_classes=6,
        classes_desc="Fundo + 5 niveis de maturacao da cereja (unripe, semi-ripe, ripe, overripe, dry)",
        format_hf="Parquet (image + mask 640x640)",
        included_in_experiments=True,
        inclusion_note="Executado na integra (859 pares): comparativo PdI Classico vs. U-Net vs. FPN.",
    ),
    CoffeeDatasetInfo(
        key="leaf_lesion_seg",
        hf_id="cchery2001/pg26038-coffee-leaf-samples",
        url="https://huggingface.co/datasets/cchery2001/pg26038-coffee-leaf-samples",
        task="segmentacao",
        stage="Folha / Lesoes e Severidade",
        species="Arabica",
        num_samples_total=183,
        num_classes=2,
        classes_desc="Fundo/Folha sadia vs. Lesao foliar (roya/ferrugem e ojo/olho-de-galo)",
        format_hf="PNG + mascaras binarias + CSV",
        included_in_experiments=True,
        inclusion_note="Executado na integra para segmentacao de lesoes e estimativa de severidade foliar (%).",
    ),
    # --- CATALOGADOS (espelhos / auxiliares / nao rotulados) ---
    CoffeeDatasetInfo(
        key="bracol_leaf",
        hf_id="luisangelico/bracol",
        url="https://huggingface.co/datasets/luisangelico/bracol",
        task="classificacao",
        stage="Folha / Fitossanidade",
        species="Arabica (Brasil)",
        num_samples_total=1747,
        num_classes=5,
        classes_desc="Saudavel, Bicho-mineiro, Ferrugem, Phoma, Cercosporiose (+ severidade CSV)",
        format_hf="1.747 JPGs soltos + CSV",
        included_in_experiments=False,
        inclusion_note="Catalogado; 1.747 requisicoes individuais disparam HTTP 429 anonimo no HF (coberto por brainer-fp66 e JMuBEN em Parquet).",
    ),
    CoffeeDatasetInfo(
        key="agml_jmuben_mirror",
        hf_id="Project-AgML/arabica_coffee_leaf_disease_classification",
        url="https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification",
        task="classificacao",
        stage="Folha / Fitossanidade",
        species="Arabica",
        num_samples_total=58549,
        num_classes=5,
        classes_desc="Mesmo corpus JMuBEN de 58.549 imgs (espelho maior em disco: 1,75 GB vs. 752 MB)",
        format_hf="Parquet",
        included_in_experiments=False,
        inclusion_note="Catalogado; deduplicado em favor do espelho compacto InriaXagriscienceFM/jmuben.",
    ),
    CoffeeDatasetInfo(
        key="croppie_uganda",
        hf_id="rgautroncgiar/croppie_coffee_ug",
        url="https://huggingface.co/datasets/rgautroncgiar/croppie_coffee_ug",
        task="deteccao",
        stage="Fruto / Produtividade (CGIAR)",
        species="Arabica + Robusta",
        num_samples_total=8333,
        num_classes=1,
        classes_desc="Contagem de frutos de cafe em campo (Uganda, Alliance Bioversity & CIAT)",
        format_hf="ZIP (imagens + anotacoes)",
        included_in_experiments=False,
        inclusion_note="Catalogado no levantamento; foco em contagem massiva (887 MB em ZIP sem parquet direto).",
    ),
    CoffeeDatasetInfo(
        key="bean_grading_labelme",
        hf_id="SamruddhK/coffee-bean-grading-dataset",
        url="https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset",
        task="deteccao",
        stage="Grao Cru / Defeitos",
        species="Misto",
        num_samples_total=1300,
        num_classes=4,
        classes_desc="Grading comercial CGA, CGB, CGC, CGD com poligonos LabelMe",
        format_hf="JPG + JSON (6.164 arquivos)",
        included_in_experiments=False,
        inclusion_note="Catalogado no levantamento; mais de 6 mil arquivos soltos no repositorio.",
    ),
    CoffeeDatasetInfo(
        key="arabicalens_unlabeled",
        hf_id="InriaXagriscienceFM/arabica_coffee_arabicalens_coffee_leaf_with_spad_unlabeled",
        url="https://huggingface.co/datasets/InriaXagriscienceFM/arabica_coffee_arabicalens_coffee_leaf_with_spad_unlabeled",
        task="auxiliar",
        stage="Folha / Clorofila (SPAD)",
        species="Arabica",
        num_samples_total=425,
        num_classes=0,
        classes_desc="Imagens nao rotuladas para pre-treino auto-supervisionado",
        format_hf="Parquet",
        included_in_experiments=False,
        inclusion_note="Catalogado; sem rotulos supervisionados para avaliacao quantitativa.",
    ),
]


def save_catalog(path: Path | None = None) -> Path:
    out = path or (RESULTS_DIR / "catalog_datasets.json")
    payload = {
        "total_cataloged": len(COFFEE_DATASET_CATALOG),
        "total_executed": sum(1 for d in COFFEE_DATASET_CATALOG if d.included_in_experiments),
        "by_task": {
            t: sum(1 for d in COFFEE_DATASET_CATALOG if d.task == t and d.included_in_experiments)
            for t in ("classificacao", "deteccao", "segmentacao")
        },
        "datasets": [asdict(d) for d in COFFEE_DATASET_CATALOG],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = save_catalog()
    print(f"Catalogo salvo em {p} ({len(COFFEE_DATASET_CATALOG)} datasets mapeados).")
