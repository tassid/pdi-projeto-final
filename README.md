# Visão Computacional e Processamento de Imagens (PdI) na Cadeia Produtiva do Café

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tassid/pdi-projeto-final/blob/main/notebooks/Cafe_PdI_Colab_Demo.ipynb)

Projeto completo de **Processamento de Imagens (PdI)** e **Visão Computacional** cobrindo os três pilares — **Classificação de Imagens**, **Detecção de Objetos** e **Segmentação Semântica** — a partir de um levantamento sistemático de **todos os datasets públicos viáveis de café no Hugging Face Hub** (18 catalogados, 12 executados ponta a ponta), ao longo de toda a cadeia cafeeira: *Folha / Fitossanidade → Lavoura em Campo → Fruto / Maturação (Cereja) → Grão Cru (Qualidade) → Grão Torrado (Torra)*.

## Estrutura do Projeto

```text
cafe_pdi_projeto/
├── config.py                       # Hiperparâmetros, caminhos e semente determinística (SEED=42)
├── requirements.txt                # Dependências Python reproduzíveis
├── README.md                       # Este documento
├── LISTA_DE_PROCESSOS.md           # Lista completa de processos (10 macroprocessos, 38 subprocessos)
├── src/
│   ├── catalog.py                  # Inventário sistemático dos 17 datasets públicos de café no HF
│   ├── data_loader.py              # Ingestão padronizada, limpeza de rótulos e split sem vazamento
│   ├── pdi_features.py             # PdI clássico: CLAHE (CIELAB), HSV/Lab, LBP, Sobel, ExG/VARI, Otsu/Morfologia
│   ├── train_classification.py     # Benchmark em 7 datasets: PdI-RF, PdI-SVM, MobileNetV3, ResNet18 + ablações
│   ├── train_detection.py          # Benchmark em 3 datasets: YOLOv8n vs. YOLO11n + ablação CLAHE
│   ├── train_segmentation.py       # Benchmark em 2 datasets: PdI Clássico vs. U-Net vs. FPN + severidade foliar
│   ├── exp_session1_agml_480.py    # Sessão 1: Detecção AgML frutos em alta resolução (480px, 640 imgs)
│   ├── exp_session2_decafia_480.py # Sessão 2: Detecção DeCafIA progressivo 320→480px + CLAHE + AP50/classe
│   ├── exp_session3_classification_192.py # Sessão 3: Classificação 192px (EfficientNet-B0, ResNet18, Ensemble PdI+CNN)
│   ├── exp_cross_dataset.py        # Sessão 4: Generalização Cross-Dataset (Zero-Shot, Multi-Source LODO e Few-Shot)
│   ├── exp_gradcam.py              # Sessão 5: Interpretabilidade Visual (Grad-CAM/Grad-CAM++) + Permutation Importance PdI
│   ├── exp_session6_cherry_seg.py  # Sessão 6: Segmentação Avançada de Cerejas 6 classes (224px, DeepLabV3+, encoder parcial)
│   ├── exp_session7_leaf_severity.py # Sessão 7: Lesões Foliares (288px + Pré-Crop PdI + U-Net++) e Regressão de Severidade
│   ├── exp_session8_br_and_pr.py   # Sessão 8: Lavoura BR 100% (542 imgs, 480px) + Curvas Precision-Recall e F1×Confiança
│   ├── export_onnx_bench.py        # Sessão 9: Produção Edge/Mobile — Exportação ONNX, INT8 e Benchmark FPS/MB nos 3 Pilares
│   ├── visualize.py                # Figuras de alta resolução (240 DPI) geradas dos resultados reais
│   ├── run_all.py                  # Orquestrador ponta a ponta via CLI
│   ├── build_process_list.py       # Gera a lista de processos consolidada com métricas reais
│   ├── build_notebook.py           # Gera os Jupyter Notebooks (local e Google Colab autocontido)
│   ├── build_article.py            # Gera o artigo técnico-acadêmico (.md e .docx) estilo SBC/IEEE
│   ├── build_presentation.py       # Gera a apresentação PowerPoint (.pptx) com gráficos reais
│   └── build_gh_pages.py           # Gera a GitHub Page interativa (docs/index.html)
├── notebooks/
│   ├── cafe_pdi_pipeline_completo.ipynb
│   └── Cafe_PdI_Colab_Demo.ipynb
├── results/
│   ├── catalog_datasets.json
│   ├── classification_results.json
│   ├── classification_refined.json
│   ├── cross_dataset_results.json
│   ├── interpretability_results.json
│   ├── detection_results.json
│   ├── segmentation_results.json
│   ├── segmentation_refined.json
│   ├── onnx_edge_benchmark.json
│   ├── refinement_plan.json
│   └── figures/                    # Gráficos, matrizes de confusão e mosaicos qualitativos reais
└── deliverables/
    ├── Artigo_Visao_Computacional_Cafe_PdI.docx
    ├── Artigo_Visao_Computacional_Cafe_PdI.md
    ├── Apresentacao_Visao_Computacional_Cafe_PdI.pptx
    ├── Lista_de_Processos_Cafe_PdI.md
    └── cafe_pdi_fontes.zip
```

## Como Executar

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute o pipeline completo (ou por etapa):
   ```bash
   python -m src.run_all --stage all
   # Ou separadamente:
   python -m src.run_all --stage classification
   python -m src.run_all --stage detection
   python -m src.run_all --stage segmentation
   python -m src.run_all --stage visualize
   ```
3. Gere a lista de processos, notebook, artigo e apresentação a partir dos JSONs em `results/`:
   ```bash
   python -m src.build_process_list
   python -m src.build_notebook
   python -m src.build_article
   python -m src.build_presentation
   ```

## Datasets Públicos de Café Executados (Hugging Face Hub)

- **Classificação (7)**: `brainer-fp66/coffee-leaf-diseases`, `InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification`, `Project-AgML/coffee_rust_multispec_classification`, `InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification`, `InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio`, `Project-AgML/coffee_bean_quality_classification`, `InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification`.
- **Detecção de Objetos (3)**: `InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec`, `Project-AgML/coffee_detection`, `InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete`.
- **Segmentação Semântica (2)**: `InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete`, `cchery2001/pg26038-coffee-leaf-samples`.
