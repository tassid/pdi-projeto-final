# Visão Computacional e Processamento de Imagens (PdI) na Cadeia Produtiva do Café

[![GitHub Pages](https://img.shields.io/badge/Portal%20Interativo-GitHub%20Pages-3B2314?style=for-the-badge&logo=github)](https://tassid.github.io/pdi-projeto-final/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tassid/pdi-projeto-final/blob/main/notebooks/Cafe_PdI_Colab_Demo.ipynb)

Projeto completo e 100% reproduzível de **Processamento de Imagens (PdI)** e **Visão Computacional** cobrindo os três pilares — **Classificação de Imagens**, **Detecção de Objetos** e **Segmentação Semântica** — a partir de um levantamento sistemático dos datasets públicos viáveis de café no **Hugging Face Hub** (**18 catalogados, 12 executados ponta a ponta**), ao longo de toda a cadeia cafeeira: *Folha / Fitossanidade → Lavoura em Campo → Fruto / Maturação (Cereja) → Grão Cru (Qualidade) → Grão Torrado (Torra)*.

🌐 **Portal Interativo (GitHub Page):** [https://tassid.github.io/pdi-projeto-final/](https://tassid.github.io/pdi-projeto-final/)  
📓 **Demonstração 1-Clique no Google Colab (validada com 0 erros):** [Cafe_PdI_Colab_Demo.ipynb](https://colab.research.google.com/github/tassid/pdi-projeto-final/blob/main/notebooks/Cafe_PdI_Colab_Demo.ipynb)

## Principais Resultados Consolidados (10 Sessões de Melhoria Contínua)

| Pilar / Estudo | Dataset / Escopo | Baseline Inicial | Final Refinado | Ganho Real |
| :--- | :--- | :-: | :-: | :-: |
| **Detecção (S8)** | Lavoura BR 100% (`542` imgs, `480px`, `YOLOv8n`) | `45,2%` mAP@50 | **`83,0%` mAP@50** | **+37,8 p.p.** |
| **Detecção (S2)** | DeCafIA Campo (`550` imgs, `480px`, `YOLOv8n`) | `60,7%` mAP@50 | **`79,2%` mAP@50** | **+18,5 p.p.** |
| **Detecção (S1)** | AgML Frutos (`640` imgs, `480px`, `YOLOv8n`) | `23,5%` mAP@50 | **`27,9%` mAP@50** | **+4,4 p.p.** |
| **Classificação (S3)** | 4 bases difíceis (`192px`, Ensemble PdI+CNN) | `77,0%` F1-Macro | **`87,5%` F1-Macro** | **+10,5 p.p.** |
| **Classificação (S3)** | RoCoLe Folhas em Campo (`192px`, Ensemble) | `69,0%` F1-Macro | **`82,3%` F1-Macro** | **+13,2 p.p.** |
| **Classificação (S3)** | Doenças Foliares 5-cls (`192px`, ResNet18) | `77,6%` F1-Macro | **`89,3%` F1-Macro** | **+11,7 p.p.** |
| **Segmentação (S6)** | Cerejas 6 classes (`224px`, DeepLabV3+ / Ensemble) | `47,1%` mIoU | **`58,3%` mIoU** | **+11,2 p.p.** |
| **Segmentação (S7)** | Lesões Foliares (`288px` + Pré-Crop PdI + U-Net++) | `53,6%` Dice | **`66,5%` Dice** (`ρ=0,815`) | **+12,9 p.p.** |
| **Cross-Dataset (S4)** | Zero-Shot 3×3 → Few-Shot (`ResNet18+DomainAug`) | `38,2%` (PdI-SVM) | **`61,7%` → `83,0%` F1** | **+23,5 p.p.** |
| **XAI / PdI (S5)** | Grad-CAM (5 suítes) + 118 atributos PdI (LOFO) | Acaso `0,593` Ins | **Ins `0,708` / Del `0,468`** | **Fidelidade validada** |
| **Edge / ONNX (S9)** | 8 modelos ONNX (`opset 17`, `≥ 15 FPS` 1-core) | PyTorch CPU | **Speedup `3,36×` (até `9,41×`)** | **Bundle `45,4 MB`** |
| **Publicação (S10)** | PTQ Estática INT8 + Colab validado (`nbclient`) + GitHub Page | Pendente | **Live + 0 erros / 26 figs** | **100% auditado** |

## Estrutura do Projeto

```text
cafe_pdi_projeto/
├── config.py                       # Hiperparâmetros, caminhos e semente determinística (SEED=42)
├── requirements.txt                # Dependências Python reproduzíveis
├── README.md                       # Este documento
├── LISTA_DE_PROCESSOS.md           # Lista completa de processos (P1–P10)
├── docs/
│   ├── index.html                  # GitHub Page interativa (KPIs, abas, simulador ONNX e galeria)
│   ├── .nojekyll                   # Publicação estática direta no GitHub Pages
│   └── figures/                    # 26 figuras PNG (240 DPI) + miniaturas WebP
├── src/
│   ├── catalog.py                  # Inventário sistemático dos 18 datasets públicos de café no HF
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
│   ├── exp_session10_ptq_static.py # Sessão 10: Ablação PTQ Estática QDQ INT8 vs. Dinâmica vs. FP32 no teste intocado
│   ├── visualize.py                # Figuras de alta resolução (240 DPI, fig01–fig17) geradas dos resultados reais
│   ├── run_all.py                  # Orquestrador ponta a ponta via CLI
│   ├── build_process_list.py       # Gera a lista de processos consolidada com métricas reais
│   ├── build_notebook.py           # Gera os Jupyter Notebooks (local e Google Colab autocontido)
│   ├── build_article.py            # Gera o artigo técnico-acadêmico (.md e .docx) estilo SBC/IEEE
│   ├── build_presentation.py       # Gera a apresentação PowerPoint (.pptx) com gráficos reais
│   ├── build_gh_pages.py           # Gera a GitHub Page interativa (docs/index.html)
│   ├── package_sources.py          # Empacota códigos-fonte, notebooks e resultados em .zip
│   └── audit_project.py            # Sessão 10: Validação executável dos notebooks (nbclient) e auditoria integral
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
│   ├── onnx_ptq_static_ablation.json
│   ├── colab_validation_report.json
│   ├── final_audit_report.json
│   ├── refinement_plan.json
│   └── figures/                    # 26 gráficos, matrizes de confusão e mosaicos qualitativos reais (240 DPI)
└── deliverables/
    ├── Artigo_Visao_Computacional_Cafe_PdI.docx
    ├── Artigo_Visao_Computacional_Cafe_PdI.md
    ├── Apresentacao_Visao_Computacional_Cafe_PdI.pptx
    ├── Cafe_PdI_Colab_Demo.ipynb
    └── Lista_de_Processos_Cafe_PdI.md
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
3. Gere todos os entregáveis, a GitHub Page e rode a auditoria final:
   ```bash
   python -m src.build_process_list
   python -m src.build_notebook
   python -m src.build_article
   python -m src.build_presentation
   python -m src.build_gh_pages
   python -m src.package_sources
   python -m src.audit_project
   ```

## Datasets Públicos de Café Executados (Hugging Face Hub)

- **Classificação (7)**: `brainer-fp66/coffee-leaf-diseases`, `InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification`, `Project-AgML/coffee_rust_multispec_classification`, `InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification`, `InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio`, `Project-AgML/coffee_bean_quality_classification`, `InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification`.
- **Detecção de Objetos (3)**: `InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec`, `Project-AgML/coffee_detection`, `InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete`.
- **Segmentação Semântica (2)**: `InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete`, `cchery2001/pg26038-coffee-leaf-samples`.
