# Lista Completa de Processos — Visão Computacional e PdI na Cadeia Produtiva do Café

Este documento formaliza **todos os macroprocessos e subprocessos** executados no projeto de Processamento de Imagens (PdI) e Visão Computacional com datasets públicos de café do **Hugging Face Hub** (18 datasets catalogados; **12 datasets executados**: 7 de classificação, 3 de detecção de objetos e 2 de segmentação semântica).

---

## Fluxograma Geral do Pipeline

```mermaid
flowchart TD
    P1["P1. Levantamento Sistemático no Hugging Face Hub (18 datasets de café)"]
    P2["P2. Ingestão, Padronização RGB/Mask/BBox e Limpeza de Rótulos"]
    P3["P3. Análise Exploratória (EDA) e Auditoria de Qualidade"]
    P4["P4. Pré-processamento de PdI (CLAHE CIELAB, Redimensionamento, Normalização)"]
    P5["P5. Particionamento Estratificado e Agrupado por leaf_id (Zero Vazamento)"]
    P6A["P6A. Pilar Classificação (7 datasets): PdI-RF, PdI-SVM, MobileNetV3, ResNet18, EfficientNet-B0"]
    P6B["P6B. Pilar Detecção (3 datasets): YOLOv8n vs. YOLO11n (320px → 480px) + Curvas PR/F1"]
    P6C["P6C. Pilar Segmentação (2 datasets): PdI Otsu/Lab vs. U-Net vs. FPN vs. DeepLabV3+ vs. U-Net++ (224–288px)"]
    P7["P7. Ablações PdI (Multiespectral + CLAHE), Cross-Dataset (Zero-Shot/LODO/Few-Shot) e XAI (Grad-CAM + LOFO)"]
    P8["P8. Avaliação Quantitativa, Curvas PR/F1, Análise de Erros e Exportação ONNX/Edge (FP32 + INT8)"]
    P9["P9. Geração de Figuras Científicas, Notebook, Artigo (.docx/.md) e Slides (.pptx)"]
    P10["P10. Empacotamento Reprodutível e Verificação Final dos Entregáveis"]

    P1 --> P2 --> P3 --> P4 --> P5
    P5 --> P6A
    P5 --> P6B
    P5 --> P6C
    P6A --> P7
    P6B --> P7
    P6C --> P8
    P7 --> P8 --> P9 --> P10
```

---

## Matriz Detalhada de Macroprocessos e Subprocessos

| Código | Macroprocesso | Subprocesso | Entradas | Método / Implementação | Saídas | Critério de Validação |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P1.1** | Levantamento no Hugging Face | Busca sistemática multi-termo | API pública HF (`coffee`, `arabica`, `coffea`, `bracol`, `jmuben`, `rust`, `bean`, `cherry`) | `src/catalog.py` + consulta API REST | Lista bruta de repositórios de visão | Exclusão de datasets privados, restritos (*gated*) e fora do agro (cafeterias/OCR) |
| **P1.2** | Levantamento no Hugging Face | Inspeção de metadados e esquemas | Endpoints `/info` e `/first-rows` | Verificação de colunas (`image`, `label`, `objects`, `mask`, `bands`) | `results/catalog_datasets.json` | 100% dos datasets selecionados com esquema e splits validados |
| **P1.3** | Levantamento no Hugging Face | Deduplicação e triagem | 17 datasets candidatos | Seleção do espelho mais compacto (JMuBEN 752 MB vs. 1,75 GB) e separação de não rotulados | 13 datasets executáveis + 4 catalogados | Cobertura completa da cadeia: Folha → Lavoura → Cereja → Grão Cru → Torra |
| **P2.1** | Ingestão e Limpeza | Carregamento unificado Parquet / ImageFolder / Snapshot | IDs do Hugging Face | `datasets.load_dataset`, `streaming=True` e `snapshot_download` (`src/data_loader.py`) | Imagens RGB `uint8` + alvos padronizados | Zero arquivos corrompidos ou canais alfa/CMYK inesperados |
| **P2.2** | Ingestão e Limpeza | Padronização Parquet e prevenção de HTTP 429 | Repositórios com milhares de JPGs soltos (`turasa22`, `bracol`) | Uso de ramificações `refs/convert/parquet` (1 requisição) e seleção de bases Parquet com splits oficiais (`brainer-fp66`) | Ingestão estável sem bloqueio de rate-limit | Zero falhas HTTP 429 na replicação do pipeline |
| **P2.3** | Ingestão e Limpeza | Saneamento de erros de anotação | Rótulos do dataset brasileiro de lavoura | Unificação do erro tipográfico `'ferrugemw' -> 'ferrugem'` | 2 classes limpas (`bicho_mineiro`, `ferrugem`) | Eliminação de classe espúria antes do treino YOLO |
| **P2.4** | Ingestão e Limpeza | Conversão de *bounding boxes* COCO → YOLO | Caixas `[x, y, w, h]` em pixels | Recorte aos limites da imagem, filtragem de caixas degeneradas (`<0,4%`) e normalização `[xc, yc, w, h]` | `dataset.yaml` + arquivos `.txt` YOLO | Conferência visual com Ground Truth renderizado (`fig08_*`) |
| **P2.5** | Ingestão e Limpeza | Decodificação de tensores multiespectrais | Colunas `bands`, `bands_shape`, `bands_dtype` | Reconstrução `np.frombuffer` (`uint8`/`uint16`) e normalização para `[0, 1]` | Vetor espectral de 5 bandas + razões normalizadas | Sem `NaN`/`Inf` e descarte automático de fundo preto |
| **P3.1** | Análise Exploratória (EDA) | Auditoria de volumetria e resoluções | Todos os 13 datasets | Contagem por split, classe e faixa de resolução (`224×224` até `4000×2250`) | Estatísticas nos JSONs + `fig01_ecossistema_datasets_cafe.png` | Verificação de desbalanceamento severo entre classes |
| **P3.2** | Análise Exploratória (EDA) | Inspeção de máscaras de segmentação | Máscaras `'L'` de cerejas e lesões | Verificação de valores únicos (`[0..5]` em cerejas; `[0, 255]` em lesões) | Mapeamento exato classe↔pixel | Garantia de interpolação `INTER_NEAREST` ao redimensionar máscaras |
| **P4.1** | Pré-processamento de PdI | Padronização geométrica | Imagens de resoluções heterogêneas | `cv2.INTER_AREA` para imagens e `cv2.INTER_NEAREST` para máscaras | `128×128` (classif.), `320×320` (YOLO), `160×160` (segm.) | Preservação de proporção nas *bboxes* e integridade de rótulos pixel a pixel |
| **P4.2** | Pré-processamento de PdI | Normalização fotométrica (CLAHE em CIELAB) | Imagens RGB em iluminação de campo | Conversão RGB→CIELAB, `CLAHE(clipLimit=2.0, tileGridSize=8×8)` apenas no canal `L*` | Imagens realçadas sem distorcer matiz (`a*`, `b*`) | Avaliado por ablação controlada (`fig04` e detecção DeCafIA) |
| **P4.3** | Pré-processamento de PdI | *Data Augmentation* controlado | Split de treino apenas | Espelhamento H/V, rotação (±15° / 90°), *ColorJitter* moderado, mosaico YOLO | Maior robustez a ângulo e iluminação solar | Nunca aplicado em validação ou teste |
| **P5.1** | Particionamento | Preservação de splits oficiais | Datasets com coluna `split` (`bean_roast`, `decafia`, `cherry_maturity_seg`) | Uso estrito do conjunto `test` oficial para avaliação final | Splits reproduzíveis (`SEED=42`) | Zero vazamento entre treino e teste |
| **P5.2** | Particionamento | Amostragem e divisão estratificada 70/15/15 | Datasets sem split oficial ou massivos (`JMuBEN` 58k) | `StratifiedShuffleSplit` com teto balanceado documentado | Proporções de classe mantidas nos 3 splits | Todas as classes presentes no conjunto de teste |
| **P5.3** | Particionamento | Divisão agrupada por indivíduo (`leaf_id`) | Folhas com face adaxial e abaxial (`pg26038`) | `GroupShuffleSplit` agrupado por `leaf_id` | Mesma folha nunca aparece no treino e no teste | Elimina otimismo artificial por correlação de faces da folha |
| **P6.1** | PdI Clássico (Atributos) | Descritores de cor (RGB, HSV, CIELAB) | Imagem RGB `128×128` | Estatísticas RGB (12), histogramas HSV (32) e CIELAB + momentos (30) | 74 atributos cromáticos | Captura clorose, maturação (verde→cereja→seco) e perfil de torra |
| **P6.2** | PdI Clássico (Textura) | Textura e bordas (LBP + Sobel + Laplaciano) | Imagem em tons de cinza | LBP 8-vizinhos vetorizado (16 bins) + magnitude Sobel + variância Laplaciana (4) | 20 atributos estruturais | Diferencia rugosidade de grãos, galerias de bicho-mineiro e pústulas |
| **P6.3** | PdI Clássico (Agronomia) | Índices espectrais agronômicos | Canais RGB e HSV normalizados | `ExG`, `ExR`, `NGRDI`, `VARI` (média, DP, p10/p50/p90) + frações amarelo/verde/vermelho/escuro | 24 atributos agronômicos (total **118** atributos) | Interpretabilidade agronômica direta (`fig02_pipeline_pdi_visual.png`) |
| **P6.4** | PdI Clássico (Modelos) | Classificadores tabulares balanceados | Matriz de 118 atributos padronizada | Random Forest (200 árvores, `class_weight='balanced'`) e SVM-RBF (`StandardScaler`, `C=10`) | Métricas de teste e latência em CPU | Baseline clássico rápido e interpretável |
| **P6.5** | PdI Clássico (Segmentação) | Limiarização de Otsu + CIELAB + Morfologia | Folhas com lesão e frutos de café | Canal `a*`/croma CIELAB + Otsu automático + abertura/fechamento morfológico elíptico | Máscaras binárias sem treinamento supervisionado | Tempo de inferência sub-5 ms/imagem |
| **P7.1** | Deep Learning — Classificação | *Transfer Learning* leve (MobileNetV3-Small) | 8 datasets de classificação | Pesos ImageNet, descongelamento dos últimos 3 blocos + cabeça linear, `CrossEntropyLoss` ponderada, `AdamW`, `CosineAnnealingLR` | Melhor checkpoint por `val_f1` + métricas de teste | Foco em implantação embarcada/mobile no campo |
| **P7.2** | Deep Learning — Classificação | *Transfer Learning* residual (ResNet18) | 8 datasets de classificação | Pesos ImageNet, fine-tuning de `layer4` + `fc`, mesmo protocolo de aumento e otimização | Melhor checkpoint por `val_f1` + métricas de teste | Referência convolucional de maior capacidade |
| **P7.2b** | Deep Learning — Classificação 192px + Ensemble | EfficientNet-B0, ResNet18 estendido (`layer3+layer4`) e Ensemble Híbrido (PdI + CNNs) | Bases de campo e qualidade (`rocole_leaf`, `coffee_leaf_multi`, `rust_multispec`, `bean_quality`) | `192×192`, 12 épocas, warmup + cosseno, `label_smoothing=0.05`, TTA 4 vistas e fusão convexa calibrada em validação | `results/classification_refined.json` + `fig03b` | Zero vazamento do teste e ganho pareado sobre baseline 128px |
| **P7.3** | Deep Learning — Detecção | Detectores de estágio único (YOLOv8n vs. YOLO11n) | 3 datasets de detecção em formato YOLO | Treinamento supervisionado (8 épocas, `imgsz=320`) com pesos pré-treinados COCO | `mAP@50`, `mAP@50-95`, `P`, `R`, `AP50/classe`, latência | Comparação entre duas gerações de detectores |
| **P7.3b** | Deep Learning — Detecção 480px & Curvas PR | Lavoura BR 100% estratificada (542 imgs, 14 ép., 480px) + Curvas PR e F1×Confiança nos 3 datasets | `br_rust_miner_det` (100% da base, 37 rótulos `'ferrugemw'` limpos) + `decafia` + `agml` (480px) | `src/exp_session8_br_and_pr.py`: correção do viés de streaming sequencial, estratificação 70/15/15 por classe, treino progressivo 14 ép. (`320→480px`) e extração das curvas PR e F1 em 1.000 limiares | `detection_results.json`, `fig08_deteccao_br_rust_miner_det.png`, `fig15_curvas_pr_deteccao.png` | Comparação pareada do baseline no teste completo + calibração do limiar ótimo (`conf*`) para operação em campo |
| **P7.4** | Deep Learning — Segmentação | Arquiteturas Encoder-Decoder (U-Net vs. FPN) | 2 datasets de segmentação (`160×160`) | `U-Net (MobileNetV2)` e `FPN (ResNet18)` com perda composta `0.5·(B)CE + 0.5·DiceLoss` (8 épocas) | `mIoU`, `IoU`, `Dice`, acurácia/pixel e erro de severidade | Comparação justa em segmentação binária e multiclasse (6 níveis) |
| **P7.4b** | Deep Learning — Segmentação Cerejas 224px | Refinamento 6 classes com DeepLabV3+, descongelamento parcial e balanceamento | `cherry_maturity_seg` (`224×224`, 6 classes) | `src/exp_session6_cherry_seg.py`: `WeightedRandomSampler`, `Weighted CE + DiceLoss`, encoder parcialmente descongelado (`U-Net`, `FPN`, `DeepLabV3+`), TTA 3-vistas e Ensemble calibrado em validação | `results/segmentation_refined.json`, `fig10b_segmentacao_cerejas_224_deeplab.png`, `fig10` atualizada e checkpoints `.pt` | Resgate mensurável das classes minoritárias (`Verde` e `Cana`) e ganho de `mIoU` sobre 160px congelado |
| **P7.4c** | PdI + Deep Learning — Severidade Foliar 288px | Pré-recorte automático da folha por PdI + U-Net++ + Regressão de Severidade | `leaf_lesion_seg` (`288×288`, 50 folhas agrupadas por `leaf_id`) | `src/exp_session7_leaf_severity.py`: ROI foliar automático em CIELAB/HSV (~6–7× mais pixels sobre a folha, >99,7% retenção), `U-Net` + `U-Net++ (MobileNetV2)` com `FocalLoss + DiceLoss`, TTA 4-vistas, desprojeção para imagem completa e regressão Real vs. Estimada | `results/segmentation_refined.json`, `fig14_severidade_regressao.png`, `fig11` atualizada e checkpoints `.pt` | Comparação pareada no espaço original + $R^2$, Pearson $r$, Spearman $ho$, MAE (% da folha) e escala diagramática |
| **P8.1** | Ablações de PdI | Efeito espectral na ferrugem | Dataset multiespectral (`rust_multispec`) | SVM-RBF com: (a) só RGB, (b) só 5 bandas multiespectrais, (c) fusão RGB+Multiespectral | Tabela e `fig04` (Painel A) | Quantifica o ganho do sensoriamento multiespectral |
| **P8.2** | Ablações de PdI | Efeito do CLAHE em classificação e detecção | `bracol_leaf`, `bean_roast` e `decafia_leaf_det` | Comparação pareada Crua vs. CLAHE (mesmo split e mesma semente) | `fig04` (Painel B) + métricas em `detection_results.json` | Avalia quando realce local ajuda ou atrapalha cor absoluta (ex.: torra) |
| **P8.3** | Generalização Cross-Dataset | Transferência Zero-Shot, Multi-Source LODO e Few-Shot | 3 bases foliares independentes (`coffee_leaf_multi`, `jmuben_leaf`, `rocole_leaf`) | `src/exp_cross_dataset.py`: matriz 3×3 (`Healthy/Rust`), 4-cls Aráb↔Aráb, 3-cls Aráb↔Rob, LODO, DomainAug/CLAHE+GrayWorld, projeção 192px (S3), diagnóstico CIELAB/Wasserstein e calibração Few-Shot (5–40 fotos/cls) | `results/cross_dataset_results.json`, `fig12_cross_dataset.png`, `fig12b_domain_shift_diagnostico.png` | Zero vazamento entre domínios; avaliação pareada no split `test` alvo + validação em `all_unseen` |
| **P8.4** | Interpretabilidade (XAI) & Importância PdI | Grad-CAM / Grad-CAM++, Fidelidade e Permutation Importance | Checkpoints 192px (`ResNet18` vs. `EfficientNet-B0`) e 118 atributos nomeados de PdI em 5 estágios (folhas, cerejas e grãos) | `src/exp_gradcam.py`: mapas de ativação Grad-CAM/Grad-CAM++, curvas Deletion/Insertion AUC vs. acaso, foco espacial guiado por máscara PdI (in-domain e Zero-Shot JMuBEN), Permutation Importance (PdI-SVM e PdI-RF), Group Importance e ablação Leave-One-Family-Out (LOFO) | `results/interpretability_results.json`, `fig13_gradcam_e_importancia_pdi.png`, `fig13b_gradcam_fidelidade_e_arquiteturas.png` | Validação quantitativa de fidelidade (Ins-Del AUC vs. aleatório) e correlação de Spearman entre rankings SVM e RF |
| **P9.1** | Avaliação e Diagnóstico | Métricas quantitativas e custo-benefício | Predições no conjunto `test` intocado | Acurácia, F1-Macro, Matriz de Confusão, mAP@50/50-95, IoU, Dice, MAE de severidade (p.p.), latência (ms) | JSONs estruturados em `results/` | Avaliação completa sem cherry-picking |
| **P9.2** | Avaliação e Diagnóstico | Inspeção qualitativa e análise de erros | Amostras reais de teste | Mosaicos GT vs. Predição em detecção e segmentação + matrizes de confusão + curvas PR/F1 | `fig05`, `fig08_*`, `fig10`, `fig11`, `fig15` | Identificação visual de falsos positivos, oclusões, confusões e calibração de limiar operacional |
| **P9.3** | Produção Edge / Mobile | Exportação ONNX, compressão INT8 e benchmark de latência/FPS | 8 checkpoints reais treinados dos 3 pilares (MobileNetV3, ResNet18, EfficientNet-B0, YOLOv8n, YOLO11n, U-Net, DeepLabV3+, U-Net++) | `src/export_onnx_bench.py`: exportação ONNX (`opset=17`), `onnx.checker`, quantização dinâmica `QUInt8`, paridade numérica (`max_abs_diff`, `cosine_sim`, concordância) e benchmark `Batch=1` (CPU Edge Multi-Thread vs. Mobile 1-Thread) | `data/onnx_models/*.onnx`, `results/onnx_edge_benchmark.json`, `fig16_producao_onnx_edge.png` | 100% dos grafos validados com paridade numérica exata, speedup ONNX medido e dimensionamento real do pacote mobile (MB/FPS) |
| **P10.1** | Entregáveis e Reprodutibilidade | Automação documental e empacotamento | Resultados JSON + figuras 240 DPI | Scripts `build_process_list.py`, `build_notebook.py`, `build_article.py`, `build_presentation.py` | Notebook `.ipynb`, Artigo `.docx`/`.md`, Slides `.pptx`, `cafe_pdi_fontes.zip` | 100% dos números nos documentos extraídos automaticamente dos JSONs reais |

---

## Inventário Completo de Datasets Públicos de Café Levantados no Hugging Face

| # | Repositório Hugging Face | Tarefa | Estágio | Amostras | Classes | Status | Observação |
| :-: | :--- | :--- | :--- | ---: | :-: | :-: | :--- |
| 1 | `brainer-fp66/coffee-leaf-diseases` | Classificacao | Folha / Fitossanidade | 2.164 | 5 | **Executado** | Executado com splits oficiais train/validation/test + ablacao CLAHE. |
| 2 | `InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification` | Classificacao | Folha / Fitossanidade | 1.560 | 3 | **Executado** | Executado com amostra estratificada balanceada (ate 1.200 imgs). |
| 3 | `Project-AgML/coffee_rust_multispec_classification` | Classificacao | Folha / Multiespectral | 1.120 | 2 | **Executado** | Executado na integra com ablacao especial RGB vs. 5 bandas multiespectrais. |
| 4 | `InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification` | Classificacao | Folha / Fitossanidade | 58.549 | 5 | **Executado** | Carregado via streaming com amostra estratificada de 1.200 imgs (240/classe). |
| 5 | `InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio` | Classificacao | Fruto / Maturacao | 3.795 | 5 | **Executado** | Executado com amostra estratificada de 1.200 imagens. |
| 6 | `Project-AgML/coffee_bean_quality_classification` | Classificacao | Grao Cru / Qualidade | 464 | 9 | **Executado** | Executado na integra (464 amostras em 9 classes comerciais). |
| 7 | `InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification` | Classificacao | Grao Torrado / Torra | 1.600 | 4 | **Executado** | Executado na integra com split oficial + ablacao de pre-processamento CLAHE. |
| 8 | `turasa22/coffee-beans-2000-raw` | Classificacao | Grao Torrado / Especie+Torra | 2.000 | 16 | **Catalogado** | Catalogado; parquet referencia 2.000 JPGs externos via hf:// (sujeito a HTTP 429 anonimo; torra executada via Parquet embutido). |
| 9 | `InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec` | Deteccao | Folha / Campo | 2.315 | 3 | **Executado** | Dataset principal de deteccao fitossanitaria: comparativo YOLOv8n vs. YOLO11n + CLAHE. |
| 10 | `Project-AgML/coffee_detection` | Deteccao | Fruto / Lavoura | 3.254 | 5 | **Executado** | Amostra estratificada via streaming (450 imgs 640x480) para comparativo YOLOv8n vs. YOLO11n. |
| 11 | `InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete` | Deteccao | Folha / Lavoura (PT-BR) | 542 | 2 | **Executado** | Amostra via streaming (260 imgs redimensionadas de 4000x2250) com limpeza de rotulo. |
| 12 | `InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete` | Segmentacao | Fruto / Maturacao | 859 | 6 | **Executado** | Executado na integra (859 pares): comparativo PdI Classico vs. U-Net vs. FPN. |
| 13 | `cchery2001/pg26038-coffee-leaf-samples` | Segmentacao | Folha / Lesoes e Severidade | 183 | 2 | **Executado** | Executado na integra para segmentacao de lesoes e estimativa de severidade foliar (%). |
| 14 | `luisangelico/bracol` | Classificacao | Folha / Fitossanidade | 1.747 | 5 | **Catalogado** | Catalogado; 1.747 requisicoes individuais disparam HTTP 429 anonimo no HF (coberto por brainer-fp66 e JMuBEN em Parquet). |
| 15 | `Project-AgML/arabica_coffee_leaf_disease_classification` | Classificacao | Folha / Fitossanidade | 58.549 | 5 | **Catalogado** | Catalogado; deduplicado em favor do espelho compacto InriaXagriscienceFM/jmuben. |
| 16 | `rgautroncgiar/croppie_coffee_ug` | Deteccao | Fruto / Produtividade (CGIAR) | 8.333 | 1 | **Catalogado** | Catalogado no levantamento; foco em contagem massiva (887 MB em ZIP sem parquet direto). |
| 17 | `SamruddhK/coffee-bean-grading-dataset` | Deteccao | Grao Cru / Defeitos | 1.300 | 4 | **Catalogado** | Catalogado no levantamento; mais de 6 mil arquivos soltos no repositorio. |
| 18 | `InriaXagriscienceFM/arabica_coffee_arabicalens_coffee_leaf_with_spad_unlabeled` | Auxiliar | Folha / Clorofila (SPAD) | 425 | 0 | **Catalogado** | Catalogado; sem rotulos supervisionados para avaliacao quantitativa. |
