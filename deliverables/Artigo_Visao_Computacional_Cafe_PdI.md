# Processamento de Imagens e Visão Computacional na Cadeia Produtiva do Café: Um Benchmark Multi-Tarefa em Classificação, Detecção de Objetos e Segmentação Semântica com Datasets Públicos do Hugging Face

**Disciplina:** Processamento de Imagens (PdI) — Prof. Pedro  
**Domínio:** Agricultura de Precisão / Cadeia Produtiva do Café (*Coffea arabica* e *Coffea canephora*)  
**Plataforma de Dados:** Hugging Face Hub (18 datasets catalogados; 12 executados)

---

## Resumo

A cafeicultura exige monitoramento contínuo da fitossanidade foliar, do ponto de maturação dos frutos e da qualidade e torra dos grãos. Este trabalho apresenta a implementação ponta a ponta, a lista estruturada de processos e a avaliação comparativa entre métodos clássicos de Processamento de Imagens (PdI) e arquiteturas de Aprendizado Profundo cobrindo os três pilares da visão computacional — classificação, detecção de objetos e segmentação semântica — a partir de um levantamento sistemático de todos os datasets públicos viáveis de café no Hugging Face Hub (18 repositórios catalogados; 12 executados experimentalmente). Na classificação (7 datasets), comparamos um vetor clássico de 118 atributos de PdI (RGB, HSV, CIELAB, LBP, gradientes e índices agronômicos ExG/ExR/NGRDI/VARI) associado a Random Forest (F1-Macro médio de 85.3%) e SVM-RBF (86.5%) contra redes pré-treinadas MobileNetV3-Small (82.2%) e ResNet18 (85.3%). Na detecção de objetos (3 datasets de campo), comparamos YOLOv8n (mAP@50 médio de 63.4%) e YOLO11n (63.1%), incluindo saneamento real de rótulos ruidosos e ablação com CLAHE em CIELAB. Na segmentação (2 datasets), contrastamos PdI clássico (CIELAB + Otsu + morfologia) com U-Net (MobileNetV2) e FPN (ResNet18) na maturação de cerejas em 6 classes (mIoU de 46.0% e 47.1%) e na segmentação de lesões foliares com cálculo de severidade (erro médio absoluto reduzido de 0.26 p.p. no PdI clássico para 0.22 p.p. com Deep Learning). Os resultados demonstram a complementaridade entre interpretabilidade e baixa latência do PdI clássico e a superioridade semântica de redes profundas em condições reais de lavoura.

**Palavras-chave:** Processamento de Imagens, Visão Computacional, Cafeicultura de Precisão, Classificação, Detecção de Objetos, Segmentação Semântica, Hugging Face, Transfer Learning, YOLO, U-Net.

---

## 1. Introdução

O Brasil lidera a produção e exportação mundial de café, cuja produtividade e qualidade na xícara são diretamente condicionadas por três gargalos visuais ao longo da cadeia produtiva: (i) diagnóstico precoce de doenças e pragas foliares — como ferrugem (*Hemileia vastatrix*), bicho-mineiro (*Leucoptera coffeella*), cercosporiose, phoma e ácaro-vermelho; (ii) monitoramento do ponto ótimo de maturação dos frutos (*verde*, *cana*, *cereja*, *passa* e *seco*) para colheita seletiva; e (iii) controle de qualidade, peneira e ponto de torra dos grãos.

Historicamente, soluções de **Processamento de Imagens (PdI)** clássico basearam-se em transformações de espaço de cor (HSV, CIELAB), índices espectrais de vegetação (*Excess Green* — ExG), descritores de textura (LBP, gradientes Sobel/Laplaciano), limiarização de Otsu e morfologia matemática. Na última década, redes neurais convolucionais (CNNs), detectores de estágio único (família YOLO) e arquiteturas *encoder-decoder* (U-Net, FPN) elevaram drasticamente o desempenho em campo. Contudo, a maioria dos estudos acadêmicos avalia apenas uma tarefa isolada sobre um único conjunto de dados.

Este artigo preenche essa lacuna ao propor e executar um **pipeline unificado, auditável e reproduzível** integrando **todos os datasets públicos viáveis de visão computacional de café disponíveis no Hugging Face Hub**, cobrindo simultaneamente **classificação (7 datasets)**, **detecção de objetos (3 datasets)** e **segmentação semântica (2 datasets)**, com formalização completa da **lista de processos** e comparação rigorosa entre **PdI clássico** e **Aprendizado Profundo**.

---

## 2. Levantamento Sistemático de Datasets de Café no Hugging Face

Foram realizadas buscas sistemáticas via API do Hugging Face Hub pelos termos `coffee`, `arabica`, `coffea`, `bracol`, `jmuben`, `coffee leaf`, `coffee bean`, `coffee cherry` e `coffee rust`, filtrando repositórios públicos de visão agrícola (excluindo bases restritas, OCR de embalagens, cafeterias e robótica). O levantamento resultou em **18 repositórios**, dos quais **12 foram executados integralmente** e 6 foram catalogados como espelhos duplicados, arquivos soltos sujeitos a rate-limit ou conjuntos não rotulados:

| Dataset (Hugging Face) | Tarefa | Estágio | Total HF | Classes | Status |
| --- | --- | --- | --- | --- | --- |
| brainer-fp66/coffee-leaf-diseases | Classificacao | Folha / Fitossanidade | 2.164 | 5 | Executado |
| InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification | Classificacao | Folha / Fitossanidade | 1.560 | 3 | Executado |
| Project-AgML/coffee_rust_multispec_classification | Classificacao | Folha / Multiespectral | 1.120 | 2 | Executado |
| InriaXagriscienceFM/arabica_coffee_jmuben_coffee_kaggle_classification | Classificacao | Folha / Fitossanidade | 58.549 | 5 | Executado |
| InriaXagriscienceFM/arabica_coffee_cherry_coffee_bean_ripening_vid_classificatio | Classificacao | Fruto / Maturacao | 3.795 | 5 | Executado |
| Project-AgML/coffee_bean_quality_classification | Classificacao | Grao Cru / Qualidade | 464 | 9 | Executado |
| InriaXagriscienceFM/robusta_coffee_coffee_bean_resized_classification | Classificacao | Grao Torrado / Torra | 1.600 | 4 | Executado |
| turasa22/coffee-beans-2000-raw | Classificacao | Grao Torrado / Especie+Torra | 2.000 | 16 | Catalogado |
| InriaXagriscienceFM/arabica_coffee_decafia_coffeeleaf_co_field_coffee_leaf_detec | Deteccao | Folha / Campo | 2.315 | 3 | Executado |
| Project-AgML/coffee_detection | Deteccao | Fruto / Lavoura | 3.254 | 5 | Executado |
| InriaXagriscienceFM/arabica_coffee_rust_and_leaf_miner_in_coffee_crop_coffe_dete | Deteccao | Folha / Lavoura (PT-BR) | 542 | 2 | Executado |
| InriaXagriscienceFM/arabica_coffee_coffee_fruit_maturity_cherry_segmentatio_dete | Segmentacao | Fruto / Maturacao | 859 | 6 | Executado |
| cchery2001/pg26038-coffee-leaf-samples | Segmentacao | Folha / Lesoes e Severidade | 183 | 2 | Executado |
| luisangelico/bracol | Classificacao | Folha / Fitossanidade | 1.747 | 5 | Catalogado |
| Project-AgML/arabica_coffee_leaf_disease_classification | Classificacao | Folha / Fitossanidade | 58.549 | 5 | Catalogado |
| rgautroncgiar/croppie_coffee_ug | Deteccao | Fruto / Produtividade (CGIAR) | 8.333 | 1 | Catalogado |
| SamruddhK/coffee-bean-grading-dataset | Deteccao | Grao Cru / Defeitos | 1.300 | 4 | Catalogado |
| InriaXagriscienceFM/arabica_coffee_arabicalens_coffee_leaf_with_spad_unlabeled | Auxiliar | Folha / Clorofila (SPAD) | 425 | 0 | Catalogado |

![Ecossistema de Datasets de Café no Hugging Face](../results/figures/fig01_ecossistema_datasets_cafe.png)

---

## 3. Metodologia e Lista de Processos

O pipeline foi estruturado em **10 macroprocessos** (detalhados integralmente em `LISTA_DE_PROCESSOS.md`):

1. **P1 — Levantamento e Auditoria no Hugging Face:** descoberta, inspeção de metadados/esquemas e deduplicação.
2. **P2 — Ingestão, Padronização e Limpeza de Dados:** conversão uniforme para RGB `uint8`; uso exclusivo de arquivos **Parquet** consolidados (incluindo `refs/convert/parquet` para evitar limites HTTP 429 em repositórios de arquivos soltos); saneamento do erro tipográfico `'ferrugemw' -> 'ferrugem'` no dataset brasileiro de lavoura; conversão COCO `[x, y, w, h]` → YOLO normalizado; decodificação binária de tensores multiespectrais de 5 bandas.
3. **P3 — Análise Exploratória (EDA):** distribuição de classes, faixas de resolução (`224×224` a `4000×2250`) e validação dos valores inteiros das máscaras (`[0..5]` e `[0, 255]`).
4. **P4 — Pré-processamento de PdI:** redimensionamento com interpolação `INTER_AREA` (imagens) e `INTER_NEAREST` (máscaras), normalização fotométrica **CLAHE no canal L\* do espaço CIELAB** e *data augmentation* geométrico/fotométrico restrito ao treino.
5. **P5 — Particionamento sem Vazamento (`SEED=42`):** preservação dos splits oficiais quando existentes, estratificação 70/15/15 nos demais e **particionamento agrupado por `leaf_id`** (`GroupShuffleSplit`) na segmentação foliar (`pg26038`) para impedir que as faces adaxial e abaxial da mesma folha apareçam em treino e teste simultaneamente.
6. **P6 — Pipeline Clássico de PdI:** extração de vetor de **118 atributos** por imagem — estatísticas RGB (12), histogramas HSV (32), histogramas e momentos CIELAB (30), Padrões Binários Locais LBP 8-vizinhos (16), magnitude de Sobel e variância Laplaciana (4) e índices agronômicos `ExG = 2g - r - b`, `ExR = 1.4r - g`, `NGRDI = (G-R)/(G+R)` e `VARI = (G-R)/(G+R-B)` mais razões cromáticas (24) — alimentando **Random Forest** (200 árvores balanceadas) e **SVM-RBF**. Na segmentação, aplicou-se limiarização automática de **Otsu** sobre canal cromático CIELAB + abertura e fechamento morfológicos.
7. **P7 — Pipeline de Aprendizado Profundo:** *transfer learning* com fine-tuning parcial em **MobileNetV3-Small** e **ResNet18** (classificação, perda `CrossEntropyLoss` ponderada pelo inverso da frequência), **YOLOv8n** vs. **YOLO11n** (detecção, 8 épocas, `imgsz=320`) e **U-Net (MobileNetV2)** vs. **FPN (ResNet18)** (segmentação, perda composta `0.5·(B)CE + 0.5·DiceLoss`, 8 épocas, `160×160`).
8. **P8 — Estudos de Ablação de PdI:** avaliação controlada de sensores multiespectrais (5 bandas vs. RGB) e do filtro CLAHE.
9. **P9 — Avaliação Quantitativa, Qualitativa e Latência:** execução sem concorrência de CPU (16 núcleos, `torch 2.8.0+cpu`), mensurando Acurácia, F1-Macro, Matrizes de Confusão, mAP@50, mAP@50-95, IoU, Dice, **MAE de Severidade Foliar (em pontos percentuais)** e latência em `ms/imagem`.
10. **P10 — Reprodutibilidade e Documentação Automática:** persistência de todos os resultados em JSON e geração automatizada de gráficos, notebook, artigo e slides.

![Etapas Clássicas de PdI aplicadas ao Café](../results/figures/fig02_pipeline_pdi_visual.png)

---

## 4. Resultados Experimentais e Discussão

### 4.1 Pilar 1 — Classificação de Imagens (7 Datasets)

A Tabela abaixo consolida o **F1-Macro no conjunto de teste** para todos os 7 datasets de classificação de café, abrangendo doenças foliares, maturação da cereja, qualidade/peneira do grão cru e torra:

| Dataset (Estágio) | Classes | Amostras (Tr/Va/Te) | PdI-RF (F1) | PdI-SVM (F1) | MobileNetV3 (F1) | ResNet18 (F1) |
| --- | --- | --- | --- | --- | --- | --- |
| Ferrugem Multiespectral (Folha) | 2 | 784/168/168 | 79.0% | 77.2% | 71.7% | 77.8% |
| Torra de Grãos (Robusta) (Grão Torrado) | 4 | 984/216/400 | 100.0% | 100.0% | 99.5% | 99.8% |
| Qualidade/Peneira Grão (Grão Cru) | 9 | 324/70/70 | 95.7% | 97.0% | 73.8% | 83.4% |
| RoCoLe (Folha Robusta) (Folha) | 3 | 630/135/135 | 51.6% | 58.9% | 61.3% | 69.0% |
| Maturação de Cerejas (Fruto) | 5 | 630/135/135 | 95.7% | 94.9% | 93.1% | 93.7% |
| Doenças Foliares (5 cls) (Folha) | 5 | 700/200/220 | 76.7% | 79.5% | 79.5% | 77.6% |
| JMuBEN (Folha Arábica) (Folha) | 5 | 630/135/135 | 98.8% | 97.9% | 96.6% | 95.9% |
| Média Geral (7 datasets) | — | — | 85.3% | 86.5% | 82.2% | 85.3% |

![Comparativo de Classificação nos 7 Datasets](../results/figures/fig03_classificacao_comparativo_geral.png)

#### Refinamento em Alta Resolução (192px, 12 Épocas): EfficientNet-B0, ResNet18 Estendido e Ensemble PdI+CNN (Sessão 3)

No refinamento de classificação em alta resolução (**Sessão 3 — 192×192 px, 12 épocas em RoCoLe e Doenças Foliares; 5–7 épocas *fast-tail* em Ferrugem Multiespectral e Qualidade/Peneira, com label smoothing 0,05 e TTA 4 vistas selecionado em validação**), avaliado em **4 bases prioritárias de campo e qualidade**, a média de F1-Macro nas 4 bases alvo (`RoCoLe`, `Doenças Foliares 5 cls`, `Ferrugem Multiespectral` e `Qualidade/Peneira Grão`) evoluiu de **77.0%** (ResNet18 128px) e **81.1%** (melhor baseline por base) para **80.2%** (ResNet18 192px), **84.5%** (EfficientNet-B0 192px) e **87.5%** no **Ensemble Híbrido (PdI + CNNs)** com pesos calibrados exclusivamente no conjunto de validação (zero vazamento do teste).

| Dataset | PdI-SVM (Base) | ResNet18 (128px) | ResNet18 (192px) | EfficientNet-B0 (192px) | Ensemble PdI+CNN | Δ vs. RN18-128 |
| --- | --- | --- | --- | --- | --- | --- |
| RoCoLe (Folha Robusta) | 58.9% | 69.0% | 72.5% | 79.0% | 82.3% | +13.2 p.p. |
| Doenças Foliares (5 cls) | 79.5% | 77.6% | 89.3% | 88.3% | 89.0% | +11.7 p.p. |
| Ferrugem Multiespectral | 77.2% | 77.8% | 73.0% | 80.3% | 80.2% | +2.5 p.p. |
| Qualidade/Peneira Grão | 97.0% | 83.4% | 85.8% | 90.2% | 98.5% | +15.1 p.p. |
| Média (4 bases alvo) | 78.1% | 77.0% | 80.2% | 84.5% | 87.5% | +10.6 p.p. |

![Classificação Avançada 192px e Ensemble PdI+CNN](../results/figures/fig03b_classificacao_192px_efficientnet_ensemble.png)

Os experimentos revelam padrões claros e cientificamente instrutivos para Processamento de Imagens:
- **Força da engenharia de atributos de PdI em problemas cromáticos e de baixa amostra:** Na média global dos 7 datasets sob orçamento realista de CPU, o vetor de 118 atributos de PdI (HSV, CIELAB, LBP, Sobel/Laplaciano e índices agronômicos ExG/ExR/NGRDI/VARI) acoplado a **SVM-RBF (86.5%)** e **Random Forest (85.3%)** foi altamente competitivo frente à **ResNet18 (85.3%)** e à **MobileNetV3-Small (82.2%)**, vencendo ou empatando em tarefas dominadas por cor e textura em ambiente controlado ou de pequena amostra — como Torra de Grãos (100,0%), Qualidade/Peneira (97,0% vs. 83,4% da ResNet18), Maturação de Cerejas (95,7% vs. 93,7%) e JMuBEN (98,8% vs. 95,9%) — com tempo de treinamento ordens de grandeza menor e latência média de apenas **5.1 ms/img** (contra **1.8 ms/img** do MobileNetV3 e **6.3 ms/img** do ResNet18).
- **Vantagem do Deep Learning em folhas sob condições reais de campo:** No dataset **RoCoLe** (folhas de café Robusta com fundo natural e iluminação não controlada), a **ResNet18 (128px)** atingiu **69,0%** de F1-Macro frente a **58,9%** do PdI-SVM (**+10,1 p.p.**) e **51,6%** do PdI-RF; no refinamento em **192px (Sessão 3)**, a combinação **EfficientNet-B0 + ResNet18-192 + PdI** ampliou ainda mais essa margem em campo (ver Tabela e Figura 3b acima), confirmando que representações convolucionais hierárquicas lidam melhor com ruído de fundo e variações geométricas severas.
- **Análise de dificuldade por dataset:** O maior desempenho ocorreu em **Torra de Grãos (Robusta)**, enquanto **Ferrugem Multiespectral** representou o maior desafio (iluminação natural heterogênea e sintomas sutis de ácaro vs. ferrugem inicial, evidenciados nas matrizes de confusão).

![Matrizes de Confusão Reais](../results/figures/fig05_matrizes_confusao_classificacao.png)

![Custo-Benefício Computacional](../results/figures/fig06_classificacao_tradeoff_latencia.png)

### 4.2 Estudos de Ablação de Processamento de Imagens (PdI)

Na ablação espectral do dataset de ferrugem multiespectral (`Project-AgML/coffee_rust_multispec_classification`), o classificador PdI-SVM obteve F1-Macro de 77.2% usando somente atributos RGB clássicos, 80.8% utilizando exclusivamente estatísticas e razões normalizadas das 5 bandas espectrais, e 80.3% na fusão RGB + Multiespectral. Esse experimento evidencia o impacto direto da engenharia de atributos espectrais em Processamento de Imagens aplicado à fitopatologia.

Na ablação de pré-processamento com equalização adaptativa **CLAHE no canal L* (CIELAB)**, observamos os seguintes efeitos pareados sobre o conjunto de teste: Torra de Grãos (Robusta) (PdI-SVM): 100.0% → 100.0% (+0.0 p.p.); Torra de Grãos (Robusta) (MobileNetV3): 99.5% → 98.5% (-1.0 p.p.); Doenças Foliares (5 cls) (PdI-SVM): 79.5% → 78.4% (-1.1 p.p.); Doenças Foliares (5 cls) (MobileNetV3): 79.5% → 79.3% (-0.3 p.p.); Detecção DeCafIA 480px (YOLOv8n mAP@50): 79.2% → 78.8% (-0.4 p.p.). O achado é particularmente instrutivo para PdI: enquanto a equalização local de luminância pode auxiliar em cenas com sombras severas no campo, em tarefas dependentes de luminância absoluta — como a classificação do grau de torra (Green/Light/Medium/Dark) — normalizar o canal L* reduz justamente o sinal fotométrico que separa torra clara, média e escura.

![Estudos de Ablação de PdI](../results/figures/fig04_classificacao_ablacoes_pdi.png)

### 4.3 Pilar 2 — Detecção de Objetos em Cafezais (3 Datasets)

A Tabela a seguir apresenta o desempenho de **YOLOv8n** e **YOLO11n** nos três datasets de detecção em lavoura (doenças foliares DeCafIA, frutos por maturação AgML e ferrugem/bicho-mineiro na lavoura brasileira):

| Dataset | Imgs (Caixas) | Classes | YOLOv8n mAP@50 | YOLOv8n mAP50-95 | YOLO11n mAP@50 | YOLO11n mAP50-95 | Latência v8/v11 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeCafIA (Doenças em Campo) | 550 (5761) | 3 | 79.2% | 57.9% | 79.0% | 57.0% | 36.8 / 38.3 ms |
| AgML Frutos por Maturação | 640 (28423) | 5 | 27.9% | 20.1% | 27.8% | 20.0% | 37.1 / 37.8 ms |
| Lavoura BR (Ferrugem/Mineiro) | 542 (3487) | 2 | 83.0% | 53.1% | 82.5% | 52.5% | 24.0 / 24.6 ms |

![Comparativo YOLOv8n vs YOLO11n](../results/figures/fig07_deteccao_comparativo_yolo.png)

Na inspeção qualitativa (`fig08_*`), nota-se que ambos os detectores compactos localizam bem lesões e frutos em primeiro plano com latência viável para processamento em campo em CPU, enquanto objetos muito pequenos, parcialmente ocluídos por folhagem densa ou em desfoque de fundo concentram a maior parte dos falsos negativos (explicando a diferença esperada entre `mAP@50` e `mAP@50-95` em 8 épocas de treinamento).

**Ablação de Resolução em Frutos Pequenos (AgML — Sessão 1):** no baseline a 320px (8 épocas, 480 imgs), o YOLOv8n/YOLO11n obteve mAP@50 de 23.5%/23.4% com alta precisão (97.3%/98.3%) mas revocação limitada (22.5%/22.8%) pelo encolhimento dos frutos. Ao elevar para **480px (10 épocas, 640 imgs)**, o desempenho avançou para mAP@50 de **27.9%** (YOLOv8n, recall 28.6%) e **27.8%** (YOLO11n, recall 26.5%).

**Refinamento DeCafIA em Alta Resolução + CLAHE e AP@50 por Doença (Sessão 2):** ampliando a base para **550 imagens anotadas** (5761 caixas, incluindo 100% do split oficial de teste anotado com 182 imagens) e adotando treinamento progressivo **320px → 480px** (7ep@320px + 4ep@480px), o mAP@50 evoluiu de 60.7%/56.1% para **79.2%** (YOLOv8n, mAP@50-95 57.9%), **79.0%** (YOLO11n, mAP@50-95 57.0%) e **78.8%** (YOLOv8n+CLAHE, mAP@50-95 57.1%). Na análise por classe, o gargalo de pústulas pequenas de ferrugem (`roya`) saltou de 34.6% para até **63.1%** (com `coco` em 86.2% e `minador` em 89.4%). Na avaliação estritamente pareada sobre as mesmas 182 imagens oficiais de teste, os checkpoints baseline 320px registraram mAP@50 de 62.9% (YOLOv8n) e 58.2% (YOLO11n), confirmando ganho real de **+16.3 p.p.** no YOLOv8n e **+20.8 p.p.** no YOLO11n. A calibração do limiar de confiança no melhor modelo (YOLOv8n) atingiu pico de F1 = **75.0%** em `conf=0.10` (P=79.6%, R=70.9%).

![Ablação de Resolução 320px vs 480px](../results/figures/fig07b_agml_resolucao_320_vs_480.png)

![Refinamento DeCafIA 480px + CLAHE e AP@50 por Doença](../results/figures/fig07c_decafia_480_clahe_por_classe.png)

![Detecção Real — DeCafIA](../results/figures/fig08_deteccao_decafia_leaf_det.png)

#### Lavoura Brasileira 100% (542 Imgs, 480px) e Curvas Precision-Recall / F1 × Confiança nos 3 Datasets (Sessão 8)

Na **Sessão 8 (Lavoura Brasileira Ampliada + Curvas Precision-Recall)**, a auditoria completa dos 3 arquivos Parquet de `br_rust_miner_det` identificou um achado metodológico crítico: o dataset original no Hugging Face encontra-se ordenado por classe, de modo que a amostragem sequencial inicial (260 imagens) continha quase exclusivamente `bicho_mineiro`, ocultando a classe `ferrugem` no teste e os rótulos tipográficos `'ferrugemw'`. Expandindo para **100% da base (542 imagens, 3487 caixas: 1245 `bicho_mineiro` + 2242 `ferrugem`)**, higienizando **37 rótulos `'ferrugemw' → 'ferrugem'` em 29 imagens** e aplicando split estratificado 70/15/15 (379/81/82), a avaliação pareada revelou que o baseline 320px/260 imgs atingia apenas **45.2%** de mAP@50 no teste completo (`ferrugem` AP@50 = 0.3%). Após o treinamento progressivo de 14 épocas em 480px, **YOLOv8n** alcançou **83.0%** de mAP@50 (`mAP@50-95` **53.1%**; `bicho_mineiro` 96.4%, `ferrugem` 69.6%) e **YOLO11n** atingiu **82.5%** (`mAP@50-95` **52.5%**; `bicho_mineiro` 95.9%, `ferrugem` 69.2%). A Tabela abaixo consolida as curvas Precision-Recall e os limiares ótimos de confiança (`conf*`) para operação em campo nos 3 datasets.

| Dataset (480px) | Modelo | mAP@50 | mAP@50-95 | F1 Ótimo | conf* Ótimo | P / R @ conf* |
| --- | --- | --- | --- | --- | --- | --- |
| DeCafIA (Doenças Campo) | YOLOv8n | 79.2% | 57.9% | 74.7% | 0.18 | 80.6% / 70.4% |
| DeCafIA (Doenças Campo) | YOLO11n | 79.0% | 57.0% | 73.0% | 0.25 | 79.0% / 69.5% |
| DeCafIA (Doenças Campo) | YOLOv8n+CLAHE | 78.8% | 57.1% | 73.6% | 0.10 | 75.3% / 73.9% |
| AgML (Frutos Maturação) | YOLOv8n | 27.9% | 20.1% | 25.8% | 0.20 | 80.3% / 27.3% |
| AgML (Frutos Maturação) | YOLO11n | 27.8% | 20.0% | 25.4% | 0.17 | 81.0% / 26.4% |
| Lavoura BR 100% (542 imgs) | YOLOv8n | 83.0% | 53.1% | 75.8% | 0.21 | 75.3% / 77.4% |
| Lavoura BR 100% (542 imgs) | YOLO11n | 82.5% | 52.5% | 77.6% | 0.19 | 75.2% / 80.7% |

![Curvas Precision-Recall e F1-Confiança nos 3 Datasets de Detecção](../results/figures/fig15_curvas_pr_deteccao.png)

![Detecção Real 480px — Lavoura Brasileira Completa (Bicho-Mineiro e Ferrugem)](../results/figures/fig08_deteccao_br_rust_miner_det.png)

### 4.4 Pilar 3 — Segmentação Semântica e Severidade Foliar (2 Datasets)

A segmentação pixel a pixel conecta diretamente o processamento de imagens à agronomia quantitativa:

| Dataset | Métrica | PdI Clássico (Otsu/Lab) | U-Net (MobileNetV2) | FPN (ResNet18) |
| --- | --- | --- | --- | --- |
| Cerejas — Maturação (859 pares) | IoU Fruto (Binário) | 22.5% | 77.8% | 71.2% |
| Cerejas — Maturação (859 pares) | Dice Fruto (Binário) | 36.8% | 87.5% | 83.2% |
| Cerejas — Maturação (6 classes) | mIoU / Macro-Dice | — (somente binário) | 46.0% / 56.3% | 47.1% / 60.5% |
| Lesões Foliares (100 folhas) | IoU / Dice Lesão | 32.1% / 48.6% | 36.6% / 53.6% | 8.1% / 14.9% |
| Lesões Foliares (Severidade) | MAE Severidade Foliar (p.p.) | 0.26 p.p. | 0.22 p.p. | 1.42 p.p. |
| Custo de Inferência (CPU) | Latência média (ms/img) | 5.0 ms | 33.2 ms | 29.4 ms |

![Comparativo de Segmentação Semântica](../results/figures/fig09_segmentacao_comparativo.png)

Os resultados evidenciam três achados centrais:
1. **Limite estrutural do PdI clássico em fundos de campo:** Embora Otsu + CIELAB + morfologia opere em poucos milissegundos e sem treinamento, variações de iluminação especular e folhagem nas imagens de cerejas elevam o erro de área para **34.18 p.p.** (Dice binário de 36.8%). Já em folhas isoladas com fundo controlado (`leaf_lesion_seg`), o PdI clássico surpreende como linha de base forte (Dice de 48.6% e MAE de severidade de **0.26 p.p.**).
2. **Salto semântico na maturação de cerejas (6 classes):** U-Net (MobileNetV2) e FPN (ResNet18) elevam o Dice binário de fruto para **87.5%** e **83.2%**, reduzem o erro de área para menos de 2 p.p. e ainda segmentam simultaneamente os **5 estágios de maturação** (FPN liderando com mIoU de **47.1%** e Macro-Dice de **60.5%**).
3. **Efeito da arquitetura em lesões minúsculas (<0,5% dos pixels):** Na base de lesões foliares (`leaf_lesion_seg`, onde pústulas de ferrugem e olho-de-galo ocupam em média apenas 0,43% da imagem), a perda binária sem peso colapsou inicialmente para fundo; após introduzir `pos_weight` adaptativo + `DiceLoss` e calibração de limiar na validação, a **U-Net (MobileNetV2)** superou o PdI clássico com **Dice de 53.6%**, **IoU de 36.6%** e **MAE de severidade de 0.22 p.p.** — evidenciando a superioridade das conexões *skip* de alta resolução da U-Net sobre a FPN (14.9%) para lesões pontuais.

![Segmentação Real — Cerejas de Café](../results/figures/fig10_segmentacao_cerejas_visuais.png)

#### Refinamento de Cerejas em 224px: DeepLabV3+, Descongelamento Parcial e Resgate das Classes Raras (Sessão 6)

No refinamento de segmentação multiclasse de cerejas (**Sessão 6 — 224×224 px**, descongelamento parcial do último estágio do encoder, amostragem balanceada `WeightedRandomSampler` priorizando as classes raras `Verde` [0,60% dos pixels] e `Cana` [0,76%], perda `Weighted CE + Multiclass Dice` e TTA 3-vistas), o melhor mIoU de 6 classes evoluiu de **47.1%** (baseline 160px congelado) para **58.3%** (Ensemble Seg 224, **+11.2 p.p.**), com mIoU nos 5 estágios de fruto atingindo **51.0%** e Dice binário de fruto em **87.4%**. O destaque agronômico foi o resgate das classes minoritárias de pré-colheita: `Cana` saltou de 0,04% (U-Net 160px) / 18,8% (FPN 160px) para **33.1%**, e `Verde` avançou de 19,4% / 26,3% para **46.0%**; a nova arquitetura **DeepLabV3+ (ResNet18)** atingiu **56.2%** de mIoU isoladamente.

| Modelo (Cerejas 6 Classes) | Res. | mIoU 6-cls | mIoU FG (5 cls) | Bin. Dice | Verde | Cana | Cereja | Passa | Seco |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net (MobileNetV2) — Base | 160px | 46.0% | 36.1% | 87.5% | 19.4% | 0.0% | 50.9% | 40.8% | 69.7% |
| FPN (ResNet18) — Base | 160px | 47.1% | 37.8% | 83.2% | 26.2% | 18.8% | 46.3% | 37.3% | 60.5% |
| U-Net (MobileNetV2) — S6 | 224px | 48.9% | 39.9% | 84.9% | 27.0% | 6.3% | 52.8% | 46.2% | 67.2% |
| FPN (ResNet18) — S6 | 224px | 55.5% | 47.6% | 86.9% | 48.0% | 26.2% | 46.4% | 49.3% | 68.3% |
| DeepLabV3+ (ResNet18) — S6 | 224px | 56.2% | 48.6% | 86.3% | 44.9% | 32.9% | 52.3% | 45.7% | 67.3% |
| Ensemble Soft-Voting — S6 | 224px | 58.3% | 51.0% | 87.4% | 46.0% | 33.1% | 54.8% | 51.6% | 69.5% |

![Segmentação Avançada de Cerejas 224px e DeepLabV3+](../results/figures/fig10b_segmentacao_cerejas_224_deeplab.png)

![Segmentação Real — Lesões Foliares](../results/figures/fig11_segmentacao_lesoes_visuais.png)

#### Refinamento de Lesões Foliares (288px + Pré-Recorte PdI + U-Net++) e Curva de Severidade Real vs. Estimada (Sessão 7)

Na segmentação de lesões foliares e quantificação de severidade (**Sessão 7 — 288×288 px + Pré-Recorte Automático da Folha por PdI + Focal/DiceLoss + U-Net++**), o diagnóstico inicial revelou que a folha ocupava apenas **9.3%** da imagem original. O pré-recorte automático por PdI (CIELAB + HSV + maior componente conexo) reteve **99.29%** dos pixels de lesão e elevou a resolução efetiva sobre a folha em **8.2×**. Reprojetando as máscaras previstas de volta para o espaço completo da imagem (avaliação 100% pareada com o baseline no teste agrupado por `leaf_id`), **UNetPlusPlus MobileNetV2 Crop288** elevou o IoU de **36.6%** para **49.8%** (**+13.2 p.p.**) e o Dice de **53.6%** para **66.5%** (**+12.9 p.p.**). Na regressão de **Severidade Foliar Real vs. Estimada** (% da área da folha afetada), o modelo atingiu **R² = 0.161**, **Pearson r = 0.545** (p=0.02907), **Spearman ρ = 0.815**, **MAE = 2.47 p.p.** e concordância de **87.5%** (±1 nível) na escala diagramática agronômica.

| Modelo (Lesões Foliares) | Res. / Crop | IoU Lesão | Dice Lesão | R² Sev. | Pearson r | Spearman ρ | MAE Foliar | Escala ±1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PdI Clássico (Base) | 224px (Inteira) | 32.1% | 48.6% | — | — | — | — | — |
| U-Net (MobileNetV2) — Base | 224px (Inteira) | 36.6% | 53.6% | — | — | — | — | — |
| PdI Clássico — Pré-Crop (S7) | 288px (Pré-Crop) | 41.9% | 59.0% | 0.031 | 0.425 | 0.643 | 3.12 p.p. | 81.2% |
| U-Net (MNv2) — Pré-Crop (S7) | 288px (Pré-Crop) | 49.0% | 65.8% | 0.148 | 0.529 | 0.815 | 2.43 p.p. | 87.5% |
| U-Net++ (MNv2) — Pré-Crop (S7) | 288px (Pré-Crop) | 49.8% | 66.5% | 0.161 | 0.545 | 0.815 | 2.47 p.p. | 87.5% |
| Ensemble U-Net+U-Net++ (S7) | 288px (Pré-Crop) | 49.3% | 66.1% | 0.147 | 0.538 | 0.815 | 2.53 p.p. | 87.5% |

![Regressão de Severidade Foliar Real vs. Estimada e U-Net++ 288px](../results/figures/fig14_severidade_regressao.png)

### 4.5 Generalização Cross-Dataset: Zero-Shot, Multi-Source (LODO) e Adaptação Few-Shot (Sessão 4)

Para avaliar a robustez real fora da distribuição (Out-of-Distribution / Domain Shift) ao implantar um modelo treinado em uma base pública em uma lavoura ou espécie nunca vista, conduzimos na Sessão 4 um experimento sistemático Cross-Dataset entre as 3 bases independentes de folhas de café: Doenças Foliares 5 cls (Arábica), JMuBEN (Arábica) e RoCoLe (Robusta em campo aberto). Avaliamos a matriz completa 3×3 (Sadia vs. Ferrugem), transferência multiclasse de 4 doenças Arábica↔Arábica e 3 classes interespécies Arábica↔Robusta, treinamento conjunto Multi-Source Leave-One-Dataset-Out (LODO) e adaptação Few-Shot (5 a 40 fotos/classe da fazenda nova).

| Modelo | In-Domain 2-cls | Zero-Shot 2-cls | Queda Δ (p.p.) | Retenção (%) | LODO 2-cls | Zero-Shot 4-cls (Aráb↔Aráb) | Zero-Shot 3-cls (Aráb↔Rob) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PdI-RF (118 attrs) | 84.9% | 51.6% | -33.3 | 60.8% | — | 23.4% | 37.1% |
| PdI-SVM (118 attrs) | 84.8% | 38.2% | -46.6 | 45.1% | 45.1% | 13.1% | 31.0% |
| PdI-SVM + CLAHE/GrayWorld | 85.6% | 42.3% | -43.2 | 49.5% | 42.4% | 17.8% | 30.6% |
| MobileNetV3-Small (128px) | 74.2% | 47.1% | -27.2 | 63.4% | 58.8% | 27.8% | 47.6% |
| ResNet18 (128px) | 90.8% | 49.8% | -41.0 | 54.8% | — | — | — |
| ResNet18 + DomainAug (128px) | 89.6% | 61.7% | -27.9 | 68.8% | 58.7% | 19.7% | 55.4% |

O melhor modelo Zero-Shot na matriz 3×3 foi ResNet18 + DomainAug (128px) com F1-Macro médio de 61.7% (retenção de 68.8%, queda de -27.9 p.p. vs. In-Domain de 89.6%). Ao combinar duas bases distintas de treino (Multi-Source LODO), MobileNetV3-Small (128px) alcançou F1-Macro Zero-Shot médio de 58.8% no 3º domínio nunca visto. O diagnóstico fotométrico CIELAB explica o gargalo: enquanto Doenças Foliares apresenta fundo uniforme em 20.3% dos pixels (L*=61.5, a*=-8.2), JMuBEN exibe folhagem altamente verde/saturada (L*=61.8, a*=-20.5) e RoCoLe opera sob luminosidade mais baixa em campo aberto (L*=51.2, a*=-17.2), gerando distâncias de Wasserstein de 0.51 (Doenças↔JMuBEN), 0.55 (Doenças↔RoCoLe) e 0.42 (JMuBEN↔RoCoLe). Na adaptação Few-Shot com embeddings congelados da ResNet18+DomainAug, o F1-Macro médio nos 6 pares cross-domain saltou de 61.7% (0-shot) para 73.9% (5 fotos/classe), 83.0% (20 fotos/classe, contra 74.8% com PdI-118) e 83.1% (40 fotos/classe). Na projeção Zero-Shot direta dos checkpoints 192px da Sessão 3: coffee_leaf_multi→jmuben_leaf (4 cls): EfficientNet-B0 192px 16.1% vs. ResNet18 192px 52.1%; coffee_leaf_multi→rocole_leaf (3 cls): EfficientNet-B0 192px 58.6% vs. ResNet18 192px 68.1%; rocole_leaf→coffee_leaf_multi (3 cls): EfficientNet-B0 192px 65.2% vs. ResNet18 192px 67.3%.

![Generalização Cross-Dataset Zero-Shot, LODO e Few-Shot](../results/figures/fig12_cross_dataset.png)

![Diagnóstico Fotométrico CIELAB e Wasserstein do Domain Shift](../results/figures/fig12b_domain_shift_diagnostico.png)

### 4.6 Interpretabilidade Visual (Grad-CAM), Auditoria de Fidelidade e Importância de Atributos de PdI (Sessão 5)

Para auditar se as redes convolucionais efetivamente baseiam suas decisões em lesões foliares, maturação da cereja e textura do grão — em vez de atalhos espúrios de fundo — conduzimos na Sessão 5 uma análise completa de Explicabilidade (XAI) combinando Grad-CAM / Grad-CAM++ nas arquiteturas 192px (ResNet18 vs. EfficientNet-B0), curvas quantitativas de fidelidade por perturbação (Deletion/Insertion AUC), auditoria espacial guiada por máscaras de PdI (in-domain e Zero-Shot JMuBEN) e Permutation Importance / ablação Leave-One-Family-Out (LOFO) nos 118 atributos nomeados do PdI clássico nos 5 estágios da cadeia do café.

#### Auditoria Quantitativa de Grad-CAM (Deletion/Insertion AUC e Foco Espacial)

| Suíte / Domínio (192px) | ResNet18 Del AUC (↓) | ResNet18 Ins AUC (↑) | ResNet18 Foco Obj. | EffNet-B0 Del AUC (↓) | EffNet-B0 Ins AUC (↑) | EffNet-B0 Foco Obj. | Enriq. Lesão (RN18 / Eff) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Doenças Foliares 5-cls (In-Domain) | 0.418 | 0.764 | 75.6% | 0.426 | 0.804 | 80.0% | 0.77× / 0.97× |
| RoCoLe Campo (In-Domain) | 0.454 | 0.688 | 95.1% | 0.402 | 0.688 | 95.2% | 0.71× / 0.55× |
| Zero-Shot JMuBEN (S4 Cross-Domain) | 0.465 | 0.588 | 88.6% | 0.422 | 0.606 | 88.7% | 1.45× / 2.07× |
| Maturação de Cerejas (5 cls) | 0.782 | 0.911 | 51.4% | 0.636 | 0.862 | 61.3% | — / — |
| Qualidade/Peneira Grão (9 cls) | 0.222 | 0.590 | 14.2% | 0.254 | 0.533 | 12.4% | — / — |

#### Importância e Ablação por Família de Atributos Clássicos de PdI (Média em 5 Estágios do Café)

| Família de Atributos PdI | Nº Atributos | F1 Isolado Médio | Group Perm. ΔF1 (p.p.) | LOFO Retreino ΔF1 (p.p.) |
| --- | --- | --- | --- | --- |
| Cor CIELAB | 30 | 80.4% | +5.1 p.p. | -0.1 p.p. |
| Cor HSV | 32 | 82.8% | +11.5 p.p. | +0.1 p.p. |
| Índices Agronômicos | 24 | 78.0% | +15.5 p.p. | -1.6 p.p. |
| Textura (LBP+Bordas) | 20 | 76.0% | +10.2 p.p. | +1.4 p.p. |
| Cor RGB | 12 | 75.8% | +2.7 p.p. | +0.4 p.p. |

Na auditoria de fidelidade média sobre as 5 suítes, o Grad-CAM da ResNet18-192 alcançou Deletion AUC de 0.468 e Insertion AUC de 0.708 (Grad-CAM++: 0.698), superando com folga a máscara aleatória (Deletion 0.592 / Insertion 0.593); a EfficientNet-B0-192 atingiu fidelidade competitiva (Deletion 0.428 / Insertion 0.699), mas apresentou desalinhamento espacial sob domain shift no Zero-Shot JMuBEN. Na base de maturação de cerejas, o refinamento em 192px elevou a ResNet18 de 93.7% para 96.8% (EfficientNet-B0: 95.3%). No PdI clássico (118 atributos), os 5 descritores individuais mais relevantes no PdI-SVM foram: LBP Textura bin 03 (+0.31 p.p.), HSV H bin 10 (+0.31 p.p.), HSV H bin 09 (+0.24 p.p.), LBP Textura bin 11 (+0.20 p.p.), HSV S bin 03 (+0.18 p.p.). Como esperado em histogramas colineares (RGB/HSV/CIELAB), a correlação individual entre SVM e Random Forest foi baixa (Spearman médio ρ=0.11, com Torra saturada em 100%), o que torna a avaliação por família (Group Permutation e LOFO) a métrica mais robusta: Cor HSV (82,8% solo), CIELAB (80,4% solo) e Índices Agronômicos (Δ 31,1 p.p. em cerejas) lideram o poder isolado, enquanto Textura (LBP+Bordas) é a família com maior contribuição não-redundante na ablação LOFO (+1,4 p.p. na média e Δ 23,0 p.p. / 92% solo na peneira de grão cru).

![Interpretabilidade Visual Grad-CAM e Top-20 Atributos de PdI](../results/figures/fig13_gradcam_e_importancia_pdi.png)

![Auditoria Quantitativa XAI: Curvas Deletion/Insertion, ResNet18 vs EfficientNet-B0 e LOFO PdI](../results/figures/fig13b_gradcam_fidelidade_e_arquiteturas.png)

### 4.7 Produção Edge/Mobile: Exportação ONNX, Compressão INT8 e Arquitetura Mobile (Sessões 9–10)

Para validar a viabilidade real de implantação em campo sem dependência de nuvem (Offline-First Edge/Mobile), a Sessão 9 exportou 8 checkpoints reais treinados nos 3 pilares do projeto (Classificação, Detecção e Segmentação) para o formato padronizado ONNX (opset 17), verificando 100% dos grafos com onnx.checker e auditando a paridade numérica exata contra o PyTorch (diferença máxima global ≤ 3.91e-03 e similaridade cosseno mínima ≥ 1.000000). Os modelos foram medidos com Batch=1 em CPU Edge Multi-Thread (estação/mini-PC rural) e em modo 1-Thread (simulando smartphone Android/iOS restrito em CPU), além de compressão dinâmica INT8 (QUInt8).

| Modelo (Resolução) | Pilar | Params | ONNX FP32 / INT8 | PyTorch (ms) | ONNX Edge (ms / FPS) | ONNX 1-Core (ms / FPS) | Speedup (MT / 1T) | Perfil Edge/Mobile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3-Small (128px) | Classificação | 1.52M | 6.1 / 1.7 MB | 6.4 | 0.7 ms (1470.6) | 0.8 ms (1260.5) | 9.41× / 7.32× | Smartphone Tempo Real (CPU 1-core) |
| ResNet18 (192px) | Classificação | 11.18M | 44.7 / 11.2 MB | 17.5 | 8.6 ms (115.8) | 29.9 ms (33.4) | 2.03× / 1.32× | Smartphone Interativo / Tablet |
| EfficientNet-B0 (192px) | Classificação | 4.01M | 16.1 / 4.4 MB | 20.1 | 4.7 ms (214.6) | 10.2 ms (98.0) | 4.31× / 2.36× | Smartphone Tempo Real (CPU 1-core) |
| YOLOv8n (480px) | Detecção | 3.01M | 12.2 / 3.3 MB | 36.2 | 18.3 ms (54.7) | 47.0 ms (21.3) | 1.98× / 1.53× | Smartphone Tempo Real (CPU 1-core) |
| YOLO11n (480px) | Detecção | 2.59M | 10.5 / 2.9 MB | 37.5 | 16.1 ms (61.9) | 43.8 ms (22.8) | 2.32× / 1.57× | Smartphone Tempo Real (CPU 1-core) |
| U-Net MNv2 (224px, 6-cls) | Segmentação | 6.63M | 26.5 / 6.8 MB | 36.5 | 16.8 ms (59.4) | 54.0 ms (18.5) | 2.17× / 1.48× | Smartphone Interativo / Tablet |
| DeepLabV3+ RN18 (224px) | Segmentação | 12.33M | 49.3 / 12.4 MB | 36.8 | 18.4 ms (54.3) | 60.5 ms (16.5) | 2.00× / 1.54× | Smartphone Interativo / Tablet |
| U-Net++ MNv2 (288px) | Segmentação | 4.29M | 17.1 / 4.5 MB | 54.3 | 20.7 ms (48.4) | 63.5 ms (15.7) | 2.63× / 1.71× | Smartphone Tempo Real (CPU 1-core) |

**Arquitetura Mobile Recomendada (Offline-First na Lavoura):** A migração para ONNX Runtime (FP32) entregou aceleração média de 3.36× em Edge (pico de 9.41× no MobileNetV3) e de 2.35× em CPU mobile 1-core (pico de 7.32×), mantendo 100% de concordância nas decisões e todos os 8 modelos acima de 15 FPS em 1-core. A quantização dinâmica INT8 (QUInt8) reduziu o tamanho em disco em 73.4% em média nos 8 modelos e preservou fidelidade em redes de convoluções padrão (ResNet18, DeepLabV3+, U-Net, YOLOv8n/11n; cosseno ≥ 0,979), mas degradou redes depthwise/Swish sem calibração (EfficientNet-B0, MobileNetV3, U-Net++), indicando que FP32/FP16 (ou PTQ estático calibrado) deve ser usado para redes depthwise em produção. Como arquitetura mobile offline-first recomendada para a cafeicultura: (1) Camada de Captura e Pré-Processamento PdI (OpenCV/C++ mobile) executa verificação de nitidez, recorte automático da folha (CIELAB/HSV) e triagem rápida; (2) Motor ONNX Runtime Mobile (NNAPI Android / CoreML iOS) embarca o pacote completo dos 3 pilares (45.4 MB em FP32 somando EfficientNet-B0 + YOLOv8n + U-Net++, todos ≥ 15 FPS em 1-core) com inferência local sem internet na lavoura e sincronização assíncrona de laudos georreferenciados (GPS + severidade + contagem de frutos).

![Produção Edge/Mobile ONNX vs PyTorch nos 3 Pilares](../results/figures/fig16_producao_onnx_edge.png)

#### Ablação de Quantização PTQ Estática QDQ INT8 no Conjunto de Teste (Sessão 10)

Na Sessão 10, executamos calibração PTQ Estática QDQ per-channel (MinMax sobre imagens reais de validação, sem vazamento do teste) em 6 modelos ONNX, reduzindo a queda média no teste de -18.8 p.p. (INT8 dinâmica) para -13.0 p.p. com compressão média de 72.3% em disco. O experimento comprovou que 4 das 6 redes — ResNet18 (+1,1 p.p., 11,3 MB, 3,6 ms Edge), U-Net++ MobileNetV2 (-0,0 p.p., 100,0% concordância, 4,7 MB, resgate integral sobre -3,1 p.p. da INT8 dinâmica), U-Net (-0,8 p.p., 7,1 MB) e DeepLabV3+ (-0,9 p.p., 12,5 MB, 8,6 ms Edge) — são imediatamente implantáveis em INT8 estático (reduzindo o pacote híbrido dos 3 pilares para 28,2–32,9 MB), enquanto classificadores com blocos Squeeze-and-Excitation + Swish/Hardswish (EfficientNet-B0, apesar do resgate de +37,3 p.p., e MobileNetV3-Small) devem operar em ONNX FP32/FP16 ou QAT.

| Modelo (Métrica de Teste) | ONNX FP32 | INT8 Dinâmica (S9) | PTQ Estática QDQ (S10) | Tamanho PTQ | Edge MT / 1-Core |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 (128px) (F1-Macro (Doenças 5-cls)) | 68.9% (6.1 MB) | 25.2% (-43.7 p.p.) | 17.9% (-51.0 p.p.) | 1.9 MB (-69%) | 1.0 ms / 1.0 ms |
| EfficientNet-B0 (192px) (F1-Macro (Doenças 5-cls)) | 89.2% (16.1 MB) | 25.5% (-63.7 p.p.) | 62.8% (-26.4 p.p.) | 4.9 MB (-70%) | 4.3 ms / 7.5 ms |
| ResNet18 (192px) (F1-Macro (Doenças 5-cls)) | 84.6% (44.7 MB) | 85.8% (+1.1 p.p.) | 85.8% (+1.1 p.p.) | 11.3 MB (-75%) | 3.6 ms / 13.2 ms |
| U-Net MNv2 (224px 6-cls) (mIoU 6-cls (Cerejas)) | 47.8% (26.5 MB) | 44.6% (-3.2 p.p.) | 46.9% (-0.8 p.p.) | 7.1 MB (-73%) | 13.1 ms / 31.9 ms |
| DeepLabV3+ (224px 6-cls) (mIoU 6-cls (Cerejas)) | 53.2% (49.3 MB) | 52.9% (-0.2 p.p.) | 52.3% (-0.9 p.p.) | 12.5 MB (-75%) | 8.6 ms / 33.2 ms |
| U-Net++ MNv2 (288px Lesão) (Dice Lesão (Pré-Crop)) | 67.3% (17.1 MB) | 64.2% (-3.1 p.p.) | 67.3% (-0.1 p.p.) | 4.7 MB (-72%) | 20.1 ms / 50.9 ms |

![Ablação PTQ Estática vs Dinâmica INT8 no Teste](../results/figures/fig16b_onnx_ptq_static_vs_dynamic.png)

---

## 5. Limitações, Ameaças à Validade e Trabalhos Futuros

- **Regime computacional:** Todos os experimentos foram executados em CPU (16 núcleos, PyTorch CPU) com 8 a 14 épocas e subamostragem estratificada nos corpora maiores (`JMuBEN` 58k, `AgML Coffee Detection` 3,2k). A habilitação de GPU CUDA permitirá treinar em resoluções maiores (`640×640`) e por 50–100 épocas, ampliando ainda mais `mAP@50-95` e `mIoU` das classes raras.
- **Domínio cruzado (*cross-dataset generalization*):** Os resultados da Sessão 4 (Seção 4.5) comprovaram queda expressiva sob *domain shift* severo entre bases de fundo controlado e campo aberto/interespécies (Arábica↔Robusta), mas mostraram mitigação efetiva com treinamento *Multi-Source (LODO)*, aumento fotométrico (*DomainAug*) e calibração *Few-Shot* (5–20 fotos rotuladas da nova lavoura).
- **Interpretabilidade, calibração, implantação Edge/Mobile e reprodutibilidade pública (Sessões 4–10):** As Seções 4.3 a 4.7 consolidaram explicabilidade visual e tabular (Grad-CAM + Permutation/LOFO), segmentação avançada em 224–288px (DeepLabV3+, U-Net++ e regressão de severidade foliar), correção integral da Lavoura BR com curvas Precision-Recall/F1×Confiança e exportação ONNX/INT8 validada para os 3 pilares. Na **Sessão 10 (encerramento do ciclo de 5h)**, os notebooks (`Cafe_PdI_Colab_Demo.ipynb` e `cafe_pdi_pipeline_completo.ipynb`) foram validados com execução integral automatizada (`nbclient`, zero erros), a consistência cruzada de todos os entregáveis foi auditada por script (`src/audit_project.py`) e a **GitHub Page interativa** foi publicada em [`https://tassid.github.io/pdi-projeto-final/`](https://tassid.github.io/pdi-projeto-final/).

---

## 6. Conclusão

Este trabalho demonstrou, de forma experimental e totalmente reproduzível, como uma arquitetura unificada de **Processamento de Imagens e Visão Computacional** consegue cobrir toda a cadeia produtiva do café utilizando **12 datasets públicos reais do Hugging Face Hub** nas tarefas de **classificação, detecção de objetos e segmentação semântica**. Ao longo de **10 sessões sistemáticas de refinamento contínuo**, o comparativo rigoroso confirmou que técnicas clássicas de PdI continuam valiosas como linha de base rápida, interpretável e eficaz em problemas cromáticos e multiespectrais (além de pré-recorte foliar e ensembles híbridos), enquanto redes profundas compactas (MobileNetV3, ResNet18, EfficientNet-B0, YOLOv8n/11n, U-Net, FPN, DeepLabV3+ e U-Net++) oferecem o salto de precisão necessário para fundos complexos de lavoura, quantificação de severidade fitossanitária e implantação mobile offline via ONNX Runtime (`≥ 15 FPS` em 1 núcleo, pacote completo de 45,4 MB). Todos os gráficos, tabelas, código-fonte, notebooks validados no Google Colab e simulador Edge estão disponíveis no portal interativo [`https://tassid.github.io/pdi-projeto-final/`](https://tassid.github.io/pdi-projeto-final/).

![Síntese Executiva Final das 10 Sessões de Melhoria Contínua](../results/figures/fig17_evolucao_5h_sintese_final.png)

---

## Referências Bibliográficas

1. ESGARIO, J. G. M.; KROHLING, R. A.; VENTURA, J. A. *Deep learning for classification and severity estimation of coffee leaf biotic stress* (BRACOL). Computers and Electronics in Agriculture, v. 169, 2020.
2. PARRAGA-ALAVA, J. et al. *RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition*. Data in Brief, v. 25, 2019.
3. JEPKOGEI, J. et al. *JMuBEN / JMuBEN2: Arabica Coffee Leaf Disease Datasets*. Mendeley Data / Hugging Face Hub, 2021.
4. GONZALEZ, R. C.; WOODS, R. E. *Processamento Digital de Imagens*. 3ª ed. Pearson, 2010.
5. HE, K. et al. *Deep Residual Learning for Image Recognition* (ResNet). CVPR, 2016.
6. HOWARD, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
7. RONNEBERGER, O.; FISCHER, P.; BROX, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI, 2015.
8. LIN, T.-Y. et al. *Feature Pyramid Networks for Object Detection* (FPN). CVPR, 2017.
9. JOCHER, G. et al. *Ultralytics YOLOv8 / YOLO11*. GitHub / Ultralytics Docs, 2023–2025.
10. JOSHI, A. et al. *AgML: An Open-Source Framework for Agricultural Machine Learning*. UC Davis / Hugging Face Hub, 2023–2026.
11. INRIA / AGRISCIENCE FM. *Curated Coffee Vision Datasets on Hugging Face Hub* (DeCafIA, RoCoLe, JMuBEN, Cherry Maturity Segmentation, Rust & Leaf Miner). Hugging Face Hub, 2025–2026.
12. CHEN, L.-C. et al. *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+). ECCV, 2018.
13. ZHOU, Z. et al. *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA/MICCAI, 2018.
14. ONNX / ONNX RUNTIME DEVELOPERS. *Open Neural Network Exchange (ONNX) & Cross-Platform High-Performance Inference Engine*. Linux Foundation AI & Data / Microsoft, 2019–2026.
