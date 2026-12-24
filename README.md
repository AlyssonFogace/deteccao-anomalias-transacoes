# Detecção de Anomalias e Fraudes em Transações de Cartão de Crédito

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB4034)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-8E44AD)](https://shap.readthedocs.io/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AlyssonFogace/deteccao-anomalias-transacoes/blob/main/deteccao_anomalias_transacoes.ipynb)

Projeto prático desenvolvido para a trilha **Santander Dados com Python e IA** da **Digital Innovation One (DIO)**, abordando engenharia de atributos, modelagem supervisionada sob desbalanceamento extremo, ajuste de limiar operacional e explicabilidade auditável com **SHAP (*SHapley Additive exPlanations*)**.

---

## 1. O Problema e Por Que o Desbalanceamento Muda a Forma de Avaliar

Em sistemas reais de meios de pagamento, transações fraudulentas são eventos raros de altíssimo impacto financeiro. Na base pública de cartões de crédito da ULB (*Université Libre de Bruxelles*), composta originalmente por **284.807 transações** ao longo de 48 horas:

- **99,8273% (`284.315`)** são transações legítimas (`Class = 0`).
- **Apenas 0,1727% (`492`)** são fraudes confirmadas (`Class = 1`) — razão aproximada de **1 fraude a cada 578 transações**.

### Por que a Acurácia engana neste cenário?
Um classificador trivial que aprove indiscriminadamente **100% das compras** ("nunca é fraude") alcançaria **99,83% de acurácia**, mas interceptaria **0% das fraudes**, gerando perda financeira integral com *chargebacks*. No experimento deste projeto, a **Regressão Logística sem balanceamento** atingiu **99,91% de acurácia**, mas deixou escapar **42,1% de todas as fraudes do conjunto de teste (`40` de `95` fraudes perdidas)**.

Por essa razão, abandonamos a acurácia global e avaliamos os modelos exclusivamente pela **classe minoritária (`Class = 1`)**:

| Métrica | O que mede na prática | Papel na decisão antifraude |
| :--- | :--- | :--- |
| **Recall (Sensibilidade)** | $\frac{TP}{TP + FN}$ — Fraudes reais interceptadas | **Métrica prioritária:** minimiza fraudes não detectadas (*Falsos Negativos*), cujo prejuízo financeiro direto supera o custo de uma confirmação via app/2FA. |
| **Precisão (Precision)** | $\frac{TP}{TP + FP}$ — Alertas que eram realmente fraude | Controla o volume de *Falsos Positivos* (bloqueios indevidos e atrito com clientes legítimos). |
| **F1-Score** | Média harmônica entre Precisão e Recall | Mede o equilíbrio pontual em um dado limiar de decisão. |
| **PR-AUC (Average Precision)** | Área sob a curva *Precision-Recall* | **Métrica global soberana** em dados desbalanceados, diferentemente do *ROC-AUC* (que fica inflado acima de `0,95` pelo volume massivo de *Verdadeiros Negativos*). |

---

## 2. Preparação dos Dados e Engenharia de Atributos

A base é carregada diretamente da URL oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem versionar o arquivo bruto (`~144 MB`, acima do limite de `100 MB` do GitHub). As variáveis `V1` a `V28` resultam de transformação PCA para preservação de privacidade, enquanto `Time` (segundos desde a 1ª transação) e `Amount` (valor monetário) estão em escala original.

![Análise Exploratória: Sazonalidade Horária e Valor](assets/eda_distribuicao_temporal_valor.png)

### Etapas executadas na preparação:
1. **Auditoria e Remoção de Duplicatas Exatas:** Identificamos e removemos **1.081 linhas idênticas** (incluindo `19` registros duplicados de fraude), consolidando **283.726 transações únicas (`473` fraudes únicas — `0,1667%`)**. Isso impede que cópias idênticas caiam simultaneamente no treino e no teste (*data leakage* otimista).
2. **Divisão Estratificada Antes da Padronização (`stratify=y`):** Separamos `80%` para treino (`226.980` amostras, `378` fraudes) e `20%` para teste (`56.746` amostras, `95` fraudes) **antes** de ajustar o `StandardScaler`, garantindo isolamento total do conjunto de teste.
3. **Transformações Matemáticas e Comportamentais (`TransactionFeatureEngineer`):**
   - `log_amount = np.log1p(Amount)`: reduz a forte assimetria à direita dos valores e evidencia a bimodalidade das fraudes (cuja mediana é **`9,82`**, menos da metade da mediana legítima de **`22,00`**, apesar da média maior de `123,87`).
   - `is_zero_amount`: flag binária para transações de valor `0,00`, capturando testes silenciosos de cartão (*zero-dollar carding probes*).
   - `hour_sin` e `hour_cos`: codificação trigonométrica cíclica da hora relativa do dia `(Time / 3600) % 24`. A EDA revelou que na madrugada (entre `02h` e `04h` relativas) a taxa de fraude atinge **1,66% — quase 10x a média global**. *(Nota técnica: como a base anonimizada não contém `card_id`, janelas sequenciais por portador não podem ser inferidas sem inventar chaves inexistentes; a sazonalidade cíclica horária extrai o sinal temporal legítimo sem overfitting ao eixo acumulado `Time`).*
   - `StandardScaler`: ajustado estritamente dentro de cada `Pipeline` / fold de validação cruzada.

---

## 3. Comparação entre os Modelos (Limiar Inicial `0.50`)

Avaliamos **6 arquiteturas em Pipeline** no mesmo conjunto de teste isolado (`56.746` transações únicas, sendo `95` fraudes):

| Modelo / Estratégia de Balanceamento | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC | ROC-AUC | Acurácia Global | TP | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest + Oversampling (`SMOTE`)** | `0,7789` | `0,7957` | `0,7872` | **`0,8093`** | **`0,9796`** | `0,9993` | 74 | 21 | 19 |
| **XGBoost (`scale_pos_weight`)** | `0,7895` | `0,7979` | **`0,7937`** | `0,8089` | `0,9752` | `0,9993` | 75 | 20 | 19 |
| **Random Forest (`class_weight='balanced'`)** | `0,7895` | `0,7500` | `0,7692` | `0,7683` | `0,9726` | `0,9992` | 75 | 20 | 25 |
| **Regressão Logística (Sem Peso — Ingênua)** | `0,5789` | **`0,8594`** | `0,6918` | `0,7065` | `0,9569` | `0,9991` | 55 | 40 | 9 |
| **Random Forest + Undersampling (`RUS`)** | `0,7895` | `0,6637` | `0,7212` | `0,6942` | `0,9764` | `0,9990` | 75 | 20 | 38 |
| **Regressão Logística (`class_weight='balanced'`)** | **`0,8737`** | `0,0562` | `0,1057` | `0,6826` | `0,9635` | `0,9752` | 83 | 12 | 1.393 |

![Comparação Curvas ROC vs Precision-Recall](assets/comparacao_curvas_roc_pr.png)

### Principais conclusões da comparação:
- **Ensembles de árvores dominam a curva Precision-Recall:** Tanto **XGBoost (`PR-AUC = 0,8089`, `F1 = 0,7937`)** quanto **Random Forest + SMOTE (`PR-AUC = 0,8093`, `F1 = 0,7872`)** detectam ~79% das fraudes no limiar padrão gerando apenas **19 falsos alarmes em mais de 56 mil transações**.
- **Undersampling vs Oversampling:** Seguindo a regra prática de testar ambos empiricamente, o `RandomUnderSampler` manteve o Recall (`78,95%`), mas **dobrou os Falsos Positivos (`38` vs `19`)** e reduziu o PR-AUC para `0,6942` por descartar informação relevante da classe normal, enquanto o `SMOTE` e o `scale_pos_weight` preservaram toda a base majoritária.
- **Limitação linear:** A Regressão Logística balanceada atinge alto Recall (`87,37%`), mas gera `1.393` falsos bloqueios (`5,62%` de precisão), inviabilizando operação direta.

---

## 4. Limiar de Decisão Escolhido (`0.50` -> `0.30`) e Explicabilidade com SHAP

Aplicamos `GridSearchCV` com `StratifiedKFold (k=3)` e critério de seleção **`refit='recall'`** nos pipelines de **Random Forest** e **XGBoost**, avaliando em seguida a redução do limiar de decisão de **`0.50` para `0.30`**:

| Modelo Otimizado (`GridSearchCV` por Recall) | Limiar | Recall (Fraude) | Precisão (Fraude) | F1-Score | PR-AUC | Fraudes Detectadas (TP) | Fraudes Perdidas (FN) | Falsos Alarmes (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Tunado** (`max_depth=6, n_estimators=100`) | `0,50` | `0,8105` | `0,3949` | `0,5310` | `0,7334` | 77 / 95 | 18 | 118 |
| **Random Forest Tunado** (`max_depth=6, n_estimators=100`) | **`0,30`** | **`0,8526`** | `0,0993` | `0,1778` | `0,7334` | **81 / 95** | **14** | 735 |
| **XGBoost Tunado** (`max_depth=4, lr=0.05, spw=299.74`) | `0,50` | `0,8105` | `0,5274` | `0,6390` | **`0,7572`** | 77 / 95 | 18 | 69 |
| **XGBoost Tunado** (`max_depth=4, lr=0.05, spw=299.74`) | **`0,30`** | **`0,8526`** | **`0,3491`** | **`0,4954`** | **`0,7572`** | **81 / 95** | **14** | **151** |

![Trade-off de Limiar de Decisão](assets/otimizacao_limiar_decisao.png)

![Matrizes de Confusão 0.50 vs 0.30](assets/matrizes_confusao_limiares.png)

### Justificativa do Limiar `0.30` no XGBoost Tunado:
- Baixar o limiar de `0.50` para **`0.30`** elevou o **Recall de `81,05%` para `85,26%`** (reduzindo as fraudes perdidas de `40` no baseline ingênuo para apenas **`14`**).
- Para o mesmo Recall de `85,26%`, o **XGBoost Tunado gerou quase 5x menos falsos positivos (`151` FP vs `735` FP do Random Forest Tunado)** e **9x menos que a Regressão Logística Balanceada (`1.393` FP)**.
- **Arquitetura Operacional Recomendada:** Em produção bancária, transações com probabilidade `>= 0.75` sofrem bloqueio imediato, enquanto a faixa intermediária `0.30 <= p < 0.75` aciona *step-up authentication* (confirmação biométrica/push no aplicativo), capturando `85,3%` das fraudes sem bloquear clientes legítimos desnecessariamente.

### O que o SHAP mostrou?

![SHAP Summary Plot Global](assets/shap_importancia_global.png)

![SHAP Waterfall Explicação Individual](assets/shap_explicacao_local_waterfall.png)

1. **Assinatura Global de Risco (`Summary Plot`):** As variáveis **`V14`** (`35,36%` do ganho total de informação), **`V10`** (`9,71%`), **`V12`** (`4,68%`), **`V8`** (`3,87%`) e **`V4`** (`3,81%`) governam as decisões do modelo. Valores fortemente **negativos** em `V14`, `V12` e `V10` combinados a valores **positivos elevados** em `V4` deslocam intensamente o log-odds a favor da classe de fraude.
2. **Explicação Auditável por Transação (`Waterfall Plot`):** Na auditoria individual da **Transação `#534`** (uma fraude real ocorrida à meia-noite com **`Amount = $ 0,00`** — clássico *card testing* de validação de cartão clonado), o modelo atribuiu **99,89% de probabilidade de fraude**, explicando quantitativamente a contribuição exata de cada componente (`V14`, `V4`, `V12`, `V10`) para o bloqueio.

---

## 5. O Que Mudamos e Evoluímos em Relação à Aula da Expert

1. **Eliminação Estrita de *Data Leakage* na Padronização e Deduplicação:**
   - Removemos **1.081 duplicatas exatas** (`19` delas fraudes) antes da modelagem e executamos o `train_test_split(..., stratify=y)` **antes** do `StandardScaler`, encapsulando pré-processamento e modelo dentro de `Pipeline` / `ImbPipeline` desde o primeiro experimento.
2. **Engenharia de Atributos Comportamentais e Temporais:**
   - Além do `np.log1p(Amount)`, criamos a flag de micro-transação zero (`is_zero_amount`) e a codificação cíclica horária (`hour_sin`, `hour_cos`), substituindo a coluna `Time` acumulada (que não generalizaria para dias futuros).
3. **Comparação Empírica Completa de Balanceamento (`RUS` vs `SMOTE` vs Pesos):**
   - Implementamos pipelines `imbalanced-learn` para testar **Undersampling** e **Oversampling (`SMOTE`)** exclusivamente dentro dos folds de treino, comprovando empiricamente a superioridade de `SMOTE` e `scale_pos_weight` em **PR-AUC**.
4. **Random Forest e XGBoost levados ao `GridSearchCV` + Ajuste de Limiar:**
   - Expandimos o `GridSearchCV` (`refit='recall'`) para ambos os ensembles de árvores e comparamos as matrizes de confusão em `0.50` e `0.30`, além de mapear a curva contínua de *trade-off* (`0.05` a `0.95`).
5. **Modularização de Engenharia de Software e Testes Automatizados (`pytest`):**
   - Além do notebook `100%` autocontido (compatível diretamente com Google Colab), estruturamos o pacote modular [`src/fraud_pipeline.py`](src/fraud_pipeline.py) tipado com *Type Hints* e validado por testes automatizados em [`tests/test_fraud_pipeline.py`](tests/test_fraud_pipeline.py) garantindo ausência de vazamento de dados e integridade do pipeline `XGBoost + SHAP`.

---

## Estrutura do Repositório

```text
.
├── deteccao_anomalias_transacoes.ipynb   # Notebook completo com todas as saídas, tabelas e gráficos salvos
├── assets/                               # Visualizações exportadas em alta resolução
│   ├── eda_distribuicao_temporal_valor.png
│   ├── comparacao_curvas_roc_pr.png
│   ├── otimizacao_limiar_decisao.png
│   ├── matrizes_confusao_limiares.png
│   ├── shap_importancia_global.png
│   └── shap_explicacao_local_waterfall.png
├── src/
│   ├── __init__.py
│   └── fraud_pipeline.py                 # Transformador customizado scikit-learn e utilitários de avaliação
├── tests/
│   └── test_fraud_pipeline.py            # Testes unitários automatizados (anti-leakage, features, SHAP)
├── requirements.txt                      # Dependências reproduzíveis do projeto
├── .gitignore                            # Proteção contra upload de bases brutas (*.csv > 100 MB)
└── README.md                             # Documentação técnica e executiva do projeto
```

## Como Executar Localmente ou no Google Colab

- **Google Colab (1 clique):** Clique no badge **Open in Colab** no topo deste documento e execute `Ambiente de execução -> Executar tudo`. O dataset é lido diretamente da URL oficial do TensorFlow Storage.
- **Execução Local:**
  ```bash
  python -m venv .venv
  # Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
  pip install -r requirements.txt
  pytest -v
  jupyter notebook deteccao_anomalias_transacoes.ipynb
  ```
