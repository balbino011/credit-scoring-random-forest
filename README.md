# 💳 Credit Scoring — Previsão de Risco de Inadimplência

Pipeline modular de Machine Learning para previsão de inadimplência em até 2 anos (Credit Scoring), construído seguindo boas práticas de Engenharia de Dados, Ciência de Dados e explicabilidade de modelos.

---

## 🎯 Objetivo do Projeto

Desenvolver um modelo capaz de estimar a probabilidade de um cliente se tornar inadimplente, utilizando uma arquitetura modular (separação entre ingestão, engenharia de variáveis, treinamento e avaliação visual) e garantindo interpretabilidade das decisões com **SHAP**.

---

## 🏗️ Arquitetura do Projeto

```text
├── data/
│   ├── raw/                  # Camada Bronze: dados brutos extraídos do Kaggle (.parquet)
│   └── processed/            # Camada Silver: dados limpos, features e splits (.parquet)
├── models/
│   └── random_forest_credit.joblib  # Modelo Random Forest treinado
├── notebooks/
│   ├── eda.ipynb                 # Análise Exploratória de Dados
│   └── model_evaluation.ipynb    # Curva ROC, trade-off de Threshold e SHAP
├── src/
│   ├── data_ingestion.py     # Módulo 1: Extração, limpeza inicial e persistência
│   ├── features.py           # Módulo 3: Feature Engineering e split estratificado
│   └── train.py              # Módulo 4: Treinamento, avaliação e serialização do modelo
├── requirements.txt
└── README.md
(Nota: os arquivos pesados em data/ e models/ são gerenciados localmente e ignorados via .gitignore).

🔄 Etapas Concluídas (Módulos 1 a 5)
Ingestão de Dados (src/data_ingestion.py):

Extração via kagglehub com separação entre camada bruta (data/raw/credit_raw.parquet) e limpa (data/processed/credit_clean.parquet).

Análise Exploratória (notebooks/eda.ipynb):

Identificação do desbalanceamento da variável alvo (inadimplente ≈ 6,7%).

Investigação de códigos especiais (96/98) nas colunas de atraso e análise de impacto de renda ausente.

Feature Engineering & Split (src/features.py):

Criação da flag atraso_codigo_especial para preservar o sinal de risco dos códigos 96/98 sem distorcer as somas.

Novas variáveis: total_atrasos, tem_atraso_grave e renda_por_pessoa.

Divisão estratificada 75% treino / 25% teste (stratify=y, random_state=42).

Treinamento & Modelagem (src/train.py):

RandomForestClassifier com class_weight="balanced" para lidar com o desbalanceamento das classes.

Controle de overfitting (max_depth=12, min_samples_leaf=20).

Salvamento do artefato em models/random_forest_credit.joblib.

Avaliação & Explicabilidade (notebooks/model_evaluation.ipynb):

Análise de ROC-AUC, PR-AUC e trade-off entre Precisão e Recall.

Definição do ponto de corte de negócio em threshold = 0.60 (priorizando proteção contra calotes com ganho de precisão frente ao padrão 0.50).

Explicabilidade global (Beeswarm Plot) e local/individual (Waterfall Plot) com SHAP.

🚀 Como Executar o Pipeline
Bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Executar as etapas do pipeline
python src/data_ingestion.py
python src/features.py
python src/train.py

Para visualizar as curvas de avaliação, matriz de confusão e gráficos SHAP, execute o notebook notebooks/model_evaluation.ipynb.
```
