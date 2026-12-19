import logging
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Carrega as variáveis do arquivo .env (como KAGGLE_API_TOKEN) para o ambiente
load_dotenv()

# Configuração de logs para acompanhar cada etapa no terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(lev elname)s - %(message)s"
)

# Configurações da fonte no Kaggle e destino local
KAGGLE_DATASET_HANDLE = "brycecf/give-me-some-credit-dataset"
KAGGLE_FILE_NAME = "cs-training.csv"
RAW_DATA_PATH = Path("data/raw/credit_raw.parquet")
PROCESSED_DATA_PATH = Path("data/processed/credit_clean.parquet")

# Dicionário para padronização dos nomes das colunas (snake_case)
COLUMN_MAPPING = {
    "SeriousDlqin2yrs": "inadimplente",
    "RevolvingUtilizationOfUnsecuredLines": "uso_limite_credito",
    "age": "idade",
    "NumberOfTime30-59DaysPastDueNotWorse": "atraso_30_59_dias",
    "DebtRatio": "indice_endividamento",
    "MonthlyIncome": "renda_mensal",
    "NumberOfOpenCreditLinesAndLoans": "linhas_credito_abertas",
    "NumberOfTimes90DaysLate": "atraso_90_dias_mais",
    "NumberRealEstateLoansOrLines": "emprestimos_imobiliarios",
    "NumberOfTime60-89DaysPastDueNotWorse": "atraso_60_89_dias",
    "NumberOfDependents": "dependentes"
}


def check_credentials() -> None:
    """Verifica se o token do Kaggle foi carregado do .env."""
    if not os.getenv("KAGGLE_API_TOKEN"):
        logging.warning(
            "Variável KAGGLE_API_TOKEN não encontrada no .env. "
            "Tentando acesso público sem autenticação..."
        )
    else:
        logging.info("Token do Kaggle carregado com sucesso via .env.")


def extract_from_kaggle(handle: str, filename: str) -> pd.DataFrame:
    """Conecta ao Kaggle via kagglehub e carrega o arquivo CSV diretamente em DataFrame."""
    logging.info(f"Conectando ao Kaggle para carregar '{filename}' de '{handle}'...")
    
    # index_col=0 remove a coluna de índice redundante 'Unnamed: 0' na leitura
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        handle,
        filename,
        pandas_kwargs={"index_col": 0}
    )
    
    logging.info(f"Extração concluída. Dimensões iniciais: {df.shape[0]} linhas e {df.shape[1]} colunas.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica padronização de colunas, trata anomalias e valores ausentes."""
    df_clean = df.copy()

    # 1. Renomear colunas para padrão snake_case em português
    df_clean = df_clean.rename(columns=COLUMN_MAPPING)

    # 2. Remover linhas duplicadas exatas, caso existam
    duplicatas = df_clean.duplicated().sum()
    if duplicatas > 0:
        df_clean = df_clean.drop_duplicates()
        logging.info(f"Removidas {duplicatas} linhas duplicadas.")

    # 3. Corrigir idade inválida (idade <= 0)
    idades_invalidas = (df_clean["idade"] <= 0).sum()
    if idades_invalidas > 0:
        mediana_idade = df_clean.loc[df_clean["idade"] > 0, "idade"].median()
        df_clean.loc[df_clean["idade"] <= 0, "idade"] = mediana_idade
        logging.info(f"Corrigidas {idades_invalidas} idades inválidas usando a mediana ({mediana_idade}).")

    # 4. Criar flag de renda ausente antes de imputar (sinal relevante para risco de crédito)
    df_clean["renda_ausente"] = df_clean["renda_mensal"].isna().astype(int)

    # 5. Preencher valores nulos
    mediana_renda = df_clean["renda_mensal"].median()
    df_clean["renda_mensal"] = df_clean["renda_mensal"].fillna(mediana_renda)
    df_clean["dependentes"] = df_clean["dependentes"].fillna(0)

    # 6. Garantir tipagem inteira para colunas de contagem e alvo
    int_cols = [
        "inadimplente", "idade", "atraso_30_59_dias",
        "linhas_credito_abertas", "atraso_90_dias_mais",
        "emprestimos_imobiliarios", "atraso_60_89_dias", "dependentes"
    ]
    for col in int_cols:
        df_clean[col] = df_clean[col].astype(int)

    logging.info(f"Limpeza concluída. Dimensões finais: {df_clean.shape[0]} linhas e {df_clean.shape[1]} colunas.")
    return df_clean


def save_parquet(df: pd.DataFrame, filepath: Path) -> None:
    """Salva o DataFrame tratado em formato colunar Parquet."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(filepath, index=False, engine="pyarrow")
    logging.info(f"Dados salvos com sucesso em: {filepath}")


def run_ingestion() -> None:
    """Orquestra a execução completa do Módulo 1."""
    check_credentials()
    df_raw = extract_from_kaggle(KAGGLE_DATASET_HANDLE, KAGGLE_FILE_NAME)
    save_parquet(df_raw, RAW_DATA_PATH)
    df_clean = clean_data(df_raw)
    save_parquet(df_clean, PROCESSED_DATA_PATH)


if __name__ == "__main__":
    run_ingestion()