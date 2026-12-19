import logging
from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

INPUT_PATH = Path("data/processed/credit_clean.parquet")
OUTPUT_DIR = Path("data/processed")
TARGET_COL = "inadimplente"
COLS_ATRASO = ["atraso_30_59_dias", "atraso_60_89_dias", "atraso_90_dias_mais"]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Trata os códigos 96/98 e cria novas variáveis de negócio para risco de crédito."""
    df_feat = df.copy()

    # 1. Isolar o sinal dos códigos especiais (96 e 98) antes de limpar
    mascara_codigo_especial = (df_feat[COLS_ATRASO] >= 90).any(axis=1)
    df_feat["atraso_codigo_especial"] = mascara_codigo_especial.astype(int)

    # Substitui valores >= 90 por 0 nas colunas originais para não distorcer a soma
    for col in COLS_ATRASO:
        df_feat.loc[df_feat[col] >= 90, col] = 0

    qtd_especiais = df_feat["atraso_codigo_especial"].sum()
    logging.info(f"Flag 'atraso_codigo_especial' criada ({qtd_especiais} registros sinalizados).")

    # 2. Total de atrasos reais consolidados
    df_feat["total_atrasos"] = df_feat[COLS_ATRASO].sum(axis=1)

    # 3. Flag de atraso grave (90 dias ou mais)
    df_feat["tem_atraso_grave"] = (df_feat["atraso_90_dias_mais"] > 0).astype(int)

    # 4. Renda por pessoa na família (+1 para incluir o próprio cliente e evitar divisão por zero)
    df_feat["renda_por_pessoa"] = df_feat["renda_mensal"] / (df_feat["dependentes"] + 1)

    logging.info(
        f"Feature engineering concluído. Novo shape: {df_feat.shape[0]} linhas x {df_feat.shape[1]} colunas."
    )
    return df_feat


def split_train_test(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.25,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em treino e teste mantendo a proporção da variável alvo."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    logging.info(
        f"Split concluído | Treino: {X_train.shape[0]} ({y_train.mean()*100:.2f}% inadimplentes) "
        f"| Teste: {X_test.shape[0]} ({y_test.mean()*100:.2f}% inadimplentes)"
    )
    return X_train, X_test, y_train, y_test


def run_feature_pipeline() -> None:
    """Orquestra a leitura, criação de features, divisão e salvamento em Parquet."""
    df = pd.read_parquet(INPUT_PATH)
    df_feat = create_features(df)

    # Salva o dataset completo com as novas features
    df_feat.to_parquet(OUTPUT_DIR / "credit_features.parquet", index=False)

    # Salva os splits prontos para o Módulo 4 (Modelagem)
    X_train, X_test, y_train, y_test = split_train_test(df_feat)

    X_train.to_parquet(OUTPUT_DIR / "X_train.parquet", index=False)
    X_test.to_parquet(OUTPUT_DIR / "X_test.parquet", index=False)
    y_train.to_frame().to_parquet(OUTPUT_DIR / "y_train.parquet", index=False)
    y_test.to_frame().to_parquet(OUTPUT_DIR / "y_test.parquet", index=False)

    logging.info(f"Arquivos de treino e teste salvos com sucesso em: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_feature_pipeline()