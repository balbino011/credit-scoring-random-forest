import logging
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "random_forest_credit.joblib"


def load_splits():
    """Carrega os conjuntos de treino e teste salvos no Módulo 3."""
    X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    # .squeeze() converte o DataFrame de 1 coluna em uma Series do pandas
    y_train = pd.read_parquet(DATA_DIR / "y_train.parquet").squeeze()
    y_test = pd.read_parquet(DATA_DIR / "y_test.parquet").squeeze()

    logging.info(f"Dados carregados | Treino: {X_train.shape} | Teste: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Instancia e treina o modelo Random Forest com balanceamento de classes."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1  # Usa todos os núcleos do processador para treinar mais rápido
    )
    logging.info("Iniciando treinamento do Random Forest...")
    model.fit(X_train, y_train)
    logging.info("Treinamento concluído.")
    return model


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.60
) -> None:
    """Avalia o modelo no conjunto de teste usando um ponto de corte customizado."""
    # Probabilidade de pertencer à classe 1 (inadimplente)
    y_proba = model.predict_proba(X_test)[:, 1]
    # Aplica o novo threshold em vez do padrão 0.50
    y_pred = (y_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print("\n" + "=" * 50)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    print("=" * 50)

    print(f"\nRelatório de Classificação (threshold = {threshold:.2f}):")
    print(classification_report(y_test, y_pred, target_names=["Adimplente (0)", "Inadimplente (1)"]))

    print("Matriz de Confusão:")
    print(confusion_matrix(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=X_test.columns)
    importances = importances.sort_values(ascending=False)

    print("\nImportância das Variáveis (Feature Importance):")
    print(importances.mul(100).round(2).astype(str) + " %")


def save_model(model: RandomForestClassifier, path: Path) -> None:
    """Salva o modelo treinado em disco no formato .joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logging.info(f"Modelo salvo com sucesso em: {path}")


def run_training_pipeline() -> None:
    """Orquestra o pipeline completo do Módulo 4."""
    X_train, X_test, y_train, y_test = load_splits()
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    run_training_pipeline()