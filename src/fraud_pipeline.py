"""Componentes modulares e livres de data leakage para detecção de fraudes em transações.

Implementa transformadores compatíveis com ``scikit-learn`` e funções de avaliação
focadas na classe minoritária (fraude), priorizando Recall, Precision, F1-Score e PR-AUC.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SECONDS_IN_HOUR: float = 3600.0
HOURS_IN_DAY: float = 24.0


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformador determinístico de engenharia de atributos para transações de cartão.

    Aplica transformações linha a linha (livres de estado / *stateless*) seguras contra
    vazamento de dados (*data leakage*):
    - ``log_amount``: ``np.log1p(Amount)`` para comprimir a forte assimetria à direita.
    - ``is_zero_amount``: flag binária para micro-transações de valor zero (*card testing*).
    - ``hour_sin`` e ``hour_cos``: codificação cíclica da hora relativa do dia a partir de ``Time``,
      evitando usar ``Time`` bruto acumulado (que não generaliza para janelas futuras).
    """

    def __init__(
        self,
        add_temporal_features: bool = True,
        drop_raw_columns: bool = True,
    ) -> None:
        self.add_temporal_features = add_temporal_features
        self.drop_raw_columns = drop_raw_columns
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> TransactionFeatureEngineer:
        """Valida colunas obrigatórias sem armazenar estatísticas globais do dataset."""
        self._validate_input(X)
        sample_out = self._transform_dataframe(X.iloc[:1])
        self.feature_names_out_ = list(sample_out.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Gera atributos derivados preservando índice e imutabilidade do DataFrame original."""
        self._validate_input(X)
        return self._transform_dataframe(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Retorna os nomes das colunas resultantes para integração com SHAP e Pipelines."""
        return np.asarray(self.feature_names_out_, dtype=object)

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TransactionFeatureEngineer requer um pandas.DataFrame como entrada.")
        required = {"Amount", "Time"}
        missing = required - set(X.columns)
        if missing:
            raise ValueError(f"Colunas obrigatórias ausentes no DataFrame: {sorted(missing)}")
        if (X["Amount"] < 0).any():
            raise ValueError("Coluna 'Amount' contém valores negativos inválidos para log1p.")

    def _transform_dataframe(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["log_amount"] = np.log1p(df["Amount"].to_numpy(dtype=np.float64))
        df["is_zero_amount"] = (df["Amount"] == 0.0).astype(np.float64)

        if self.add_temporal_features:
            hour_of_day = (df["Time"].to_numpy(dtype=np.float64) / SECONDS_IN_HOUR) % HOURS_IN_DAY
            angle = 2.0 * np.pi * hour_of_day / HOURS_IN_DAY
            df["hour_sin"] = np.sin(angle)
            df["hour_cos"] = np.cos(angle)

        if self.drop_raw_columns:
            df = df.drop(columns=["Amount", "Time"])

        return df


@dataclass(frozen=True)
class FraudEvaluationResult:
    """Estrutura imutável com métricas completas focadas na classe de fraude (Class=1)."""

    model_name: str
    threshold: float
    recall: float
    precision: float
    f1: float
    pr_auc: float
    roc_auc: float
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict[str, Any]:
        """Converte o resultado em dicionário pronto para consolidação em DataFrame."""
        return {
            "Modelo": self.model_name,
            "Limiar": self.threshold,
            "Recall (Fraude)": self.recall,
            "Precisão (Fraude)": self.precision,
            "F1-Score (Fraude)": self.f1,
            "PR-AUC": self.pr_auc,
            "ROC-AUC": self.roc_auc,
            "TP (Fraudes Detectadas)": self.tp,
            "FN (Fraudes Perdidas)": self.fn,
            "FP (Falsos Alarmes)": self.fp,
            "TN (Normais Corretas)": self.tn,
        }


def build_standard_pipeline(
    estimator: BaseEstimator,
    add_temporal_features: bool = True,
) -> Pipeline:
    """Constrói um Pipeline scikit-learn encapsulando Feature Engineering, StandardScaler e Modelo.

    Garante que o ``StandardScaler`` seja ajustado exclusivamente dentro dos dados de treino
    (ou de cada fold da validação cruzada), eliminando *data leakage*.
    """
    return Pipeline(
        steps=[
            (
                "features",
                TransactionFeatureEngineer(
                    add_temporal_features=add_temporal_features,
                    drop_raw_columns=True,
                ),
            ),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def evaluate_probabilities(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
) -> FraudEvaluationResult:
    """Avalia probabilidades preditas sob um limiar customizado para a classe positiva (fraude)."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"O limiar de decisão deve estar entre 0 e 1 (recebido: {threshold}).")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return FraudEvaluationResult(
        model_name=model_name,
        threshold=threshold,
        recall=float(recall_score(y_true_arr, y_pred, zero_division=0)),
        precision=float(precision_score(y_true_arr, y_pred, zero_division=0)),
        f1=float(f1_score(y_true_arr, y_pred, zero_division=0)),
        pr_auc=float(average_precision_score(y_true_arr, y_proba)),
        roc_auc=float(roc_auc_score(y_true_arr, y_proba)),
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        tn=int(tn),
    )
