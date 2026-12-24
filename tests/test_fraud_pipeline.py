"""Testes unitários automatizados para validação do pipeline de detecção de fraudes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.fraud_pipeline import (
    TransactionFeatureEngineer,
    build_standard_pipeline,
    evaluate_probabilities,
)


def _make_synthetic_transactions(n_samples: int = 300, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "Time": rng.uniform(0, 172_792, size=n_samples),
        "V1": rng.normal(0, 1.5, size=n_samples),
        "V2": rng.normal(0, 1.2, size=n_samples),
        "V3": rng.normal(0, 1.0, size=n_samples),
        "Amount": rng.exponential(scale=85.0, size=n_samples),
    }
    data["Amount"][:5] = 0.0
    df = pd.DataFrame(data)

    y = np.zeros(n_samples, dtype=int)
    n_frauds = min(15, max(1, n_samples // 5))
    fraud_idx = rng.choice(n_samples, size=n_frauds, replace=False)
    y[fraud_idx] = 1
    df.loc[fraud_idx, "V1"] -= 3.5
    df.loc[fraud_idx, "V3"] -= 3.0
    return df, pd.Series(y, name="Class")


def test_feature_engineer_creates_expected_columns_and_drops_raw() -> None:
    X, _ = _make_synthetic_transactions(50)
    transformer = TransactionFeatureEngineer(add_temporal_features=True, drop_raw_columns=True)
    X_out = transformer.fit_transform(X)

    assert "Amount" not in X_out.columns
    assert "Time" not in X_out.columns
    for expected_col in ("log_amount", "is_zero_amount", "hour_sin", "hour_cos"):
        assert expected_col in X_out.columns

    # Verifica que hour_sin^2 + hour_cos^2 == 1 (codificação trigonométrica unitária)
    norm = np.square(X_out["hour_sin"]) + np.square(X_out["hour_cos"])
    np.testing.assert_allclose(norm, 1.0, atol=1e-7)
    np.testing.assert_allclose(X_out["log_amount"], np.log1p(X["Amount"]))


def test_feature_engineer_rejects_negative_amount() -> None:
    X, _ = _make_synthetic_transactions(10)
    X.loc[0, "Amount"] = -5.0
    transformer = TransactionFeatureEngineer()
    with pytest.raises(ValueError, match="negativos"):
        transformer.fit_transform(X)


def test_pipeline_prevents_scaler_data_leakage() -> None:
    X, y = _make_synthetic_transactions(200)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # Injeta outlier extremo apenas no conjunto de teste para provar ausência de vazamento no treino
    X_test_contaminated = X_test.copy()
    X_test_contaminated.iloc[0, X_test_contaminated.columns.get_loc("V1")] = 1e6

    pipe = build_standard_pipeline(LogisticRegression(class_weight="balanced", random_state=42))
    pipe.fit(X_train, y_train)

    scaler_mean_v1 = pipe.named_steps["scaler"].mean_[0]
    expected_train_mean_v1 = X_train["V1"].mean()
    assert np.isclose(scaler_mean_v1, expected_train_mean_v1, atol=1e-9)


def test_threshold_lowering_never_decreases_recall() -> None:
    _, y = _make_synthetic_transactions(200)
    rng = np.random.default_rng(7)
    y_proba = np.where(y == 1, rng.uniform(0.25, 0.95, size=len(y)), rng.uniform(0.01, 0.60, size=len(y)))

    res_05 = evaluate_probabilities(y, y_proba, model_name="Teste", threshold=0.5)
    res_03 = evaluate_probabilities(y, y_proba, model_name="Teste", threshold=0.3)

    assert res_03.recall >= res_05.recall
    assert res_03.tp >= res_05.tp
    assert np.isclose(res_03.pr_auc, res_05.pr_auc)


def test_xgboost_and_shap_pipeline_integration() -> None:
    import shap
    from xgboost import XGBClassifier

    X, y = _make_synthetic_transactions(120)
    pipe = build_standard_pipeline(
        XGBClassifier(n_estimators=15, max_depth=3, tree_method="hist", random_state=42)
    )
    pipe.fit(X, y)

    X_feat = pipe.named_steps["features"].transform(X.iloc[:20])
    X_scaled = pd.DataFrame(
        pipe.named_steps["scaler"].transform(X_feat),
        columns=X_feat.columns,
    )
    explainer = shap.TreeExplainer(pipe.named_steps["classifier"])
    explanation = explainer(X_scaled)
    assert explanation.values.shape == X_scaled.shape

