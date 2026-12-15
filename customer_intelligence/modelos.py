"""Candidatos e comparação com validação cruzada repetida."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def candidatos() -> dict:
    return {
        "Sempre detrator": DummyClassifier(strategy="most_frequent"),
        "Regressão logística": regressao_logistica(),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=8, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_lambda=3, random_state=42
        ),
    }


def regressao_logistica():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def validar(modelo, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Média e desvio em 10 rodadas (5 partes, 2 repetições)."""
    partes = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    notas = cross_validate(modelo, x, y, cv=partes, scoring={"auc": "roc_auc", "f1": "f1", "brier": "neg_brier_score"})
    return {
        "auc": round(float(notas["test_auc"].mean()), 3),
        "auc_desvio": round(float(notas["test_auc"].std()), 3),
        "f1": round(float(notas["test_f1"].mean()), 3),
        "brier": round(float(-notas["test_brier"].mean()), 3),
    }


def comparar(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({nome: validar(modelo, x, y) for nome, modelo in candidatos().items()}).T


def importancia(x: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Quanto o AUC cai quando uma variável é embaralhada, medido em clientes fora do treino."""
    treino_x, teste_x, treino_y, teste_y = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
    modelo = regressao_logistica().fit(treino_x, treino_y)
    quedas = permutation_importance(modelo, teste_x, teste_y, scoring="roc_auc", n_repeats=50, random_state=42)
    return pd.Series(quedas.importances_mean, index=x.columns).sort_values(ascending=False).round(4)
