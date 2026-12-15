"""Refaz o AUC de 0,92 da primeira versão e mostra de onde ele vinha."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .dados import ANTES_DA_PESQUISA, DEPOIS_DA_PESQUISA
from .modelos import validar


def auditar(base: pd.DataFrame) -> pd.DataFrame:
    """A mesma Random Forest em três cenários. Só mudam o corte de detrator e as variáveis."""
    modelo = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    corte_antigo = (base["nps_score"] < 7).astype(int)
    cenarios = {
        "Primeira versão": (corte_antigo, ANTES_DA_PESQUISA + DEPOIS_DA_PESQUISA),
        "Sem o que só se sabe depois": (corte_antigo, ANTES_DA_PESQUISA),
        "E com detrator de 0 a 6": (base["detrator"], ANTES_DA_PESQUISA),
    }
    linhas = {}
    for nome, (alvo, variaveis) in cenarios.items():
        notas = validar(modelo, base[variaveis], alvo)
        linhas[nome] = {
            "auc": notas["auc"],
            "f1": notas["f1"],
            # F1 de quem chama todo mundo de detrator. Sem essa régua, 0,95 parece muito.
            "f1_sem_modelo": round(f1_score(alvo, [1] * len(alvo)), 3),
            "detratores": round(float(alvo.mean()), 3),
        }
    return pd.DataFrame(linhas).T
