"""Simula ações preventivas e compara formas de escolher quem recebe cada uma.

A simulação pergunta ao modelo "e se este cliente não tivesse atrasado?". Isso mostra associação, não prova
efeito. Serve para decidir o que testar primeiro, com grupo de controle.
"""

import numpy as np
import pandas as pd

# "Resolver no primeiro contato" ficou de fora. Descontadas as reclamações, o número de contatos quase não
# acrescenta informação ao modelo, e simular essa ação daria um número sem significado.
ACOES = {
    "entregar_no_prazo": ("Entregar no prazo", {"delivery_delay_days": 0}),
    "resolver_em_2_dias": ("Resolver o chamado em até 2 dias", {"resolution_time_days": 2}),
    "parar_na_2a_reclamacao": ("Agir na 2ª reclamação", {"complaints_count": 2}),
}


def aplicar(x: pd.DataFrame, acoes: list[str]) -> pd.DataFrame:
    """Cada ação coloca um teto na variável. Quem já está abaixo dele não muda."""
    depois = x.copy()
    for acao in acoes:
        for variavel, teto in ACOES[acao][1].items():
            depois[variavel] = depois[variavel].clip(upper=teto)
    return depois


def ganho(modelo, x: pd.DataFrame, acoes: list[str]) -> np.ndarray:
    """Queda prevista na probabilidade de cada cliente virar detrator."""
    return modelo.predict_proba(x)[:, 1] - modelo.predict_proba(aplicar(x, acoes))[:, 1]


def efeito_por_acao(modelo, x: pd.DataFrame) -> pd.DataFrame:
    linhas = {}
    for codigo, (nome, tetos) in ACOES.items():
        atingidos = np.logical_or.reduce([x[v] > teto for v, teto in tetos.items()])
        linhas[codigo] = {
            "nome": nome,
            "clientes_atingidos": int(atingidos.sum()),
            "detratores_a_menos": round(float(ganho(modelo, x, [codigo]).sum()), 1),
        }
    return pd.DataFrame(linhas).T.sort_values("detratores_a_menos", ascending=False)


def escolher(modelo, x: pd.DataFrame, acoes: list[str], vagas: int) -> dict[str, float]:
    """Com vagas limitadas, o maior risco nem sempre é quem mais melhora com a ação."""
    quedas = ganho(modelo, x, acoes)
    chance = modelo.predict_proba(x)[:, 1]
    return {
        "ao_acaso": round(float(quedas.mean() * vagas), 1),
        "maior_risco": round(float(quedas[np.argsort(-chance)[:vagas]].sum()), 1),
        "maior_ganho": round(float(np.sort(quedas)[::-1][:vagas].sum()), 1),
    }
