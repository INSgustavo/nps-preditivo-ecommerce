"""python -m customer_intelligence: audita, compara, simula e grava reports/ e web/."""

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from . import auditoria, dados, intervencao, modelos

RAIZ = Path(__file__).resolve().parent.parent
VAGAS = 100


def exportar(modelo, variaveis: list[str]) -> dict:
    """Média, desvio e peso de cada variável: é tudo o que a regressão precisa para rodar no navegador."""
    escala, regressao = modelo[0], modelo[-1]
    return {
        "variaveis": variaveis,
        "media": [round(float(v), 6) for v in escala.mean_],
        "desvio": [round(float(v), 6) for v in escala.scale_],
        "peso": [round(float(v), 6) for v in regressao.coef_[0]],
        "intercepto": round(float(regressao.intercept_[0]), 6),
    }


def main() -> None:
    base = dados.carregar()
    alvo = base["detrator"]
    auditado = auditoria.auditar(base)
    comparacao = modelos.comparar(base[dados.ANTES_DA_PESQUISA], alvo)
    momentos = {
        "na_entrega": modelos.validar(modelos.regressao_logistica(), base[dados.NA_ENTREGA], alvo),
        "apos_atendimento": modelos.validar(modelos.regressao_logistica(), base[dados.ANTES_DA_PESQUISA], alvo),
    }

    # As intervenções são simuladas em clientes que o modelo não viu.
    treino, teste = train_test_split(base, test_size=0.25, stratify=alvo, random_state=42)
    final = modelos.regressao_logistica().fit(treino[dados.ANTES_DA_PESQUISA], treino["detrator"])
    cedo = modelos.regressao_logistica().fit(treino[dados.NA_ENTREGA], treino["detrator"])
    clientes = teste[dados.ANTES_DA_PESQUISA]
    acoes = intervencao.efeito_por_acao(final, clientes)
    escolha = intervencao.escolher(final, clientes, ["resolver_em_2_dias", "parar_na_2a_reclamacao"], VAGAS)

    resultado = {
        "clientes": len(base),
        "detratores": round(float(alvo.mean()), 4),
        "auditoria": auditado.to_dict("index"),
        "modelos": comparacao.to_dict("index"),
        "momentos": momentos,
        "importancia": modelos.importancia(base[dados.ANTES_DA_PESQUISA], alvo).to_dict(),
        "intervencoes": {
            "clientes_no_teste": len(clientes),
            "acoes": acoes.to_dict("index"),
            "vagas": VAGAS,
            "detratores_a_menos": escolha,
        },
    }
    for pasta in ("reports", "web"):
        (RAIZ / pasta).mkdir(exist_ok=True)
    (RAIZ / "reports" / "customer_intelligence.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n")

    amostra = clientes.head(20)
    web = {
        "apos_atendimento": exportar(final, dados.ANTES_DA_PESQUISA),
        "na_entrega": exportar(cedo, dados.NA_ENTREGA),
        "conferencia": {
            "clientes": amostra.astype(float).to_numpy().tolist(),
            "apos_atendimento": final.predict_proba(amostra)[:, 1].round(6).tolist(),
            "na_entrega": cedo.predict_proba(amostra[dados.NA_ENTREGA])[:, 1].round(6).tolist(),
        },
    }
    (RAIZ / "web" / "modelo.json").write_text(json.dumps(web, separators=(",", ":")))

    print(auditado.to_string(), "\n\n", comparacao.to_string(), "\n\n", momentos, "\n\n", acoes.to_string(), "\n\n", escolha)
    print(resultado["importancia"])


if __name__ == "__main__":
    main()
