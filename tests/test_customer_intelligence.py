import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from customer_intelligence import dados, intervencao, modelos
from customer_intelligence.__main__ import exportar


@pytest.fixture(scope="module")
def treinado():
    base = dados.carregar()
    treino, teste = train_test_split(base, test_size=0.25, stratify=base["detrator"], random_state=42)
    modelo = modelos.regressao_logistica().fit(treino[dados.ANTES_DA_PESQUISA], treino["detrator"])
    return modelo, teste


def test_nada_posterior_a_pesquisa_entra_no_modelo():
    assert not set(dados.ANTES_DA_PESQUISA) & {*dados.DEPOIS_DA_PESQUISA, "nps_score", "customer_id", "order_id"}
    assert not set(dados.NA_ENTREGA) & set(dados.ATENDIMENTO)


def test_detrator_segue_o_padrao_do_nps():
    base = dados.carregar()
    assert base.loc[base["detrator"] == 1, "nps_score"].max() <= 6
    assert base["detrator"].mean() == pytest.approx(0.74, abs=0.005)


def test_desempenho_em_clientes_novos(treinado):
    modelo, teste = treinado
    assert 0.84 < roc_auc_score(teste["detrator"], modelo.predict_proba(teste[dados.ANTES_DA_PESQUISA])[:, 1]) < 0.92


def test_acao_so_muda_quem_passa_do_teto(treinado):
    modelo, teste = treinado
    x = teste[dados.ANTES_DA_PESQUISA]
    quedas = intervencao.ganho(modelo, x, ["entregar_no_prazo"])
    no_prazo = (x["delivery_delay_days"] == 0).to_numpy()
    assert np.allclose(quedas[no_prazo], 0)
    assert (quedas[~no_prazo] > 0).all()


def test_escolher_por_ganho_nunca_e_pior(treinado):
    modelo, teste = treinado
    resultado = intervencao.escolher(modelo, teste[dados.ANTES_DA_PESQUISA], ["parar_na_2a_reclamacao"], 50)
    assert resultado["maior_ganho"] >= max(resultado["maior_risco"], resultado["ao_acaso"])


def test_pesos_exportados_dao_a_mesma_probabilidade(treinado):
    modelo, teste = treinado
    x = teste[dados.ANTES_DA_PESQUISA]
    web = exportar(modelo, dados.ANTES_DA_PESQUISA)
    margem = ((x.to_numpy() - web["media"]) / web["desvio"]) @ web["peso"] + web["intercepto"]
    np.testing.assert_allclose(1 / (1 + np.exp(-margem)), modelo.predict_proba(x)[:, 1], atol=1e-4)
