"""Carrega a base e separa as variáveis pelo momento em que a operação passa a conhecê-las."""

from pathlib import Path

import pandas as pd

ARQUIVO = Path(__file__).resolve().parent.parent / "data" / "desafio_nps_fase_1.csv"

PEDIDO = [
    "customer_age",
    "customer_tenure_months",
    "order_value",
    "items_quantity",
    "discount_value",
    "payment_installments",
    "freight_value",
]
ENTREGA = ["delivery_time_days", "delivery_delay_days", "delivery_attempts"]
ATENDIMENTO = ["customer_service_contacts", "resolution_time_days", "complaints_count"]

# Só existem depois da experiência, junto com a resposta do cliente ou depois dela. Não entram no modelo.
DEPOIS_DA_PESQUISA = ["csat_internal_score", "repeat_purchase_30d"]

NA_ENTREGA = PEDIDO + ENTREGA
ANTES_DA_PESQUISA = NA_ENTREGA + ATENDIMENTO


def carregar(arquivo: Path = ARQUIVO) -> pd.DataFrame:
    base = pd.read_csv(arquivo)
    # Padrão do NPS: detrator dá nota de 0 a 6.
    base["detrator"] = (base["nps_score"] <= 6).astype(int)
    return base
