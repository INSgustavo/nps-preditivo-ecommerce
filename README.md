# Customer Intelligence: NPS preditivo para e-commerce

Prevê quais clientes vão virar detratores **antes** da pesquisa de NPS, explica o motivo e simula o que fazer a respeito.

**Demonstração:** [gpietro.tech/projetos/customer-intelligence](https://gpietro.tech/projetos/customer-intelligence)

O projeto nasceu no Tech Challenge da Pós-Tech AI Scientist da FIAP (Fase 1, 2026) e foi ampliado depois com comparação de modelos, auditoria das métricas e simulação de intervenções, na pasta [`customer_intelligence/`](customer_intelligence).

---

## O que a evolução encontrou

### 1. O AUC de 0,92 da primeira versão não se sustenta

A primeira versão usava a nota interna de satisfação (`csat_internal_score`) e a recompra em 30 dias. As duas só existem depois da experiência do cliente, então não estariam disponíveis na hora de prever. Ela também contava como detrator quem deu nota entre 6 e 7.

A mesma Random Forest, validada em 10 rodadas:

| Cenário | AUC | F1 | F1 de chamar todos de detrator |
|---|---|---|---|
| Primeira versão | 0,934 | 0,960 | 0,915 |
| Sem o que só se sabe depois | 0,881 | 0,927 | 0,915 |
| E com detrator de 0 a 6 | 0,873 | 0,893 | 0,851 |

A última coluna importa: com 74% de detratores, um modelo que não aprende nada já tem F1 de 0,85.

### 2. O modelo mais simples ganhou

| Modelo | AUC | F1 | Erro de calibração (Brier) |
|---|---|---|---|
| Sempre detrator | 0,500 | 0,851 | 0,260 |
| **Regressão logística** | **0,880 ± 0,011** | 0,892 | **0,117** |
| XGBoost | 0,877 ± 0,014 | 0,893 | 0,118 |
| Random Forest | 0,871 ± 0,016 | 0,893 | 0,122 |

Os três empatam dentro da margem. Fiquei com a regressão logística porque cada peso é legível e a conta cabe no navegador.

### 3. Prever cedo custa precisão

| Quando prever | AUC |
|---|---|
| Na entrega, antes de qualquer reclamação | 0,773 |
| Depois do atendimento | 0,880 |

### 4. Maior risco não é o melhor alvo

Com 100 vagas para uma ação de atendimento em 625 clientes do teste, quantos detratores o modelo prevê evitar:

| Como escolher | Detratores a menos |
|---|---|
| Ao acaso | 40 |
| Maior risco | 42 |
| **Maior ganho previsto** | **77** |

Quem está no topo do risco muitas vezes já está perdido. Vale mais agir em quem ainda muda de lado.

> Essa simulação mostra associação, não prova efeito. Ela diz o que testar primeiro, com grupo de controle.

### Rodar

```bash
pip install -r requirements.txt
python -m customer_intelligence   # grava reports/customer_intelligence.json e web/modelo.json
pytest
```

---

# O projeto original

## Pipeline

![Pipeline NPS Preditivo](docs/pipeline.svg)

---

## Problema

A base analisada apresenta **74% dos clientes como detratores** (NPS ≤ 6) e um NPS oficial em torno de **-66** — situação crítica. A insatisfação não é explicada por perfil demográfico, mas pela **jornada operacional**: atraso de entrega, reclamações recorrentes e múltiplos contatos com o SAC.

**Pergunta central:** como antecipar a insatisfação do cliente a partir de dados operacionais e agir antes que ele se torne um detrator?

---

## Resultados

As métricas de classificação estão em [O que a evolução encontrou](#o-que-a-evolução-encontrou). Na regressão da nota de 0 a 10, a Random Forest da primeira versão chegou a R² de ~0,65 e erro médio de ~1,2 ponto, também com as variáveis posteriores à pesquisa.

### Drivers de insatisfação identificados

| Driver | Ponto de ruptura | % Detratores |
|--------|-----------------|--------------|
| Reclamações recorrentes | ≥ 5 reclamações | 94,5% |
| Múltiplos contatos com SAC | ≥ 3 contatos | 90,4% |
| Tempo de resolução alto | > 11 dias | 84,1% |
| Atraso na entrega | ≥ 3 dias | Escala crítica |

---

## Metodologia

O projeto segue a metodologia **CRISP-DM** de ponta a ponta:

1. **Business Understanding** — Definição do problema e métricas de sucesso
2. **Data Understanding** — EDA com análise estatística (Spearman, Kruskal-Wallis, Mann-Whitney)
3. **Data Preparation** — Feature engineering com variáveis derivadas dos pontos de ruptura da EDA
4. **Modeling** — Regressão (Ridge, Random Forest, XGBoost) e Classificação binária de detratores
5. **Evaluation** — Validação cruzada estratificada (5-fold) + holdout 75/25, SHAP values
6. **Deployment** — Score de risco com faixas operacionais (Crítico/Alto/Médio/Baixo), simulação de ROI e teste A/B

---

## Estrutura do Repositório

```
├── customer_intelligence/         # Evolução: auditoria, comparação e intervenções
├── tests/                         # Testes da evolução
├── data/                          # Bases de dados centralizadas (original + processadas)
│
├── Tratamento de Dados/
│   └── tech_challenge/
│       ├── notebooks/             # Notebook de limpeza e EDA
│       ├── scripts/               # Pipeline completo em Python
│       ├── figures/               # Gráficos gerados (v1 e v2)
│       └── reports/               # Resumos executivos e comparativos
│
├── EAD Atendimento e Cliente/     # EDA: reclamações, SAC, tempo de resolução
├── EAD Logistica e Pedido/        # EDA: atraso, frete, tentativas de entrega
├── Modelo Preditivo/              # Notebook completo: EDA + modelagem (RF, XGBoost, SHAP)
├── Modelo em Produção/            # Pipeline final para deploy com faixas de risco
├── Storytelling/                  # Narrativa executiva e comunicação de insights
│
├── Apresentacao_NPS_FIAP.pptx     # Slide deck da apresentação
└── Apresentação Executiva.pdf     # PDF executivo
```

---

## Stack Técnica

**Linguagem:** Python 3

**Bibliotecas:**
- `pandas`, `numpy` — manipulação de dados
- `matplotlib`, `seaborn` — visualizações
- `scikit-learn` — modelagem (Random Forest, Ridge, Logistic Regression)
- `xgboost` — classificação e regressão
- `shap` — interpretabilidade do modelo
- `scipy` — testes estatísticos (Kruskal-Wallis, Mann-Whitney, Spearman)

---

## Como Executar

```bash
# Instalar dependências
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap scipy joblib

# Pipeline completo de tratamento
cd "Tratamento de Dados/tech_challenge/scripts"
python tech_challenge_nps.py

# Ou abrir os notebooks individualmente
jupyter notebook "Modelo Preditivo/EDA_Modelo_Preditivo_NPS_Final.ipynb"
jupyter notebook "Modelo em Produção/Modelo_Final_em_Producao.ipynb"
```

---

## Recomendações para o Negócio

1. **Logística primeiro** — Revisar SLA com transportadoras e instituir alertas a partir do 1º dia de atraso
2. **Score de risco em produção** — Integrar o modelo de classificação ao fluxo de pedidos para priorização automática
3. **SAC priorizado por risco** — Fila de atendimento ordenada por probabilidade de detração
4. **Programa de recompra** — Incentivar segunda compra nos primeiros 14 dias como sinal positivo de retenção
5. **Monitoramento contínuo** — Acompanhar drift das variáveis e retreinar o modelo periodicamente

---

## Demo Rápido

Abra o notebook [`demo.ipynb`](demo.ipynb) para ver o projeto completo em ação: carregamento dos dados, treinamento do modelo, resultados visuais e score de risco — tudo em um único notebook.

---

## Autor

**Gustavo Pietro Seferin**
Pós-graduação em AI Scientist — FIAP (2026)
