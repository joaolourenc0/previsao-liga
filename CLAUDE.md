# CLAUDE.md

## Idioma
Responder sempre em **português de Portugal**.

## Objetivo
Prever o resultado de jogos da Liga Portugal — vitória da casa (H), empate (D) ou vitória fora (A) — e apresentar as previsões e métricas num dashboard em Streamlit.

## Stack
- Python 3.13 (ambiente virtual em `.venv/`)
- pandas, numpy — manipulação de dados
- scikit-learn, xgboost — modelos
- streamlit, plotly — dashboard e gráficos
- requests — recolha de dados

Dependências fixadas em `requirements.txt`.

## Estrutura de pastas
| Pasta | Conteúdo |
|---|---|
| `data/raw/` | Dados originais descarregados (ignorados pelo git) |
| `data/processed/` | Dados limpos e tabelas de features |
| `src/` | Código: recolha de dados, engenharia de features, treino e avaliação |
| `notebooks/` | Exploração e análise |
| `app/` | Dashboard Streamlit |
| `models/` | Modelos treinados (`*.pkl` ignorados pelo git) |

## Regra crítica: sem data leakage
As features de um jogo só podem usar informação de jogos com data **estritamente anterior** à data do jogo a prever.

- Ordenar sempre os dados por data antes de calcular features.
- Em médias móveis, forma recente, golos acumulados, etc., aplicar `shift(1)` (ou equivalente) para excluir o próprio jogo.
- Nunca usar estatísticas do próprio jogo (golos, remates, cartões…) como features.
- Divisão treino/teste **temporal** (ex.: treinar em épocas passadas, testar na seguinte) — nunca `train_test_split` aleatório.
- Escalonamentos/encoders ajustados apenas nos dados de treino.
