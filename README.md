# Previsão Liga Portugal

Modelo de machine learning para prever o resultado de jogos da Liga Portugal (vitória da casa / empate / vitória fora), com um dashboard em Streamlit.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

## Utilização

```bash
streamlit run app/app.py
```

## Estrutura

- `data/raw/` – dados originais (não versionados)
- `data/processed/` – dados tratados e features
- `src/` – código de recolha, features e treino
- `notebooks/` – exploração e análise
- `app/` – dashboard Streamlit
- `models/` – modelos treinados
