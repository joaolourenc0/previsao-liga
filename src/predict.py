"""Previsões para os próximos jogos da Liga Portugal.

1. (Opcional) Atualiza matches.csv e features.csv.
2. Treina o modelo final (mesma configuração do melhor modelo de train.py) com
   todos os jogos de 2017/18 até ao último jogo disponível.
3. Descarrega os próximos jogos (football-data.co.uk/fixtures.csv, Div == "P1").
4. Calcula as features de cada equipa com base no estado atual (últimos jogos
   e Elo atual) e guarda as previsões em data/processed/predictions.csv.

Uso:
    python src/predict.py                     # atualiza dados e prevê
    python src/predict.py --no-download       # usa os dados já descarregados
    python src/predict.py --fixtures ficheiro.csv --output saida.csv
"""

import argparse
from datetime import datetime
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.base import clone

import download_data
import features as feat
from train import CLASSES, LABEL, MODEL_FILE, MODELS_DIR

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIXTURES_RAW = ROOT / "data" / "raw" / "fixtures.csv"
PREDICTIONS_FILE = ROOT / "data" / "processed" / "predictions.csv"
FINAL_MODEL_FILE = MODELS_DIR / "final_model.pkl"
FIRST_TRAIN_SEASON = "2017/18"

PRED_COLUMNS = ["Date", "Time", "Season", "HomeTeam", "AwayTeam", "home_elo", "away_elo",
                "enough_history", "prob_H", "prob_D", "prob_A",
                "b365_prob_H", "b365_prob_D", "b365_prob_A", "model", "generated_at"]


# ---------------------------------------------------------------- modelo final
def train_final_model(features_df: pd.DataFrame) -> dict:
    if not MODEL_FILE.exists():
        raise SystemExit(f"Falta {MODEL_FILE.relative_to(ROOT)}: corre primeiro src/train.py")
    best = joblib.load(MODEL_FILE)

    data = features_df[(features_df.Season >= FIRST_TRAIN_SEASON) & features_df.FTR.notna()]
    model = clone(best["model"])
    model.fit(data[best["features"]], data.FTR.map(LABEL).to_numpy())

    final = {**best, "model": model,
             "trained_until": data.Date.max().strftime("%Y-%m-%d"), "n_games": len(data)}
    joblib.dump(final, FINAL_MODEL_FILE)
    print(f"Modelo final ({best['name']}, {best['params']}) treinado com {len(data)} jogos "
          f"de {FIRST_TRAIN_SEASON} a {final['trained_until']}")
    return final


# ---------------------------------------------------------------- próximos jogos
def season_of(date: pd.Timestamp) -> str:
    start = date.year if date.month >= 7 else date.year - 1
    return download_data.season_label(start)


def load_fixtures(path: Path | None, matches: pd.DataFrame) -> pd.DataFrame:
    if path is None:
        resp = requests.get(FIXTURES_URL, headers=download_data.HEADERS, timeout=30)
        resp.raise_for_status()
        FIXTURES_RAW.write_bytes(resp.content)
        text = resp.content.decode("utf-8-sig", errors="replace")
    else:
        text = Path(path).read_text(encoding="utf-8-sig")

    fx = pd.read_csv(StringIO(text), on_bad_lines="skip")
    fx = fx[fx["Div"] == "P1"].copy()
    if fx.empty:
        return fx
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")

    # Exclui jogos que já estejam em matches.csv (já disputados)
    played = set(zip(matches.Date, matches.HomeTeam, matches.AwayTeam))
    mask = [(d, h, a) not in played for d, h, a in zip(fx.Date, fx.HomeTeam, fx.AwayTeam)]
    return fx[mask].sort_values(["Date", "Time"] if "Time" in fx else ["Date"]).reset_index(drop=True)


# ---------------------------------------------------------------- features do estado atual
def window_mean(values: pd.Series) -> float:
    """Igual ao rolling(5, min_periods=5): só há valor se os 5 jogos tiverem dados."""
    tail = values.tail(feat.WINDOW)
    return float(tail.mean()) if tail.notna().sum() == feat.WINDOW else np.nan


def current_state_features(matches: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Features de cada jogo futuro a partir de todos os jogos já disputados.

    Como os jogos futuros são todos posteriores aos disputados, o 'estado atual'
    de uma equipa é exatamente a janela dos seus últimos jogos (sem leakage).
    """
    df = feat.add_spells(matches.copy())
    long = feat.to_long(df)
    _, _, ratings = feat.run_elo(df)

    last_season = df.Season.max()
    last = df[df.Season == last_season]
    current_spell = {**dict(zip(last.AwayTeam, last.away_spell)),
                     **dict(zip(last.HomeTeam, last.home_spell))}
    last_teams = set(current_spell)
    # Equipa que não jogou a última época (início de nova época): entra com o Elo
    # médio das 2 piores da época anterior, aproximação das despromovidas.
    entry_elo = float(np.mean(sorted(ratings[t] for t in last_teams)[:2]))

    def team_features(team: str, is_home: bool) -> dict:
        out = {}
        if team in current_spell:
            games = long[(long.team == team) & (long.spell == current_spell[team])]
            out["elo"] = ratings[team]
        else:
            games = long.iloc[0:0]
            out["elo"] = entry_elo
        for c in feat.STATS:
            out[f"form_{c}"] = window_mean(games[c])
        venue = games[games.is_home == is_home]
        for c in feat.GENERAL:
            out[f"venue_{c}"] = window_mean(venue[c])
        return out

    rows = []
    for _, fx in fixtures.iterrows():
        row = {"Date": fx.Date, "Time": fx.get("Time", np.nan), "Season": season_of(fx.Date),
               "HomeTeam": fx.HomeTeam, "AwayTeam": fx.AwayTeam}
        row.update({f"home_{k}": v for k, v in team_features(fx.HomeTeam, True).items()})
        row.update({f"away_{k}": v for k, v in team_features(fx.AwayTeam, False).items()})
        rows.append(row)

    out = feat.add_diffs_and_history_flag(pd.DataFrame(rows))
    if {"B365H", "B365D", "B365A"} <= set(fixtures.columns):
        out = out.join(feat.implied_probs(fixtures.reset_index(drop=True)))
    else:
        out[["b365_prob_H", "b365_prob_D", "b365_prob_A"]] = np.nan
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-download", action="store_true",
                        help="não volta a descarregar matches.csv")
    parser.add_argument("--fixtures", type=Path, help="ficheiro de fixtures local (em vez do URL)")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_FILE)
    args = parser.parse_args()

    if not args.no_download:
        download_data.main()
    feat.main()  # regenera features.csv e elo_history.csv

    matches = feat.load_matches()
    features_df = pd.read_csv(feat.OUTPUT_FILE, parse_dates=["Date"])
    final = train_final_model(features_df)

    fixtures = load_fixtures(args.fixtures, matches)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    if fixtures.empty:
        print("Não há jogos da Liga Portugal (P1) no ficheiro de próximos jogos.")
        pred = pd.DataFrame(columns=PRED_COLUMNS)
    else:
        X = current_state_features(matches, fixtures)
        proba = final["model"].predict_proba(X[final["features"]])
        pred = X.copy()
        for i, c in enumerate(CLASSES):
            pred[f"prob_{c}"] = proba[:, i]
        pred["model"] = f"{final['name']} ({final['params']})"
        pred["generated_at"] = generated_at
        pred = pred[PRED_COLUMNS]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output, index=False)
    print(f"{len(pred)} previsões -> {args.output}")
    if not pred.empty:
        show = pred[["Date", "HomeTeam", "AwayTeam", "prob_H", "prob_D", "prob_A",
                     "b365_prob_H", "b365_prob_D", "b365_prob_A"]].copy()
        show["Date"] = show.Date.dt.strftime("%d/%m")
        print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
