"""Engenharia de features a partir de data/processed/matches.csv.

Gera data/processed/features.csv com uma linha por jogo e features da equipa
da casa (home_*) e da visitante (away_*), todas calculadas apenas com jogos de
data estritamente anterior ao jogo (shift(1) antes de cada rolling).

Uso:
    python src/features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "matches.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "features.csv"
ELO_HISTORY_FILE = ROOT / "data" / "processed" / "elo_history.csv"

WINDOW = 5
ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0  # pontos de Elo somados à equipa da casa no cálculo do resultado esperado

# Estatísticas por jogo, do ponto de vista de cada equipa
STATS = ["pts", "gf", "ga", "shots_for", "shots_against", "sot_for", "sot_against"]
GENERAL = ["pts", "gf", "ga"]


def load_matches() -> pd.DataFrame:
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    df = df.sort_values("Date", kind="stable").reset_index(drop=True).copy()
    df["match_id"] = np.arange(len(df))
    return df


def add_spells(df: pd.DataFrame) -> pd.DataFrame:
    """Identifica 'passagens' contínuas de cada equipa na Liga.

    Uma equipa que não estava na Liga na época anterior (promovida) começa uma
    nova passagem, e o seu histórico antigo não conta para a forma. Dentro de
    uma passagem a forma não reinicia entre épocas.
    """
    seasons = sorted(df["Season"].unique())
    teams_by_season = {s: set(df.loc[df.Season == s, "HomeTeam"]) for s in seasons}
    spell = {}
    counter = {}
    for i, s in enumerate(seasons):
        prev = teams_by_season[seasons[i - 1]] if i > 0 else set()
        for team in teams_by_season[s]:
            if team not in prev:
                counter[team] = counter.get(team, 0) + 1
            spell[(team, s)] = counter[team]
    df["home_spell"] = [spell[(t, s)] for t, s in zip(df.HomeTeam, df.Season)]
    df["away_spell"] = [spell[(t, s)] for t, s in zip(df.AwayTeam, df.Season)]
    return df


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por (jogo, equipa) com as estatísticas desse jogo para essa equipa."""
    pts_home = df.FTR.map({"H": 3, "D": 1, "A": 0})
    pts_away = df.FTR.map({"H": 0, "D": 1, "A": 3})
    home = pd.DataFrame({
        "match_id": df.match_id, "Date": df.Date, "team": df.HomeTeam,
        "spell": df.home_spell, "is_home": True,
        "pts": pts_home, "gf": df.FTHG, "ga": df.FTAG,
        "shots_for": df.HS, "shots_against": df.AS,
        "sot_for": df.HST, "sot_against": df.AST,
    })
    away = pd.DataFrame({
        "match_id": df.match_id, "Date": df.Date, "team": df.AwayTeam,
        "spell": df.away_spell, "is_home": False,
        "pts": pts_away, "gf": df.FTAG, "ga": df.FTHG,
        "shots_for": df.AS, "shots_against": df.HS,
        "sot_for": df.AST, "sot_against": df.HST,
    })
    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["Date", "match_id"], kind="stable").reset_index(drop=True)


def rolling_pre_match(long: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Média dos últimos WINDOW jogos ANTERIORES (shift(1)) dentro de cada grupo."""
    grouped = long.groupby(keys, sort=False)[cols]
    return grouped.transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=WINDOW).mean()
    )


def compute_form(long: pd.DataFrame) -> pd.DataFrame:
    general = rolling_pre_match(long, ["team", "spell"], STATS)
    general.columns = [f"form_{c}" for c in STATS]
    # Forma específica: só jogos em casa (para quem joga em casa) ou fora
    specific = rolling_pre_match(long, ["team", "spell", "is_home"], GENERAL)
    specific.columns = [f"venue_{c}" for c in GENERAL]
    return pd.concat([long[["match_id", "is_home"]], general, specific], axis=1)


def run_elo(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Corre o Elo jogo a jogo.

    Promovidas entram com o Elo médio (no fim da época anterior) das equipas
    despromovidas nessa época. Na primeira época todas começam em 1500.

    Devolve (Elo pré-jogo por jogo, histórico do Elo pós-jogo por equipa,
    ratings atuais).
    """
    ratings: dict[str, float] = {}
    seasons = sorted(df["Season"].unique())
    home_elo = np.empty(len(df))
    away_elo = np.empty(len(df))
    history = []

    for i, season in enumerate(seasons):
        idx = df.index[df.Season == season]
        teams = set(df.loc[idx, "HomeTeam"]) | set(df.loc[idx, "AwayTeam"])
        if i == 0:
            for t in teams:
                ratings[t] = ELO_START
        else:
            prev = df.Season == seasons[i - 1]
            prev_teams = set(df.loc[prev, "HomeTeam"]) | set(df.loc[prev, "AwayTeam"])
            relegated = prev_teams - teams
            promoted = teams - prev_teams
            entry = np.mean([ratings[t] for t in relegated]) if relegated else ELO_START
            for t in promoted:
                ratings[t] = entry

        for j in idx:
            h, a, res = df.at[j, "HomeTeam"], df.at[j, "AwayTeam"], df.at[j, "FTR"]
            rh, ra = ratings[h], ratings[a]
            home_elo[j], away_elo[j] = rh, ra
            expected_h = 1.0 / (1.0 + 10 ** ((ra - (rh + ELO_HOME_ADV)) / 400))
            score_h = {"H": 1.0, "D": 0.5, "A": 0.0}[res]
            delta = ELO_K * (score_h - expected_h)
            ratings[h] = rh + delta
            ratings[a] = ra - delta
            date = df.at[j, "Date"]
            history.append((date, season, h, ratings[h]))
            history.append((date, season, a, ratings[a]))

    pre = pd.DataFrame({"home_elo": home_elo, "away_elo": away_elo}, index=df.index)
    hist = pd.DataFrame(history, columns=["Date", "Season", "team", "elo"])
    return pre, hist, ratings


def compute_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Elo pré-jogo de cada equipa (home_elo, away_elo)."""
    return run_elo(df)[0]


# Diferenças casa - fora: nome da coluna -> feature base (home_X - away_X)
DIFF_PAIRS = {
    "elo_diff": "elo",
    "form_pts_diff": "form_pts",
    "form_gf_diff": "form_gf",
    "form_ga_diff": "form_ga",
    "venue_pts_diff": "venue_pts",
    "venue_gf_diff": "venue_gf",
    "venue_ga_diff": "venue_ga",
    "form_shots_for_diff": "form_shots_for",
    "form_shots_against_diff": "form_shots_against",
    "form_sot_for_diff": "form_sot_for",
    "form_sot_against_diff": "form_sot_against",
}


def add_diffs_and_history_flag(out: pd.DataFrame) -> pd.DataFrame:
    for name, base in DIFF_PAIRS.items():
        out[name] = out[f"home_{base}"] - out[f"away_{base}"]
    history_cols = [c for c in out.columns
                    if c.startswith(("home_", "away_")) and not c.endswith("elo")]
    out["enough_history"] = out[history_cols].notna().all(axis=1)
    return out


def implied_probs(df: pd.DataFrame) -> pd.DataFrame:
    inv = 1.0 / df[["B365H", "B365D", "B365A"]]
    probs = inv.div(inv.sum(axis=1, skipna=False), axis=0)
    probs.columns = ["b365_prob_H", "b365_prob_D", "b365_prob_A"]
    return probs


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_spells(df)
    long = to_long(df)
    form = compute_form(long)
    feat_cols = [c for c in form.columns if c not in ("match_id", "is_home")]

    home = form[form.is_home].set_index("match_id")[feat_cols].add_prefix("home_")
    away = form[~form.is_home].set_index("match_id")[feat_cols].add_prefix("away_")

    out = df[["match_id", "Season", "Date", "HomeTeam", "AwayTeam"]].set_index("match_id")
    out = out.join(home).join(away)
    out = out.join(compute_elo(df).set_index(df.match_id))

    out = add_diffs_and_history_flag(out)
    out = out.join(implied_probs(df).set_index(df.match_id))
    out["FTR"] = df.set_index("match_id")["FTR"]
    return out.reset_index()


def main() -> None:
    matches = load_matches()
    features = build_features(matches)
    features.to_csv(OUTPUT_FILE, index=False)
    print(f"{len(features)} linhas x {features.shape[1]} colunas -> "
          f"{OUTPUT_FILE.relative_to(ROOT)}")

    # Histórico do Elo pós-jogo (para o dashboard; não é usado como feature)
    _, history, _ = run_elo(matches)
    history.to_csv(ELO_HISTORY_FILE, index=False)
    print(f"Histórico do Elo -> {ELO_HISTORY_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
