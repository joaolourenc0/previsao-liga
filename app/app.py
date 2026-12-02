"""Dashboard de previsões da Liga Portugal.

Uso:
    streamlit run app/app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

FILES = {
    "matches": PROCESSED / "matches.csv",
    "predictions": PROCESSED / "predictions.csv",
    "elo": PROCESSED / "elo_history.csv",
    "results": MODELS / "results.csv",
    "eval": MODELS / "eval_predictions.csv",
    "summary": MODELS / "summary.json",
}

# ---------------------------------------------------------------- estilo (tema escuro)
SURFACE = "#191919"     # superfície dos gráficos
PAGE = "#0b0b0b"        # fundo da página
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Resultados 1/X/2: primeiras três cores categóricas (validadas em conjunto, modo escuro)
OUTCOMES = ["H", "D", "A"]
OUTCOME_LABEL = {"H": "Vitória da casa (1)", "D": "Empate (X)", "A": "Vitória fora (2)"}
OUTCOME_SHORT = {"H": "1", "D": "X", "A": "2"}
OUTCOME_COLOR = {"H": "#338ced", "D": "#e76624", "A": "#00a888"}
SERIES_1 = "#338ced"
GOOD, NEUTRAL, CRITICAL = "#0aac23", "#474747", "#dc3c3d"
DISAGREEMENT_PP = 10

st.set_page_config(page_title="Previsão Liga Portugal", page_icon="⚽", layout="wide")

st.markdown(f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1300px; }}
.legend {{ display:flex; gap:1.2rem; color:{INK_2}; font-size:0.85rem; margin:0.2rem 0 1rem; }}
.legend span.sw {{ display:inline-block; width:10px; height:10px; border-radius:2px;
                   margin-right:6px; vertical-align:middle; }}
.match-title {{ font-size:1.1rem; font-weight:600; margin-bottom:0; }}
.match-sub {{ color:{INK_2}; font-size:0.85rem; margin-bottom:0.3rem; }}
.chip {{ display:inline-block; width:28px; height:28px; line-height:28px; text-align:center;
         border-radius:4px; font-weight:700; color:#ffffff; margin-right:4px; }}
</style>
""", unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK, size=13), margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor=PAGE, bordercolor=AXIS, font=dict(family=FONT, color=INK)),
        legend=dict(font=dict(color=INK_2), bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
        separators=", ",  # decimais com vírgula, milhares com espaço
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_layout(**layout)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def legend_html() -> str:
    items = "".join(f'<div><span class="sw" style="background:{OUTCOME_COLOR[o]}"></span>'
                    f'{OUTCOME_LABEL[o]}</div>' for o in OUTCOMES)
    return f'<div class="legend">{items}</div>'


# ---------------------------------------------------------------- dados (em cache)
def mtime(key: str) -> float:
    path = FILES[key]
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load_csv(key: str, _mtime: float, dates: tuple = ()) -> pd.DataFrame | None:
    path = FILES[key]
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=list(dates))


def data(key: str, dates: tuple = ()) -> pd.DataFrame | None:
    # o mtime entra na chave da cache: se o ficheiro mudar, volta a ler
    return load_csv(key, mtime(key), dates)


@st.cache_data
def load_summary(_mtime: float) -> dict:
    path = FILES["summary"]
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def missing(name: str, command: str) -> None:
    st.warning(f"Falta o ficheiro **{name}**. Corre `{command}` e recarrega a página.", icon="⚠️")


@st.cache_data
def team_games(_mtime: float) -> pd.DataFrame:
    """Jogos do ponto de vista de cada equipa (uma linha por equipa e jogo)."""
    m = load_csv("matches", _mtime, ("Date",))
    cols = ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    m = m[cols]
    home = m.assign(team=m.HomeTeam, opponent=m.AwayTeam, venue="Casa", gf=m.FTHG, ga=m.FTAG,
                    res=m.FTR.map({"H": "V", "D": "E", "A": "D"}))
    away = m.assign(team=m.AwayTeam, opponent=m.HomeTeam, venue="Fora", gf=m.FTAG, ga=m.FTHG,
                    res=m.FTR.map({"H": "D", "D": "E", "A": "V"}))
    g = pd.concat([home, away], ignore_index=True)
    g["pts"] = g.res.map({"V": 3, "E": 1, "D": 0})
    return g.sort_values(["team", "Date"]).reset_index(drop=True)


@st.cache_data
def elo_table(_elo_mtime: float, _matches_mtime: float) -> pd.DataFrame:
    """Ranking Elo da época atual."""
    elo = load_csv("elo", _elo_mtime, ("Date",))
    season = elo.Season.max()
    teams = elo.loc[elo.Season == season, "team"].unique()
    rows = []
    for t in teams:
        h = elo[elo.team == t]
        now = h.elo.iloc[-1]
        before = h.elo.iloc[-6] if len(h) >= 6 else np.nan
        rows.append({"Equipa": t, "Elo": now, "Δ 5 jogos": now - before,
                     "Jogos na época": int((h.Season == season).sum())})
    table = pd.DataFrame(rows).sort_values("Elo", ascending=False).reset_index(drop=True)
    table.insert(0, "Posição", np.arange(1, len(table) + 1))
    return table


# ---------------------------------------------------------------- página: próxima jornada
def prob_bars(row: pd.Series, has_odds: bool) -> go.Figure:
    sources = [("Modelo", "prob")] + ([("Bet365", "b365_prob")] if has_odds else [])
    fig = go.Figure()
    for o in OUTCOMES:
        vals = [row[f"{prefix}_{o}"] for _, prefix in sources]
        fig.add_trace(go.Bar(
            y=[name for name, _ in sources], x=vals, orientation="h", name=OUTCOME_LABEL[o],
            marker=dict(color=OUTCOME_COLOR[o], line=dict(color=PAGE, width=2),
                        cornerradius=4),
            text=[pct(v) if v >= 0.08 else "" for v in vals], textposition="inside",
            insidetextanchor="middle", textfont=dict(color="#ffffff", size=13),
            hovertemplate="%{y} · " + OUTCOME_LABEL[o] + ": %{x:.1%}<extra></extra>",
        ))
    style_fig(fig, height=60 + 38 * len(sources), barmode="stack", showlegend=False,
              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
              margin=dict(l=0, r=0, t=4, b=4), bargap=0.25)
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK_2, size=13))
    return fig


def match_card(row: pd.Series) -> None:
    has_odds = pd.notna(row.b365_prob_H)
    with st.container(border=True):
        when = row.Date.strftime("%d/%m/%Y")
        if isinstance(row.Time, str):
            when += f" · {row.Time}"
        st.markdown(f'<p class="match-title">{row.HomeTeam} <span style="color:{INK_2}">vs</span> '
                    f'{row.AwayTeam}</p><p class="match-sub">{when} · Elo {row.home_elo:.0f} vs '
                    f'{row.away_elo:.0f}</p>', unsafe_allow_html=True)
        show(prob_bars(row, has_odds))

        fav = max(OUTCOMES, key=lambda o: row[f"prob_{o}"])
        st.caption(f"Resultado mais provável segundo o modelo: **{OUTCOME_LABEL[fav]}** "
                   f"({pct(row[f'prob_{fav}'])})")
        if has_odds:
            diffs = {o: (row[f"prob_{o}"] - row[f"b365_prob_{o}"]) * 100 for o in OUTCOMES}
            o = max(diffs, key=lambda k: abs(diffs[k]))
            if abs(diffs[o]) > DISAGREEMENT_PP:
                st.warning(f"**Discordância de {abs(diffs[o]):.0f} p.p.** em "
                           f"{OUTCOME_LABEL[o]}: modelo {pct(row[f'prob_{o}'])} vs "
                           f"Bet365 {pct(row[f'b365_prob_{o}'])}", icon="⚠️")
        else:
            st.caption("Sem odds da Bet365 para este jogo.")
        if not row.enough_history:
            st.caption("ℹ️ Histórico insuficiente (ex.: equipa promovida): algumas features "
                       "foram imputadas, por isso a previsão é menos fiável.")


def page_next_round() -> None:
    st.title("Próxima jornada")
    pred = data("predictions", ("Date",))
    if pred is None:
        missing("data/processed/predictions.csv", "python src/predict.py")
        return
    if pred.empty:
        st.info("Neste momento não há jogos da Liga Portugal no ficheiro de próximos jogos do "
                "football-data.co.uk (costuma ser publicado poucos dias antes de cada jornada). "
                "Corre `python src/predict.py` mais perto da jornada para atualizar.", icon="📅")
        return

    pred = pred.sort_values(["Date", "Time"]).reset_index(drop=True)
    st.caption(f"{len(pred)} jogos · modelo: {pred.model.iloc[0]} · "
               f"atualizado em {pred.generated_at.iloc[0]}. "
               f"Destaque quando modelo e Bet365 diferem mais de {DISAGREEMENT_PP} p.p.")
    st.markdown(legend_html(), unsafe_allow_html=True)

    cols = st.columns(2, gap="medium")
    for i, row in pred.iterrows():
        with cols[i % 2]:
            match_card(row)

    with st.expander("Ver tabela"):
        t = pred[["Date", "Time", "HomeTeam", "AwayTeam", "prob_H", "prob_D", "prob_A",
                  "b365_prob_H", "b365_prob_D", "b365_prob_A"]].copy()
        t["Date"] = t.Date.dt.strftime("%d/%m/%Y")
        t.columns = ["Data", "Hora", "Casa", "Fora", "Modelo 1", "Modelo X", "Modelo 2",
                     "Bet365 1", "Bet365 X", "Bet365 2"]
        st.dataframe(t.style.format({c: "{:.0%}" for c in t.columns[4:]}, na_rep="—"),
                     hide_index=True, width="stretch")


# ---------------------------------------------------------------- página: desempenho
def metrics_table(results: pd.DataFrame) -> pd.DataFrame:
    wide = results.pivot_table(index=["modelo", "params"], columns="conjunto",
                               values=["accuracy", "log_loss", "brier"], sort=False)
    names = {"accuracy": "Accuracy", "log_loss": "Log loss", "brier": "Brier"}
    out = pd.DataFrame(index=wide.index)
    for split in ["validação", "teste"]:
        for m in ["accuracy", "log_loss", "brier"]:
            out[f"{names[m]} ({split})"] = wide[(m, split)]
    out = out.reset_index().rename(columns={"modelo": "Modelo", "params": "Hiperparâmetros"})
    return out


def confusion_fig(df: pd.DataFrame, title: str) -> go.Figure:
    pred = df[["prob_H", "prob_D", "prob_A"]].to_numpy().argmax(axis=1)
    real = df.FTR.map({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()
    cm = np.zeros((3, 3), dtype=int)
    for r, p in zip(real, pred):
        cm[r, p] += 1
    labels = [OUTCOME_LABEL[o] for o in OUTCOMES]
    # escala sequencial de um só tom (azul), do fundo escuro ao azul claro
    scale = [[0, "#1c2633"], [0.5, "#1b64be"], [1, "#84b9f3"]]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale=scale, showscale=False, xgap=2, ygap=2,
        text=cm, texttemplate="%{text}", textfont=dict(size=16, color="#ffffff"),
        hovertemplate="Real: %{y}<br>Previsto: %{x}<br>%{z} jogos<extra></extra>"))
    style_fig(fig, 380, title=title)
    fig.update_xaxes(title="Previsto", side="bottom", showgrid=False)
    fig.update_yaxes(title="Real", autorange="reversed", showgrid=False)
    return fig


def calibration_fig(df: pd.DataFrame, title: str) -> go.Figure:
    bins = np.linspace(0, 1, 11)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibração perfeita",
                             line=dict(color=AXIS, width=2, dash="dot"), hoverinfo="skip"))
    for o in OUTCOMES:
        p = df[f"prob_{o}"].to_numpy()
        hit = (df.FTR == o).to_numpy()
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        pts = [(p[idx == b].mean(), hit[idx == b].mean(), (idx == b).sum())
               for b in range(10) if (idx == b).sum() >= 5]
        if not pts:
            continue
        x, y, n = map(np.array, zip(*pts))
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=OUTCOME_LABEL[o], customdata=n,
            line=dict(color=OUTCOME_COLOR[o], width=2),
            marker=dict(size=9, color=OUTCOME_COLOR[o], line=dict(color=SURFACE, width=2)),
            hovertemplate=OUTCOME_LABEL[o] + "<br>Prevista: %{x:.0%}<br>Real: %{y:.0%}"
                          "<br>%{customdata} jogos<extra></extra>"))
    style_fig(fig, 380, title=title, hovermode="closest",
              legend=dict(orientation="h", y=-0.2, x=0, font=dict(color=INK_2)))
    fig.update_xaxes(title="Probabilidade prevista", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Frequência real", range=[0, 1], tickformat=".0%")
    return fig


def importance_fig(top: dict, model_name: str) -> go.Figure:
    s = pd.Series(top).sort_values()
    measure = ("|coeficiente| médio, features escalonadas" if "logística" in model_name.lower()
               else "importância no modelo")
    fig = go.Figure(go.Bar(
        x=s.values, y=s.index, orientation="h",
        marker=dict(color=SERIES_1, cornerradius=4),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    style_fig(fig, 380, title=f"10 features mais importantes ({measure})", bargap=0.35)
    fig.update_yaxes(showgrid=False)
    return fig


def page_performance() -> None:
    st.title("Desempenho dos modelos")
    results = data("results")
    evals = data("eval")
    summary = load_summary(mtime("summary"))
    if results is None or evals is None:
        missing("models/results.csv / models/eval_predictions.csv", "python src/train.py")
        return

    best = summary.get("best_model", "")
    if summary:
        st.caption(f"Treino: {summary['train_seasons'][0]} a {summary['train_seasons'][-1]} · "
                   f"validação: {summary['val_season']} (escolha de hiperparâmetros) · "
                   f"teste: {summary['test_season']} (avaliado uma só vez). "
                   f"Melhor modelo pelo log loss na validação: **{best}** ({summary['params']}).")

    table = metrics_table(results)
    num_cols = table.columns[2:]
    styled = (table.style
              .format({c: "{:.3f}" for c in num_cols}, decimal=",")
              .highlight_max(subset=[c for c in num_cols if c.startswith("Accuracy")],
                             props=f"font-weight:700; color:{GOOD}")
              .highlight_min(subset=[c for c in num_cols if not c.startswith("Accuracy")],
                             props=f"font-weight:700; color:{GOOD}"))
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption("A verde, o melhor valor de cada coluna. Accuracy: mais alto é melhor. "
               "Log loss e Brier: mais baixo é melhor. A Bet365 é só uma referência: "
               "as odds não entram como feature nos modelos.")

    st.divider()
    models = list(dict.fromkeys(evals.modelo))
    c1, c2, _ = st.columns([2, 1, 2])
    model = c1.selectbox("Modelo", models, index=models.index(best) if best in models else 0)
    split = c2.segmented_control("Conjunto", ["validação", "teste"], default="teste") or "teste"
    sel = evals[(evals.modelo == model) & (evals.conjunto == split)]

    left, right = st.columns(2, gap="medium")
    with left:
        show(confusion_fig(sel, f"Matriz de confusão · {split}"))
        n_draws_pred = int((sel[["prob_H", "prob_D", "prob_A"]].to_numpy().argmax(axis=1) == 1).sum())
        st.caption(f"Empates previstos: **{n_draws_pred}** de {len(sel)} jogos "
                   f"(empates reais: {(sel.FTR == 'D').sum()}). Um empate raramente é o "
                   "resultado mais provável, por isso o modelo quase nunca o escolhe.")
    with right:
        show(calibration_fig(sel, f"Calibração · {split}"))
        st.caption("Jogos agrupados por probabilidade prevista (intervalos de 10%, "
                   "só com 5 ou mais jogos). Quanto mais perto da diagonal, melhor calibrado.")

    if summary.get("top_features"):
        show(importance_fig(summary["top_features"], best))


# ---------------------------------------------------------------- página: equipas
def chips(results: list[str]) -> str:
    color = {"V": GOOD, "E": NEUTRAL, "D": CRITICAL}
    return "".join(f'<span class="chip" style="background:{color[r]}">{r}</span>' for r in results)


def elo_line(hist: pd.DataFrame, team: str) -> go.Figure:
    # interrompe a linha nas épocas em que a equipa não esteve na Liga
    seasons = sorted(hist.Season.unique())
    parts = []
    for i, s in enumerate(seasons):
        parts.append(hist[hist.Season == s])
        if i + 1 < len(seasons) and int(seasons[i + 1][:4]) - int(s[:4]) > 1:
            parts.append(pd.DataFrame({"Date": [hist[hist.Season == s].Date.max()
                                                + pd.Timedelta(days=1)], "elo": [np.nan]}))
    h = pd.concat(parts)
    fig = go.Figure()
    fig.add_hline(y=1500, line=dict(color=AXIS, width=1, dash="dot"),
                  annotation_text="1500 (inicial)", annotation_font_color=INK_2,
                  annotation_position="bottom right")
    fig.add_trace(go.Scatter(x=h.Date, y=h.elo, mode="lines", name=team, connectgaps=False,
                             line=dict(color=SERIES_1, width=2),
                             hovertemplate="%{x|%d/%m/%Y}<br>Elo %{y:.0f}<extra></extra>"))
    style_fig(fig, 360, title=f"Evolução do Elo · {team}", showlegend=False, hovermode="x")
    fig.update_xaxes(showspikes=True, spikemode="across", spikecolor=AXIS, spikethickness=1,
                     spikedash="solid", showgrid=False)
    fig.update_yaxes(title="Elo")
    return fig


def page_teams() -> None:
    st.title("Equipas")
    games = team_games(mtime("matches")) if FILES["matches"].exists() else None
    elo = data("elo", ("Date",))
    if games is None or elo is None:
        missing("matches.csv / elo_history.csv", "python src/features.py")
        return

    ranking = elo_table(mtime("elo"), mtime("matches"))
    current = ranking.Equipa.tolist()
    others = sorted(set(games.team) - set(current))
    options = sorted(current) + others
    team = st.selectbox("Equipa", options,
                        index=options.index("Benfica") if "Benfica" in options else 0,
                        help="Primeiro as equipas da época atual, depois as restantes.")

    g = games[games.team == team]
    h = elo[elo.team == team]
    last5 = g.tail(5)

    c = st.columns(5)
    elo_now = h.elo.iloc[-1]
    delta5 = elo_now - h.elo.iloc[-6] if len(h) >= 6 else None
    c[0].metric("Elo atual", f"{elo_now:.0f}",
                delta=f"{delta5:+.0f} nos últimos 5 jogos" if delta5 is not None else None)
    pos = ranking.loc[ranking.Equipa == team, "Posição"]
    c[1].metric("Posição no ranking Elo", f"{pos.iloc[0]}.º" if len(pos) else "—",
                help=None if len(pos) else "A equipa não está na época atual.")
    c[2].metric("Pontos por jogo (últ. 5)", f"{last5.pts.mean():.1f}".replace(".", ","))
    c[3].metric("Golos marcados (últ. 5)", f"{last5.gf.mean():.1f}".replace(".", ","))
    c[4].metric("Golos sofridos (últ. 5)", f"{last5.ga.mean():.1f}".replace(".", ","))

    st.markdown(f'<div style="margin:0.5rem 0 1rem"><span style="color:{INK_2}; margin-right:10px">'
                f'Forma recente (do mais antigo para o mais recente):</span>{chips(last5.res.tolist())}'
                f'</div>', unsafe_allow_html=True)

    show(elo_line(h, team))

    st.subheader("Últimos 10 jogos")
    last10 = g.tail(10).merge(h[["Date", "elo"]], on="Date", how="left").iloc[::-1]
    t = pd.DataFrame({
        "Data": last10.Date.dt.strftime("%d/%m/%Y"), "Época": last10.Season,
        "Local": last10.venue, "Adversário": last10.opponent,
        "Resultado": last10.gf.astype(int).astype(str) + "-" + last10.ga.astype(int).astype(str),
        "V/E/D": last10.res, "Pontos": last10.pts, "Elo após o jogo": last10.elo.round(0),
    })
    st.dataframe(t.style.format({"Elo após o jogo": "{:.0f}"}), hide_index=True, width="stretch")


# ---------------------------------------------------------------- página: ranking Elo
def page_ranking() -> None:
    st.title("Ranking Elo")
    elo = data("elo", ("Date",))
    if elo is None:
        missing("data/processed/elo_history.csv", "python src/features.py")
        return
    ranking = elo_table(mtime("elo"), mtime("matches"))
    season = elo.Season.max()
    st.caption(f"Equipas da época {season}, ordenadas pelo Elo depois do último jogo "
               f"({elo.Date.max():%d/%m/%Y}).")

    left, right = st.columns([3, 2], gap="medium")
    with left:
        r = ranking.iloc[::-1]
        mean = ranking.Elo.mean()
        fig = go.Figure()
        fig.add_vline(x=mean, line=dict(color=AXIS, width=1, dash="dot"),
                      annotation_text=f"média {mean:.0f}", annotation_font_color=INK_2,
                      annotation_position="top")
        fig.add_trace(go.Scatter(
            x=r.Elo, y=r.Equipa, mode="markers",
            marker=dict(size=12, color=SERIES_1, line=dict(color=SURFACE, width=2)),
            customdata=np.stack([r["Posição"], r["Δ 5 jogos"].fillna(0)], axis=1),
            hovertemplate="%{customdata[0]}.º %{y}<br>Elo %{x:.0f}"
                          "<br>Δ 5 jogos: %{customdata[1]:+.0f}<extra></extra>"))
        style_fig(fig, 40 + 30 * len(r), title="Elo atual", showlegend=False,
                  margin=dict(l=10, r=20, t=50, b=10))
        fig.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=13))
        fig.update_xaxes(title="Elo")
        show(fig)
    with right:
        st.dataframe(
            ranking.style.format({"Elo": "{:.0f}", "Δ 5 jogos": "{:+.0f}"}, na_rep="—"),
            hide_index=True, width="stretch", height=38 + 35 * len(ranking))


# ---------------------------------------------------------------- navegação
with st.sidebar:
    st.markdown("### ⚽ Previsão Liga Portugal")
    if FILES["matches"].exists():
        last = data("matches", ("Date",)).Date.max()
        st.caption(f"Dados até {last:%d/%m/%Y} · fonte: football-data.co.uk")

nav = st.navigation([
    st.Page(page_next_round, title="Próxima jornada", icon=":material/sports_soccer:",
            url_path="proxima-jornada", default=True),
    st.Page(page_performance, title="Desempenho", icon=":material/insights:",
            url_path="desempenho"),
    st.Page(page_teams, title="Equipas", icon=":material/groups:", url_path="equipas"),
    st.Page(page_ranking, title="Ranking Elo", icon=":material/leaderboard:",
            url_path="ranking-elo"),
])
nav.run()
