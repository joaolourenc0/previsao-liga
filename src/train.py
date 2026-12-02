"""Treino e avaliação dos modelos com divisão temporal.

- Treino:     2017/18 a 2023/24 (2016/17 serve só de aquecimento do Elo)
- Validação:  2024/25, para escolher hiperparâmetros e o melhor modelo
- Teste:      2025/26, usado uma única vez no fim
- 2026/27 fica de fora (previsões ao vivo)

Para o teste, cada modelo é reajustado em treino + validação com os
hiperparâmetros escolhidos na validação.

As odds da Bet365 não entram como feature: servem apenas de baseline.

Uso:
    python src/train.py
"""

import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "processed" / "features.csv"
MODELS_DIR = ROOT / "models"
MODEL_FILE = MODELS_DIR / "best_model.pkl"
RESULTS_FILE = MODELS_DIR / "results.csv"
EVAL_PREDICTIONS_FILE = MODELS_DIR / "eval_predictions.csv"
SUMMARY_FILE = MODELS_DIR / "summary.json"

TRAIN_SEASONS = [f"{y}/{(y + 1) % 100:02d}" for y in range(2017, 2024)]
VAL_SEASON = "2024/25"
TEST_SEASON = "2025/26"

# Ordem das classes: H=0, D=1, A=2
CLASSES = ["H", "D", "A"]
LABEL = {c: i for i, c in enumerate(CLASSES)}
ODDS_COLS = ["b365_prob_H", "b365_prob_D", "b365_prob_A"]
NON_FEATURES = {"match_id", "Season", "Date", "HomeTeam", "AwayTeam", "FTR",
                "enough_history", *ODDS_COLS}
SEED = 42


# ---------------------------------------------------------------- métricas
def brier(y: np.ndarray, proba: np.ndarray) -> float:
    """Brier multiclasse: média da soma dos erros quadráticos pelas 3 classes."""
    onehot = np.eye(len(CLASSES))[y]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate(y: np.ndarray, proba: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y, proba.argmax(axis=1)),
        "log_loss": log_loss(y, proba, labels=range(len(CLASSES))),
        "brier": brier(y, proba),
    }


# ---------------------------------------------------------------- baselines
class AlwaysHome:
    """Prevê sempre vitória da casa; as probabilidades são as frequências do treino."""

    def fit(self, X, y):
        self.proba_ = np.bincount(y, minlength=len(CLASSES)) / len(y)
        return self

    def predict_proba(self, X):
        p = np.tile(self.proba_, (len(X), 1))
        # garante que a classe prevista (argmax) é H, mesmo que não fosse a mais frequente
        p[:, LABEL["H"]] = np.maximum(p[:, LABEL["H"]], p.max(axis=1) + 1e-9)
        return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- modelos
def logreg(C: float) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=C, max_iter=2000)),
    ])


def random_forest(max_depth, min_samples_leaf) -> RandomForestClassifier:
    # sklearn >= 1.4 aceita NaN nas árvores, mas imputamos para ser explícito
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=500, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features="sqrt", n_jobs=-1, random_state=SEED)),
    ])


def xgboost(max_depth, learning_rate, n_estimators) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss",
        max_depth=max_depth, learning_rate=learning_rate, n_estimators=n_estimators,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        random_state=SEED, n_jobs=-1)


# Cada candidato: (nome, colunas usadas, lista de (descrição dos parâmetros, estimador))
def candidates(features: list[str]) -> list[tuple[str, list[str], list[tuple[str, object]]]]:
    return [
        ("Sempre casa", features, [("-", AlwaysHome())]),
        ("Só Elo (LogReg elo_diff)", ["elo_diff"], [("C=1", logreg(1.0))]),
        ("Regressão logística", features,
         [(f"C={C}", logreg(C)) for C in [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0]]),
        ("Random Forest", features,
         [(f"max_depth={d}, min_leaf={l}", random_forest(d, l))
          for d, l in product([4, 6, 10, 16, None], [10, 30, 60])]),
        ("XGBoost", features,
         [(f"max_depth={d}, lr={lr}, n={n}", xgboost(d, lr, n))
          for d, lr, n in product([2, 3, 4], [0.02, 0.05], [100, 300])]),
    ]


# ---------------------------------------------------------------- importâncias
def feature_importance(model, features: list[str]) -> pd.Series:
    est = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    else:  # regressão logística: média do |coeficiente| (features escalonadas) pelas classes
        values = np.abs(est.coef_).mean(axis=0)
    return pd.Series(values, index=features).sort_values(ascending=False)


# ---------------------------------------------------------------- main
def main() -> None:
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
    features = [c for c in df.columns if c not in NON_FEATURES]

    train = df[df.Season.isin(TRAIN_SEASONS)]
    val = df[df.Season == VAL_SEASON]
    test = df[df.Season == TEST_SEASON]
    train_val = pd.concat([train, val])
    y = {name: part.FTR.map(LABEL).to_numpy()
         for name, part in [("train", train), ("val", val), ("test", test), ("train_val", train_val)]}

    print(f"Treino: {len(train)} jogos ({TRAIN_SEASONS[0]}–{TRAIN_SEASONS[-1]}) | "
          f"Validação: {len(val)} ({VAL_SEASON}) | Teste: {len(test)} ({TEST_SEASON})")
    print(f"{len(features)} features\n")

    rows = []
    fitted = {}
    eval_preds = []  # probabilidades por jogo, para a calibração no dashboard

    def keep(name: str, split: str, part: pd.DataFrame, proba: np.ndarray) -> None:
        eval_preds.append(pd.DataFrame({
            "modelo": name, "conjunto": split, "match_id": part.match_id.to_numpy(),
            "FTR": part.FTR.to_numpy(), "prob_H": proba[:, 0], "prob_D": proba[:, 1],
            "prob_A": proba[:, 2]}))

    # Bet365: não há nada a treinar
    for split, part in [("validação", val), ("teste", test)]:
        proba = part[ODDS_COLS].to_numpy()
        rows.append({"modelo": "Bet365 (odds implícitas)", "params": "-", "conjunto": split,
                     **evaluate(y["val" if split == "validação" else "test"], proba)})
        keep("Bet365 (odds implícitas)", split, part, proba)

    for name, cols, grid in candidates(features):
        # 1) escolher hiperparâmetros pelo log loss na validação
        best = None
        for params, est in grid:
            model = clone(est) if not isinstance(est, AlwaysHome) else AlwaysHome()
            model.fit(train[cols], y["train"])
            score = evaluate(y["val"], model.predict_proba(val[cols]))
            if best is None or score["log_loss"] < best[2]["log_loss"]:
                best = (params, est, score, model.predict_proba(val[cols]))
        params, est, val_score, val_proba = best
        keep(name, "validação", val, val_proba)
        rows.append({"modelo": name, "params": params, "conjunto": "validação", **val_score})

        # 2) reajustar em treino + validação e avaliar no teste (uma vez)
        final = clone(est) if not isinstance(est, AlwaysHome) else AlwaysHome()
        final.fit(train_val[cols], y["train_val"])
        test_proba = final.predict_proba(test[cols])
        keep(name, "teste", test, test_proba)
        rows.append({"modelo": name, "params": params, "conjunto": "teste",
                     **evaluate(y["test"], test_proba)})
        fitted[name] = {"model": final, "features": cols, "params": params,
                        "val_log_loss": val_score["log_loss"], "test_proba": test_proba}
        print(f"  {name}: {params} (log loss val = {val_score['log_loss']:.4f})")

    results = pd.DataFrame(rows)
    table = results.pivot_table(index=["modelo", "params"], columns="conjunto",
                                values=["accuracy", "log_loss", "brier"], sort=False)
    table = table.reorder_levels([1, 0], axis=1)[["validação", "teste"]].round(4)
    print("\n=== Resultados ===")
    print(table.to_string())

    # Melhor modelo (entre os modelos treinados) pelo log loss na validação
    best_name = min((n for n in fitted if n != "Sempre casa"),
                    key=lambda n: fitted[n]["val_log_loss"])
    best = fitted[best_name]
    print(f"\nMelhor modelo (log loss na validação): {best_name} [{best['params']}]")

    # Matriz de confusão no teste
    pred = best["test_proba"].argmax(axis=1)
    cm = pd.DataFrame(confusion_matrix(y["test"], pred, labels=range(len(CLASSES))),
                      index=[f"real {c}" for c in CLASSES],
                      columns=[f"prev {c}" for c in CLASSES])
    print(f"\nMatriz de confusão no teste ({TEST_SEASON}):")
    print(cm.to_string())
    print(f"Empates previstos: {(pred == LABEL['D']).sum()} de {len(pred)} "
          f"(empates reais: {(y['test'] == LABEL['D']).sum()})")

    imp = feature_importance(best["model"], best["features"])
    print("\nTop 10 features:")
    print(imp.head(10).round(4).to_string())

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"name": best_name, "params": best["params"], "model": best["model"],
                 "features": best["features"], "classes": CLASSES,
                 "trained_on": TRAIN_SEASONS + [VAL_SEASON]}, MODEL_FILE)
    results.to_csv(RESULTS_FILE, index=False)
    pd.concat(eval_preds, ignore_index=True).to_csv(EVAL_PREDICTIONS_FILE, index=False)
    summary = {"best_model": best_name, "params": best["params"],
               "train_seasons": TRAIN_SEASONS, "val_season": VAL_SEASON,
               "test_season": TEST_SEASON,
               "top_features": imp.head(10).round(4).to_dict()}
    SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModelo guardado em {MODEL_FILE.relative_to(ROOT)}; "
          f"métricas em {RESULTS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
