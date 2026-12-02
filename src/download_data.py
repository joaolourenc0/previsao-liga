"""Descarrega os CSVs da Liga Portugal (football-data.co.uk) e junta-os num só ficheiro.

Uso:
    python src/download_data.py
"""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/P1.csv"
FIRST_SEASON = 2016  # 2016/17
LAST_SEASON = 2026   # 2026/27

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "matches.csv"

HEADERS = {"User-Agent": "previsao-liga/1.0"}


def season_code(start_year: int) -> str:
    """2025 -> '2526'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """2025 -> '2025/26'."""
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def download_season(start_year: int) -> Path | None:
    """Descarrega o CSV de uma época para data/raw/. Devolve o caminho ou None se falhar."""
    code = season_code(start_year)
    url = BASE_URL.format(code=code)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  [aviso] {season_label(start_year)}: falhou ({exc})")
        return None

    path = RAW_DIR / f"P1_{code}.csv"
    path.write_bytes(resp.content)
    print(f"  {season_label(start_year)}: {len(resp.content) / 1024:.0f} KB -> {path.name}")
    return path


def read_season(path: Path, start_year: int) -> pd.DataFrame:
    """Lê um CSV de época, limpa linhas/colunas vazias e acrescenta Season."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    df = pd.read_csv(StringIO(text), on_bad_lines="skip")
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()

    # As datas vêm como dd/mm/yy ou dd/mm/yyyy consoante a época
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df.insert(0, "Season", season_label(start_year))
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("A descarregar épocas...")
    frames = []
    for year in range(FIRST_SEASON, LAST_SEASON + 1):
        path = download_season(year)
        if path is not None:
            frames.append(read_season(path, year))

    if not frames:
        raise SystemExit("Nenhuma época descarregada.")

    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values(["Date", "Time"] if "Time" in matches else ["Date"],
                                  kind="stable").reset_index(drop=True)
    matches.to_csv(OUTPUT_FILE, index=False)
    print(f"\n{len(matches)} jogos guardados em {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
