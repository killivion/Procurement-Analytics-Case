"""Download the four case tables from Supabase into data/*.csv (data/ is gitignored).

Usage: python scripts/load_data.py
Uses the public publishable key from the case template (see the Supabase cell in po_risk_scoring.ipynb).
"""
from pathlib import Path

import pandas as pd
import requests

SUPABASE_URL = "https://vdpgndvedvnxrwtmvohk.supabase.co"
API_KEY = "sb_publishable_hc3knof84c84yXuTLdNYYA_88LwtPz-"
HEADERS = {"apikey": API_KEY, "Authorization": f"Bearer {API_KEY}"}
TABLES = ["lfa1", "ekko", "ekpo", "po_events"]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def fetch_table(table: str, batch_size: int = 1000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        url = f"{SUPABASE_URL}/rest/v1/{table}?limit={batch_size}&offset={offset}"
        res = requests.get(url, headers=HEADERS, timeout=60)
        res.raise_for_status()
        batch = res.json()
        rows.extend(batch)
        if len(batch) < batch_size:
            return pd.DataFrame(rows)
        offset += batch_size


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for t in TABLES:
        df = fetch_table(t)
        df.to_csv(DATA_DIR / f"{t}.csv", index=False)
        print(f"{t}: {df.shape}")
