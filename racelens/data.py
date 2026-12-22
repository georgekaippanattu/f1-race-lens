"""Download public timing and telemetry files, cached on disk."""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

SOURCE = "https://raw.githubusercontent.com/TracingInsights"
# Older races worth replaying, shown in their own group in the race menu.
CLASSICS = [(2021, "Abu Dhabi")]
CACHE = Path("data_cache")
# Races missing from a season are skipped. Add new venues here.
EVENTS = ["Australian", "Chinese", "Japanese", "Bahrain", "Saudi Arabian", "Miami",
          "Emilia Romagna", "Monaco", "Portuguese", "Barcelona", "Spanish", "Canadian", "Austrian", "British",
          "Belgian", "Hungarian", "Dutch", "Italian", "Azerbaijan", "Turkish", "Türkiye", "Singapore",
          "United States", "Mexico City", "São Paulo", "Las Vegas", "Qatar", "Abu Dhabi"]


def fetch_json(year: int, path: str):
    """Return the parsed file, or None if it doesn't exist (yet)."""
    local = CACHE / str(year) / path
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    url = f"{SOURCE}/{year}/main/{quote(path)}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(r.text, encoding="utf-8")
    return r.json()


def laps(year: int, event: str, session: str) -> pd.DataFrame | None:
    """Every lap by every driver. Missing values arrive as the text 'None'."""
    raw = fetch_json(year, f"{event}/{session}/session_laptimes.json")
    if not raw:
        return None
    n = len(raw["time"])
    d = pd.DataFrame({k: v for k, v in raw.items() if isinstance(v, list) and len(v) == n})
    d = d.mask(d == "None")
    for c in ("time", "lap", "life", "stint", "pos", "sesT", "pin", "pout"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["del"] = d["del"].eq(True)
    d["status"] = d.status.astype("string").fillna("1")
    d["compound"] = d.compound.astype("string").fillna("UNKNOWN")
    return d


def telemetry(year: int, event: str, session: str, driver: str, lap: int) -> dict | None:
    raw = fetch_json(year, f"{event}/{session}/{driver}/{lap}_tel.json")
    if not raw:
        return None
    raw = raw.get("tel", raw)
    keep = ("time", "speed", "throttle", "brake", "rel_distance", "distance", "x", "y")
    return {k: np.array([np.nan if v == "None" else float(v) for v in raw[k]]) for k in keep}
