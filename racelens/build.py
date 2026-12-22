"""Turn a season into a single interactive web page."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as an
from . import data

HERE = Path(__file__).parent


def r_list(v, nd=0):
    return [None if not np.isfinite(x) else (int(round(x)) if nd == 0 else round(float(x), nd))
            for x in np.asarray(v, float)]


def race(year: int, name: str) -> dict | None:
    event = f"{name} Grand Prix"
    r = data.laps(year, event, "Race")
    q = data.laps(year, event, "Qualifying")
    if r is None or q is None:
        return None
    info = data.fetch_json(year, f"{event}/Race/session_info.json") or {}
    weather = data.fetch_json(year, f"{event}/Race/weather.json") or {}
    corners = data.fetch_json(year, f"{event}/Qualifying/corners.json") or \
        data.fetch_json(year, f"{event}/Race/corners.json")
    people = {}
    for session in ("Qualifying", "Race"):
        for d in (data.fetch_json(year, f"{event}/{session}/drivers.json") or {}).get("drivers", []):
            people[d["driver"]] = {"name": f"{d['fn']} {d['ln']}", "team": d["team"],
                                   "color": f"#{d['tc']}"}

    quali, track, length = {}, None, None
    best = an.best_laps(q)
    with ThreadPoolExecutor(8) as ex:
        tels = list(ex.map(lambda b: data.telemetry(year, event, "Qualifying", b.drv, int(b.lap)),
                           best.itertuples()))
    for b, tel in zip(best.itertuples(), tels):
        lap = an.resample(tel, b.time) if tel else None
        quali[b.drv] = {"time": round(b.time, 3), "tyre": b.compound}
        if lap is None:
            continue
        quali[b.drv].update(s=r_list(lap["speed"]), th=r_list(lap["throttle"]),
                            b="".join(map(str, lap["brake"])), t=r_list(lap["time"], 3))
        if track is None:
            track = [r_list(lap["x"]), r_list(lap["y"])]
            length = float(np.nanmax(tel["distance"]))
    if track is None:
        return None
    turns = {"n": [], "f": [], "g": [], "edges": [0, an.POINTS - 1]}
    if corners and corners.get("Distance"):
        order = np.argsort(corners["Distance"])
        dist = np.array(corners["Distance"], float)[order]
        num = [corners["CornerNumber"][i] for i in order]
        groups = an.corner_groups(dist)
        turns = {"n": num, "f": r_list(dist / length, 4),
                 "g": [f"{num[g[0]]}-{num[g[-1]]}" if len(g) > 1 else str(num[g[0]])
                       for g in groups],
                 "edges": an.corner_edges(dist, groups, length)}

    r = r.sort_values(["drv", "lap"])
    r["gap"] = an.gaps(r)
    laps = {}
    for drv, g in r.groupby("drv"):
        last = g.dropna(subset=["lap"]).iloc[-1]
        laps[drv] = {"lap": r_list(g.lap), "time": r_list(g.time, 3), "pos": r_list(g.pos),
                     "gap": r_list(g.gap, 1), "ses": r_list(g.sesT, 2),
                     "tyre": "".join(c[0] for c in g.compound), "stint": r_list(g.stint),
                     "clean": "", "end": None if pd.isna(last.pos) else int(last.pos),
                     "n": int(last.lap)}
    clean = an.clean_laps(r)
    pace = clean.groupby("drv").time.median()
    ok = set(clean.index)
    for drv, g in r.groupby("drv"):
        laps[drv]["clean"] = "".join("1" if i in ok else "0" for i in g.index)
        laps[drv]["pace"] = None if drv not in pace else round(float(pace[drv]), 3)
    total = int(max(v["n"] for v in laps.values()))
    order = sorted(laps, key=lambda d: (-laps[d]["n"], laps[d]["end"] or 99))
    # Laps when most of the field was under yellow flags, a safety car or a red flag.
    flag = r.groupby("lap").status.apply(lambda s: s.str.contains("[4567]").mean() > 0.5)
    temp = [t for t in weather.get("wTT", []) if t != "None"]
    return {"year": year, "event": event, "date": str(info.get("t0_date", ""))[:10], "laps": total,
            "drivers": {d: people.get(d, {"name": d, "team": "", "color": "#888888"})
                        for d in set(laps) | set(quali)},
            "order": order, "quali": quali, "race": laps, "track": track, "turns": turns,
            "length": round(length), "tyres": an.tyre_model(r),
            "neutral": [int(i) for i in flag.index[flag]],
            "temp": round(float(np.median(temp))) if temp else None,
            "rain": bool(any(v is True for v in weather.get("wR", []))
                         or r.compound.isin(["INTERMEDIATE", "WET"]).mean() > 0.05)}


def collect(year: int, only: list[str] | None = None) -> list[dict]:
    races = []
    for name in only or data.EVENTS:
        d = race(year, name)
        if d:
            races.append(d)
            t = d["tyres"]
            print(f"{d['date']}  {d['event']:<28} {len(d['race'])} drivers"
                  + (f", tyre model error {t['cv_model']}s vs {t['cv_no_age']}s without tyre age"
                     if t else ", no tyre model (wet or too few laps)"))
    return sorted(races, key=lambda d: d["date"])


def season(year: int | None = None, out: str = "site/index.html",
           only: list[str] | None = None) -> Path:
    # Without a year, show this season, or last season until the first race is run.
    now = datetime.now(timezone.utc).year
    for y in [year] if year else [now, now - 1]:
        races = collect(y, only)
        if races:
            break
    else:
        raise SystemExit(f"No races found for {year or now}")
    classics = [] if year or only else [d for y0, name in data.CLASSICS for d in collect(y0, [name])]
    payload = {"year": y, "races": races, "classics": classics, "source": data.SOURCE,
               "generated": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (HERE / "dashboard.html").read_text(encoding="utf-8")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html.replace("__DATA__", text), encoding="utf-8")
    print(f"{len(races)} race{'' if len(races) == 1 else 's'}, {path.stat().st_size / 1e6:.1f} MB, written to {path}")
    return path
