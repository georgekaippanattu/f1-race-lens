import numpy as np
import pandas as pd
import pytest

from racelens import analysis as an
from racelens import build


def fake_tel(n=700, lap=90.0, slow_from=None):
    s = np.linspace(0.0002, 0.9995, n)
    t = np.linspace(0, lap - 0.1, n)
    return {"rel_distance": s, "time": t, "speed": 200 + 50 * np.sin(8 * s),
            "throttle": np.full(n, 100.0), "brake": (s > 0.5).astype(float),
            "distance": s * 5000, "x": np.cos(6.28 * s), "y": np.sin(6.28 * s)}


def fake_race(wear={"MEDIUM": 0.08, "HARD": 0.03}, fuel=-0.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(20):
        stop = int(rng.integers(15, 35))
        first = "MEDIUM" if d % 2 else "HARD"
        second = "HARD" if d % 2 else "MEDIUM"
        for lap in range(1, 56):
            comp, life, stint = (first, lap, 1) if lap <= stop else (second, lap - stop, 2)
            t = 90 + d * 0.05 + wear[comp] * life + fuel * lap + rng.normal(0, 0.15)
            rows.append({"drv": f"D{d:02d}", "lap": lap, "time": t, "compound": comp, "life": life,
                         "stint": stint, "status": "1", "pin": 1.0 if lap == stop else np.nan,
                         "pout": 1.0 if lap == stop + 1 else np.nan, "sesT": 90.0 * lap + d})
    return pd.DataFrame(rows).astype({"status": "string", "compound": "string"})


def test_tyre_model_recovers_known_wear():
    m = an.tyre_model(fake_race())
    for k, true in (("MEDIUM", 0.08), ("HARD", 0.03)):
        w = m["wear"][k]
        assert w["s"] == pytest.approx(true, abs=0.01)
        assert w["lo"] < w["s"] < w["hi"]
    assert m["trend"] == pytest.approx(-0.05, abs=0.01)
    assert m["cv_model"] < m["cv_no_age"] < m["cv_naive"]


def test_tyre_age_does_not_help_when_tyres_do_not_wear():
    m = an.tyre_model(fake_race(wear={"MEDIUM": 0.0, "HARD": 0.0}))
    assert m["cv_model"] >= m["cv_no_age"]
    assert m["cv_model"] < m["cv_naive"]        # why the easy comparison isn't enough


def test_clean_laps_drop_stops_safety_cars_and_lap_one():
    r = fake_race()
    r.loc[r.lap == 10, "status"] = "24"
    c = an.clean_laps(r)
    assert not c.lap.isin([1, 10]).any()
    assert c.pin.isna().all() and c.pout.isna().all()


def test_no_tyre_model_for_wet_race():
    assert an.tyre_model(fake_race().assign(compound="INTERMEDIATE")) is None


def test_resample_finishes_on_the_official_time():
    lap = an.resample(fake_tel(), 90.123)
    assert len(lap["time"]) == an.POINTS
    assert lap["time"][0] == 0 and lap["time"][-1] == pytest.approx(90.123)
    assert (np.diff(lap["time"]) > 0).all()


def test_incomplete_lap_is_rejected():
    tel = {k: v[:300] for k, v in fake_tel().items()}
    assert an.resample(tel, 90.0) is None


def test_corner_gains_add_up_to_the_gap():
    a = np.linspace(0, 80.0, an.POINTS)
    b = np.linspace(0, 80.4, an.POINTS) + 0.1 * np.sin(np.linspace(0, np.pi, an.POINTS))
    dist = [400, 1200, 3000, 4100]
    edges = an.corner_edges(dist, an.corner_groups(dist), 5000)
    g = an.corner_gains(a, b, edges)
    assert len(g) == 4 and g.sum() == pytest.approx(0.4)


def test_best_lap_ignores_deleted_laps():
    q = pd.DataFrame({"drv": ["A", "A", "B"], "time": [80.0, 81.0, 80.5], "lap": [1, 2, 1],
                      "del": [True, False, False], "compound": "SOFT"})
    b = an.best_laps(q)
    assert b.drv.tolist() == ["B", "A"] and b.time.tolist() == [80.5, 81.0]


def test_leader_has_zero_gap():
    r = fake_race()
    g = an.gaps(r)
    assert g.min() == 0 and (g[r.drv == "D03"] == 3).all()


def test_close_corners_are_merged():
    assert an.corner_groups([400, 480, 900, 1000, 1100, 2000]) == [[0, 1], [2, 3, 4], [5]]


def test_new_season_takes_over_after_its_first_race(monkeypatch, tmp_path):
    class Clock(build.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 2, 1, tzinfo=tz)
    ready = {2026}
    monkeypatch.setattr(build, "datetime", Clock)
    monkeypatch.setattr(build, "collect", lambda y, only=None: [{"date": str(y)}] if y in ready else [])
    page = lambda: build.season(out=str(tmp_path / "i.html")).read_text(encoding="utf-8")  # noqa: E731
    assert '"year":2026' in page()          # winter break: keep showing last season
    ready.add(2027)
    assert '"year":2027' in page()


def test_classics_only_appear_on_the_full_season_page(monkeypatch, tmp_path):
    asked = []

    def collect(y, only=None):
        asked.append((y, only))
        return [{"date": str(y), "year": y}]
    monkeypatch.setattr(build, "collect", collect)
    build.season(year=2025, out=str(tmp_path / "a.html"))
    assert asked == [(2025, None)]
    page = build.season(out=str(tmp_path / "b.html")).read_text(encoding="utf-8")
    assert (2021, ["Abu Dhabi"]) in asked and '"classics":[{' in page and '"source":"https://' in page
