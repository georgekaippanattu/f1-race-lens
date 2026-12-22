"""The maths: comparing laps, gaps between cars, and tyre wear."""
from __future__ import annotations

import numpy as np
import pandas as pd

POINTS = 300
DRY = ["SOFT", "MEDIUM", "HARD"]


def resample(tel: dict, lap_time: float, points: int = POINTS) -> dict | None:
    """Put a lap onto an even distance grid so that two laps can be compared.

    Distance is worked out from speed, so it drifts by a few metres. Using the
    share of the lap completed, and scaling time to the official lap time,
    removes that drift at the finish line.
    """
    s, t = tel["rel_distance"], tel["time"]
    ok = np.isfinite(s) & np.isfinite(t)
    s, idx = np.unique(s[ok], return_index=True)
    if len(s) < 100 or s[-1] - s[0] < 0.95:
        return None
    s = (s - s[0]) / (s[-1] - s[0])
    t = t[ok][idx]
    t = (t - t[0]) / (t[-1] - t[0]) * lap_time
    grid = np.linspace(0, 1, points)
    out = {"time": np.interp(grid, s, t)}
    for c in ("speed", "throttle", "x", "y"):
        v = tel[c][ok][idx]
        good = np.isfinite(v)
        out[c] = np.interp(grid, s[good], v[good])
    near = np.searchsorted(s, grid).clip(0, len(s) - 1)
    out["brake"] = (tel["brake"][ok][idx][near] > 0).astype(int)
    return out


def corner_groups(corner_dist, close: float = 150.0) -> list[list[int]]:
    """Group corners less than `close` metres apart.

    The two laps can only be lined up to within a few metres. Around a tight
    chicane that error looks like a big gain in one corner and an equal loss in
    the next, so such corners are treated as one section.
    """
    d = np.asarray(corner_dist, float)
    groups = [[0]]
    for i in range(1, len(d)):
        if d[i] - d[i - 1] < close:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def corner_edges(corner_dist, groups: list[list[int]], lap_length: float,
                 points: int = POINTS) -> list[int]:
    """Split the lap halfway between corner groups. Returns grid positions."""
    d = np.asarray(corner_dist, float) / lap_length
    mid = np.array([(d[g[-1]] + d[h[0]]) / 2 for g, h in zip(groups, groups[1:])])
    return [0, *np.round(mid * (points - 1)).astype(int).tolist(), points - 1]


def corner_gains(time_a, time_b, edges: list[int]) -> np.ndarray:
    """Seconds gained by A over B in each corner section. Adds up to the full gap."""
    delta = np.asarray(time_b) - np.asarray(time_a)
    return np.diff(delta[edges])


def best_laps(q: pd.DataFrame) -> pd.DataFrame:
    """Each driver's fastest qualifying lap that wasn't deleted."""
    ok = q[q.time.notna() & ~q["del"]]
    return ok.loc[ok.groupby("drv").time.idxmin()].sort_values("time")


def gaps(r: pd.DataFrame) -> pd.Series:
    """Seconds behind whoever crossed the line first on that lap."""
    return r.sesT - r.groupby("lap").sesT.transform("min")


def clean_laps(r: pd.DataFrame) -> pd.DataFrame:
    """Racing laps only: green flag, no pit stop, no first lap, no big mistakes."""
    c = r[r.time.notna() & (r.lap > 1) & r.status.eq("1") & r.pin.isna() & r.pout.isna()
          & r.compound.isin(DRY) & r.life.notna()].copy()
    med = c.groupby("drv").time.transform("median")
    c = c[c.time < med * 1.04]
    return c[c.groupby("drv").time.transform("size") >= 8]


def design(c: pd.DataFrame, drivers: list, compounds: list) -> np.ndarray:
    cols = [(c.drv == d).to_numpy(float) for d in drivers]
    cols += [(c.compound == k).to_numpy(float) for k in compounds[1:]]
    cols += [((c.compound == k) * c.life).to_numpy(float) for k in compounds]
    cols.append(c.lap.to_numpy(float))
    return np.column_stack(cols)


def tyre_model(r: pd.DataFrame) -> dict | None:
    """Seconds lost per lap of tyre age, for each compound.

    lap time = driver + compound + wear(compound) x tyre age + trend x lap number

    The lap-number trend soaks up fuel burning off and the track gaining grip.
    It can be told apart from tyre age because drivers stop on different laps.
    Laps in one stint aren't independent, so errors are clustered by stint.
    """
    c = clean_laps(r)
    n = c.compound.value_counts()
    compounds = [k for k in DRY if n.get(k, 0) >= 60]
    c = c[c.compound.isin(compounds)]
    if not compounds or len(c) < 200:
        return None
    drivers = sorted(c.drv.unique())
    X, y = design(c, drivers, compounds), c.time.to_numpy(float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    resid = y - X @ beta
    groups = c.groupby(["drv", "stint"]).ngroup().to_numpy()
    G = groups.max() + 1
    scores = np.zeros((G, X.shape[1]))
    np.add.at(scores, groups, X * resid[:, None])
    cov = bread @ (scores.T @ scores) @ bread * G / (G - 1)
    se = np.sqrt(np.diag(cov))
    base = len(drivers) + len(compounds) - 1
    return {
        "wear": {k: {"s": round(float(beta[base + i]), 4),
                     "lo": round(float(beta[base + i] - 1.96 * se[base + i]), 4),
                     "hi": round(float(beta[base + i] + 1.96 * se[base + i]), 4),
                     "laps": int(n[k]), "max": int(c[c.compound == k].life.max())}
                 for i, k in enumerate(compounds)},
        "trend": round(float(beta[-1]), 4),
        "rmse": round(float(np.sqrt((resid ** 2).mean())), 3), "laps": int(len(c)),
        **holdout(c, drivers, compounds, groups)}


def holdout(c, drivers, compounds, groups, folds: int = 5, repeats: int = 20) -> dict:
    """Error on whole stints the model wasn't shown, against two simpler methods.

    cv_naive:  each driver's average lap. Easy to beat, because every car gets
               faster as it burns fuel.
    cv_no_age: the same model without tyre age. Beating this is what shows that
               tyre age matters.

    One random split can flatter either side, so this averages many.
    """
    X, y = design(c, drivers, compounds), c.time.to_numpy(float)
    base = len(drivers) + len(compounds) - 1
    plain = np.delete(X, range(base, base + len(compounds)), axis=1)
    drv = c.drv.to_numpy()
    totals = {"cv_model": [], "cv_no_age": [], "cv_naive": []}
    for seed in range(repeats):
        order = np.random.default_rng(seed).permutation(groups.max() + 1) % folds
        errors = {k: [] for k in totals}
        for f in range(folds):
            test = order[groups] == f
            use = test & np.isin(drv, drv[~test])
            if not use.any():
                continue
            for k, m in (("cv_model", X), ("cv_no_age", plain)):
                beta, *_ = np.linalg.lstsq(m[~test], y[~test], rcond=None)
                errors[k].append(y[use] - m[use] @ beta)
            avg = c[~test].groupby("drv").time.mean()
            errors["cv_naive"].append(y[use] - c.drv[use].map(avg).to_numpy())
        for k, e in errors.items():
            totals[k].append(np.sqrt((np.concatenate(e) ** 2).mean()))
    return {k: round(float(np.mean(v)), 3) for k, v in totals.items()}
