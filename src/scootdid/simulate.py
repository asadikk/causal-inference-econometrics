"""Check the estimator on synthetic data where the true effect is known.

    python -m scootdid.simulate

Each draw makes Poisson trip counts for 130 inside and 302 control stations. Control stations
get a steeper summer peak and a stronger weekday pattern, which is the confound in the real data.
The synthetic files go through analysis.build_panel, so the check uses the same panel code and
fixed effects as the real estimates. Results: results/simulation.csv
"""
from __future__ import annotations

import os
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

from . import analysis as an

N_INSIDE, N_CONTROL = 130, 302
N_DRAWS = 50
EFFECTS = (0.0, -0.08)      # true proportional change in trips during the pilot
AMPLITUDE = {"inside": 0.8, "control": 1.2}     # log-point height of the summer peak
WEEKEND = {"inside": -0.10, "control": -0.30}   # log-point weekend shift


def synthetic_files(out: Path, effect: float, rng: np.random.Generator) -> None:
    n = N_INSIDE + N_CONTROL
    inside = np.arange(n) < N_INSIDE
    days = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-04-01", f"{y}-11-30") for y in an.YEARS]))
    doy = days.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 205) / 365)      # peaks in late July
    pilot = (days >= an.PILOT[0]) & (days <= an.PILOT[1])
    amp = np.where(inside, AMPLITUDE["inside"], AMPLITUDE["control"]) + rng.normal(0, 0.15, n)
    wkend = np.where(inside, WEEKEND["inside"], WEEKEND["control"]) + rng.normal(0, 0.10, n)
    level = rng.normal(2.3, 0.8, n)
    year_shift = rng.normal(0, 0.10, (n, len(an.YEARS)))[:, days.year.to_numpy() - an.YEARS[0]]
    weather = rng.normal(0, 0.25, len(days))            # citywide daily shock
    noise = rng.normal(0, 0.20, (n, len(days)))
    log_mu = (level[:, None] + amp[:, None] * season + wkend[:, None] * (days.dayofweek >= 5)
              + year_shift + weather + noise + np.log1p(effect) * np.outer(inside, pilot))
    pd.DataFrame({"station_id": np.repeat(np.arange(n), len(days)), "date": np.tile(days, n),
                  "starts": rng.poisson(np.exp(log_mu)).ravel()}).to_parquet(out / "station_day.parquet")
    pd.DataFrame({"station_id": np.arange(n), "inside": inside, "community_area": 1,
                  "dist_boundary_m": np.where(inside, 2000.0, -2000.0)}).to_parquet(out / "stations.parquet")


def synthetic_panel(effect: float, rng: np.random.Generator) -> pd.DataFrame:
    real = an.PROC
    with tempfile.TemporaryDirectory() as tmp:
        synthetic_files(Path(tmp), effect, rng)
        an.PROC = Path(tmp)
        try:
            p, _ = an.build_panel()
        finally:
            an.PROC = real
    week = p.date.dt.isocalendar().week.astype(int)
    p["fe_iso"] = p.groupby(["station_id", week]).ngroup()
    return p


def one_draw(effect: float, seed: int) -> list[dict]:
    warnings.filterwarnings("ignore", message="Dropped .* separation|Distribution changed")
    p = synthetic_panel(effect, np.random.default_rng(seed))
    x = "inside_pilot + inside_post"
    p19, p1819 = p[p.year == 2019], p[p.year >= 2018].copy()
    p1819["inside_summer"] = (p1819.inside & p1819.date.dt.strftime("%m-%d").between("06-15", "10-15")).astype(int)
    fits = {
        "DDD, calendar weeks (main)": an.est(f"ly_starts ~ {x} | {an.FE}", p),
        "DDD, calendar weeks, Poisson": pf.fepois(f"starts ~ {x} | {an.FE}", data=p, vcov={"CRV1": "station_id"}),
        "DDD, ISO weeks": an.est(f"ly_starts ~ {x} | {an.FE.replace('fe_sc', 'fe_iso')}", p),
        "DDD, ISO weeks, no station-weekday": an.est(f"ly_starts ~ {x} | fe_iso + fe_sy + date", p),
        "DiD, 2019 only": an.est(f"ly_starts ~ {x} | station_id + date", p19),
        "DiD, 2018 vs 2019": an.est(f"ly_starts ~ {x} + inside_summer | station_id:year + date", p1819),
    }
    rows = []
    for spec, fit in fits.items():
        for r in an.tidy(fit, ["inside_pilot", "inside_post"], spec):
            truth = 100 * effect if r["term"] == "inside_pilot" else 0.0
            rows.append({"true_effect_pct": 100 * effect, "spec": spec, "term": r["term"], "seed": seed,
                         "pct": r["pct"], "error": r["pct"] - truth, "covered": r["pct_lo"] <= truth <= r["pct_hi"]})
    return rows


def main():
    an.RES.mkdir(exist_ok=True)
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")     # one thread per worker process
    workers = min(6, max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(one_draw, *zip(*product(EFFECTS, range(N_DRAWS))))
        draws = pd.DataFrame([r for rows in results for r in rows])
    out = draws.groupby(["true_effect_pct", "spec", "term"], sort=False).agg(
        mean_pct=("pct", "mean"), sd_pct=("pct", "std"), bias=("error", "mean"),
        coverage95=("covered", "mean"), n_draws=("pct", "size")).reset_index()
    out.to_csv(an.RES / "simulation.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
