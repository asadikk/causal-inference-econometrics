"""Estimation: difference-in-differences designs for the 2019 Chicago e-scooter pilot.

    python -m scootdid.analysis

Design
------
Units are Divvy stations, observed daily from April 1 to November 30 of 2017, 2018 and 2019.
Treated stations lie inside the 2019 pilot zone. Controls lie more than 1 km outside it;
stations within 1 km outside the zone form a separate "buffer" group used to test spillovers.

The main specification is a triple difference implemented with fixed effects:
    log(1 + trips_st) = b1 * Inside_s * Pilot_t + b2 * Inside_s * PostPilot_t
                        + station x calendar-week FE + station x weekday FE + station x year FE + date FE + e_st
Station-by-calendar-week effects learn each station's own seasonal profile from 2017-2018, so a
west-side station whose summer peak differs from a lakefront station's does not bias b1.
b2 covers Oct 16 - Nov 30 2019, after scooters were withdrawn: if scooters caused the change,
it should disappear (the "reversal" test).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

PROC = Path("data/processed")
RES = Path("results")
WINDOW = ("04-01", "11-30")
YEARS = (2017, 2018, 2019)
PILOT = (pd.Timestamp("2019-06-15"), pd.Timestamp("2019-10-15"))
POST = (pd.Timestamp("2019-10-16"), pd.Timestamp("2019-11-30"))
BUFFER_M = 1000
OUTCOMES = {
    "starts": "All trips starting at station",
    "ends": "All trips ending at station",
    "starts_member": "Member (annual pass) trips",
    "starts_casual": "Casual (day pass / single ride) trips",
    "starts_lt1mi": "Trips under 1 mile",
    "starts_1to2mi": "Trips of 1-2 miles",
    "starts_gt2mi": "Trips over 2 miles",
    "starts_peak": "Weekday peak-hour trips",
    "starts_offpeak": "Off-peak trips",
}


# ------------------------------------------------------------------ panel
def build_panel(min_trips_per_year: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = pd.read_parquet(PROC / "stations.parquet")
    sd = pd.read_parquet(PROC / "station_day.parquet")
    days = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-{WINDOW[0]}", f"{y}-{WINDOW[1]}") for y in YEARS]))
    sd = sd[sd.date.isin(days)]
    # keep stations that operated throughout: enough trips in every year's window
    yearly = sd.assign(year=sd.date.dt.year).groupby(["station_id", "year"])["starts"].sum().unstack(fill_value=0)
    keep = yearly.index[(yearly.reindex(columns=list(YEARS), fill_value=0) >= min_trips_per_year).all(axis=1)]
    st = st[st.station_id.isin(keep)].copy()
    st["group"] = np.select([st.inside, st.dist_boundary_m >= -BUFFER_M], ["inside", "buffer"], "control")
    full = pd.MultiIndex.from_product([st.station_id, days], names=["station_id", "date"]).to_frame(index=False)
    p = full.merge(sd, on=["station_id", "date"], how="left").fillna(0)
    p = p.merge(st[["station_id", "group", "inside", "dist_boundary_m", "community_area"] +
                   [c for c in st.columns if c.startswith("scooter_trips")]], on="station_id")
    p["year"] = p.date.dt.year
    # calendar-aligned seasonal bins: the same calendar dates share a bin in every year
    # (ISO weeks drift by 1-2 days a year, which biases estimates when seasonality is steep)
    p["cweek"] = ((p.date.dt.dayofyear - 1 - (p.date.dt.is_leap_year & (p.date.dt.month > 2)).astype(int)) // 7).astype(int)
    p["dow"] = p.date.dt.dayofweek
    p["pilot"] = p.date.between(*PILOT).astype(int)
    p["post"] = p.date.between(*POST).astype(int)
    for g in ("inside", "buffer"):
        p[f"{g}_pilot"] = ((p.group == g) & (p.pilot == 1)).astype(int)
        p[f"{g}_post"] = ((p.group == g) & (p.post == 1)).astype(int)
    for c in OUTCOMES:
        if c in p:
            p[f"ly_{c}"] = np.log1p(p[c])
    p["ca"] = p["community_area"].fillna(-1).astype(int)
    # combined fixed-effect codes (identical to interacted effects; needed by the wild bootstrap)
    for name, cols in {"fe_sc": ["station_id", "cweek"], "fe_sd": ["station_id", "dow"], "fe_sy": ["station_id", "year"]}.items():
        p[name] = pd.factorize(pd.MultiIndex.from_frame(p[cols]))[0].astype("int32")
    return p, st


FE = "fe_sc + fe_sd + fe_sy + date"   # station x calendar week, station x weekday, station x year, date


def est(fml, data, vcov=None):
    return pf.feols(fml, data=data, vcov=vcov or {"CRV1": "station_id"})


def wild_cluster_p(d: pd.DataFrame, y: str, xs: list[str], cluster: str, B: int = 9999, seed: int = 1) -> float:
    """Restricted wild cluster bootstrap (WCR, Webb weights) p-value for H0: coef on xs[0] = 0,
    after partialling out the fixed effects (Frisch-Waugh-Lovell). Few treated clusters make
    ordinary clustered standard errors unreliable; this test stays valid in that setting."""
    from pyfixest.estimation import demean
    fe = np.column_stack([pd.factorize(d[c])[0] for c in ["fe_sc", "fe_sd", "fe_sy", "date"]]).astype(np.uint64)
    M, _ = demean(d[[y] + xs].to_numpy(float), fe, np.ones(len(d)))
    yt, X = M[:, 0], M[:, 1:]
    g = pd.factorize(d[cluster])[0]; G = g.max() + 1; N, K = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    def t_stat(beta, scores):
        meat = scores.T @ scores
        V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((N - 1) / (N - K))
        return beta[0] / np.sqrt(V[0, 0])
    beta = XtX_inv @ X.T @ yt
    e = yt - X @ beta
    agg = lambda a: np.vstack([np.bincount(g, weights=a[:, k], minlength=G) for k in range(a.shape[1])]).T
    t_obs = t_stat(beta, agg(X * e[:, None]))
    Xr = X[:, 1:]                                   # restricted model: impose coef[0] = 0
    br = np.linalg.lstsq(Xr, yt, rcond=None)[0]
    fit_r = Xr @ br; u_r = yt - fit_r
    F, S = agg(X * fit_r[:, None]), agg(X * u_r[:, None])            # G x K
    A = np.stack([np.einsum("i,ij,ik->jk", (g == c).astype(float), X, X) for c in range(G)])  # G x K x K
    rng = np.random.default_rng(seed)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
    t_b = np.empty(B)
    for b in range(B):
        w = rng.choice(webb, G)
        xty = (F + w[:, None] * S).sum(0)
        bb = XtX_inv @ xty
        scores = F + w[:, None] * S - A @ bb
        t_b[b] = t_stat(bb, scores)
    return float((np.abs(t_b) >= abs(t_obs)).mean())


def reversal_p(fit, a="inside_pilot", b="inside_post"):
    """p-value for H0: effect during the pilot equals effect after it."""
    names = list(fit.coef().index)
    if a not in names or b not in names:
        return np.nan
    R = np.zeros((1, len(names))); R[0, names.index(a)] = 1; R[0, names.index(b)] = -1
    return float(fit.wald_test(R=R).pvalue)


def tidy(fit, terms, label, **extra) -> list[dict]:
    t = fit.tidy()
    rows = []
    extra = {"p_pilot_eq_post": reversal_p(fit), **extra}
    for term in terms:
        if term in t.index:
            r = t.loc[term]
            rows.append({"spec": label, "term": term, "coef": r["Estimate"], "se": r["Std. Error"],
                         "lo": r["2.5%"], "hi": r["97.5%"], "p": r["Pr(>|t|)"],
                         "pct": 100 * (np.exp(r["Estimate"]) - 1), "pct_lo": 100 * (np.exp(r["2.5%"]) - 1),
                         "pct_hi": 100 * (np.exp(r["97.5%"]) - 1), "nobs": fit._N, **extra})
    return rows


# ------------------------------------------------------------------ specifications
def main_specs(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    core = p[p.group != "buffer"]
    terms = ["inside_pilot", "inside_post"]
    # 1. headline triple difference, station-clustered and community-area-clustered
    f = est(f"ly_starts ~ inside_pilot + inside_post | {FE}", core)
    rows += tidy(f, terms, "DDD (main)")
    f2 = est(f"ly_starts ~ inside_pilot + inside_post | {FE}", core, {"CRV1": "ca"})
    rows += tidy(f2, terms, "DDD, clustered by community area")
    rows[0]["p_wild_ca"] = wild_cluster_p(core, "ly_starts", ["inside_pilot", "inside_post"], "ca")
    # 2. Poisson pseudo-likelihood on raw counts (no log(1+y) transform)
    try:
        fp = pf.fepois(f"starts ~ inside_pilot + inside_post | {FE}", data=core, vcov={"CRV1": "station_id"})
        rows += tidy(fp, terms, "DDD, Poisson (PPML)")
    except Exception as e:
        print("PPML failed:", e)
    # 3. simpler designs used in earlier literature, for comparison
    y19 = core[core.year == 2019]
    rows += tidy(est("ly_starts ~ inside_pilot + inside_post | station_id + date", y19), terms, "DiD, 2019 only")
    y1819 = core[core.year >= 2018].copy()
    y1819["inside_summer"] = ((y1819.group == "inside") & y1819.date.dt.strftime("%m-%d").between("06-15", "10-15")).astype(int)
    rows += tidy(est("ly_starts ~ inside_pilot + inside_post + inside_summer | station_id:year + date", y1819),
                 terms, "DiD, 2018 vs 2019")
    # 4. spillovers to stations just outside the zone
    rows += tidy(est(f"ly_starts ~ inside_pilot + inside_post + buffer_pilot + buffer_post | {FE}", p),
                 terms + ["buffer_pilot", "buffer_post"], "DDD with buffer group")
    # 5. drop stations within 500 m inside the boundary (edge effects)
    deep = core[(core.group == "control") | (core.dist_boundary_m > 500)]
    rows += tidy(est(f"ly_starts ~ inside_pilot + inside_post | {FE}", deep), terms, "DDD, interior stations only")
    # 6. seasonal baseline from 2018 only; stricter activity filter
    rows += tidy(est(f"ly_starts ~ inside_pilot + inside_post | {FE}", core[core.year >= 2018]), terms, "DDD, 2018 baseline only")
    busy = core.groupby("station_id")["starts"].transform("sum") >= 3 * 1000
    rows += tidy(est(f"ly_starts ~ inside_pilot + inside_post | {FE}", core[busy]), terms, "DDD, stations with >=1,000 trips/yr")
    # 7. placebo: pretend the pilot happened in 2018 (2017-2018 data only)
    pl = core[core.year <= 2018].copy()
    pl["fake"] = ((pl.group == "inside") & pl.date.between("2018-06-15", "2018-10-15")).astype(int)
    pl["fake_post"] = ((pl.group == "inside") & pl.date.between("2018-10-16", "2018-11-30")).astype(int)
    rows += tidy(est(f"ly_starts ~ fake + fake_post | {FE}", pl), ["fake", "fake_post"], "Placebo: 2018 'pilot'")
    return pd.DataFrame(rows)


def leave_one_area_out(p: pd.DataFrame) -> pd.DataFrame:
    core = p[p.group != "buffer"]
    rows = []
    for ca in sorted(core.loc[core.group == "inside", "ca"].unique()):
        sub = core[core.ca != ca]
        rows += tidy(est(f"ly_starts ~ inside_pilot + inside_post | {FE}", sub), ["inside_pilot"], f"drop area {ca}",
                     dropped_ca=ca, n_dropped=int(core.loc[core.ca == ca, "station_id"].nunique()))
    return pd.DataFrame(rows)


def outcome_specs(p: pd.DataFrame) -> pd.DataFrame:
    core = p[p.group != "buffer"]
    rows = []
    for y, lab in OUTCOMES.items():
        if f"ly_{y}" in core:
            f = est(f"ly_{y} ~ inside_pilot + inside_post | {FE}", core)
            rows += tidy(f, ["inside_pilot", "inside_post"], lab, outcome=y,
                         base_mean=core.loc[(core.group == "inside") & (core.year == 2018) & core.date.dt.strftime("%m-%d").between("06-15", "10-15"), y].mean())
    return pd.DataFrame(rows)


def event_study(p: pd.DataFrame, lo=-10, hi=23) -> pd.DataFrame:
    core = p[p.group != "buffer"].copy()
    k = ((core.date - PILOT[0]).dt.days // 7).where(core.year == 2019, -1).clip(lo, hi)
    core["k"] = k.astype(int)
    f = est(f"ly_starts ~ i(k, inside, ref=-1) | {FE}", core)
    t = f.tidy().reset_index()
    t = t[t["Coefficient"].str.contains("k::")]
    t["k"] = t["Coefficient"].str.extract(r"k::(-?\d+)").astype(int)
    out = t.rename(columns={"Estimate": "coef", "Std. Error": "se", "2.5%": "lo", "97.5%": "hi"})[["k", "coef", "se", "lo", "hi"]]
    out = pd.concat([out, pd.DataFrame([{"k": -1, "coef": 0.0, "se": 0.0, "lo": 0.0, "hi": 0.0}])]).sort_values("k")
    # joint test that all pre-pilot coefficients are zero
    pre = [c for c in f.tidy().index if "k::" in c and int(c.split("k::")[1].split(":")[0]) < -1]
    try:
        w = f.wald_test(R=np.eye(len(f.coef()))[[list(f.coef().index).index(c) for c in pre]])
        out.attrs["pretrend_p"] = float(w.pvalue)
    except Exception as e:
        print("pretrend test failed:", e)
    return out


def dose_response(p: pd.DataFrame, st: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Continuous treatment: local scooter supply/use near each station during the pilot."""
    core = p[p.group != "buffer"].copy()
    rows = []
    for col, unit in [("scooter_trips_ca_per_day", 100), ("scooter_trips_800m_per_day", 100)]:
        if col not in core:
            continue
        core["dose_pilot"] = core["pilot"] * core[col] / unit
        core["dose_post"] = core["post"] * core[col] / unit
        rows += tidy(est(f"ly_starts ~ dose_pilot + dose_post | {FE}", core), ["dose_pilot", "dose_post"],
                     f"Dose: {col} (per {unit}/day)")
        # among treated stations only: does more scooter use mean a bigger Divvy change?
        ins = core[core.group == "inside"]
        rows += tidy(est(f"ly_starts ~ dose_pilot + dose_post | {FE}", ins), ["dose_pilot", "dose_post"],
                     f"Dose within zone: {col} (per {unit}/day)")
    return pd.DataFrame(rows), station_contrasts(p)


def station_contrasts(p: pd.DataFrame) -> pd.DataFrame:
    """Transparent station-level triple difference used for plots and randomization inference:
    D_s = [mean log(1+y) in pilot window - rest of window] in 2019
          minus the same contrast averaged over 2017-2018."""
    q = p.copy()
    q["in_win"] = q.date.dt.strftime("%m-%d").between("06-15", "10-15")
    m = q.groupby(["station_id", "year", "in_win"])["ly_starts"].mean().unstack("in_win")
    c = (m[True] - m[False]).unstack("year")
    d = (c[2019] - c[[2017, 2018]].mean(axis=1)).rename("D").reset_index()
    attrs = p.drop_duplicates("station_id")[["station_id", "group", "ca", "dist_boundary_m"] +
                                            [x for x in p.columns if x.startswith("scooter_trips")]]
    return d.merge(attrs, on="station_id")


def randomization_inference(sc: pd.DataFrame, n_perm: int = 5000, seed: int = 0) -> dict:
    """Permute treatment across community areas (clusters), keeping the number of treated areas."""
    s = sc[sc.group != "buffer"]
    treated_cas = s.loc[s.group == "inside", "ca"].unique()
    cas = s["ca"].unique()
    obs = s.loc[s.group == "inside", "D"].mean() - s.loc[s.group == "control", "D"].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        fake = set(rng.choice(cas, size=len(treated_cas), replace=False))
        mask = s["ca"].isin(fake)
        null[i] = s.loc[mask, "D"].mean() - s.loc[~mask, "D"].mean()
    return {"observed": float(obs), "p_two_sided": float((np.abs(null) >= abs(obs)).mean()),
            "n_perm": n_perm, "n_treated_areas": int(len(treated_cas)), "n_areas": int(len(cas)),
            "null": null.tolist()}


def descriptives(p: pd.DataFrame, st: pd.DataFrame) -> dict:
    summer = p.date.dt.strftime("%m-%d").between("06-15", "10-15")
    tot = p[summer].groupby(["group", "year"])["starts"].sum().unstack()
    sc = pd.read_parquet(PROC / "scooter_daily.parquet")
    return {"n_stations": st.group.value_counts().to_dict(), "n_station_days": int(len(p)),
            "summer_trips_by_group_year": {g: {int(y): int(v) for y, v in r.items()} for g, r in tot.iterrows()},
            "scooter_trips_total": int(sc.trips.sum()),
            "scooter_trips_pilot_window": int(sc[(sc.date >= PILOT[0]) & (sc.date <= PILOT[1])].trips.sum())}


def main():
    RES.mkdir(exist_ok=True)
    p, st = build_panel()
    print(f"panel: {len(p):,} station-days; groups: {st.group.value_counts().to_dict()}")
    p.to_parquet(PROC / "panel.parquet", index=False)
    m = main_specs(p); m.to_csv(RES / "main_estimates.csv", index=False); print(m[["spec", "term", "pct", "pct_lo", "pct_hi", "p"]].round(3).to_string())
    o = outcome_specs(p); o.to_csv(RES / "outcome_estimates.csv", index=False)
    leave_one_area_out(p).to_csv(RES / "leave_one_area_out.csv", index=False)
    es = event_study(p); es.to_csv(RES / "event_study.csv", index=False)
    dr, sc = dose_response(p, st); dr.to_csv(RES / "dose_response.csv", index=False); sc.to_csv(RES / "station_contrasts.csv", index=False)
    ri = randomization_inference(sc)
    json.dump({k: v for k, v in ri.items() if k != "null"} | {"pretrend_p": es.attrs.get("pretrend_p")},
              open(RES / "inference.json", "w"), indent=1)
    np.save(RES / "ri_null.npy", np.array(ri["null"]))
    json.dump(descriptives(p, st), open(RES / "descriptives.json", "w"), indent=1)
    print("RI:", {k: v for k, v in ri.items() if k != "null"}, "pretrend p:", es.attrs.get("pretrend_p"))


if __name__ == "__main__":
    main()
