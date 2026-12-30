"""Figures and animations for the README and the report.

    python -m scootdid.figures
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import shape

from .analysis import PILOT, POST, PROC, RES

RAW = Path("data/raw")
ASSETS = Path("assets")
C = {"inside": "#C44E52", "buffer": "#DD8452", "control": "#4C72B0"}
LABEL = {"inside": "Inside pilot zone", "buffer": "Buffer (<1 km outside)", "control": "Control (>1 km outside)"}
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def _geoms(path):
    gj = json.loads(Path(path).read_text())
    return [shape(f["geometry"]) for f in gj.get("features", [gj])]


def _draw(ax, geoms, **kw):
    for g in geoms:
        for poly in getattr(g, "geoms", [g]):
            x, y = poly.exterior.xy
            ax.fill(x, y, **kw) if kw.get("facecolor") not in (None, "none") else ax.plot(x, y, **{k: v for k, v in kw.items() if k != "facecolor"})


def _basemap(ax):
    if (RAW / "community_areas.geojson").exists():
        _draw(ax, _geoms(RAW / "community_areas.geojson"), color="#bbbbbb", lw=0.4)
    _draw(ax, _geoms(RAW / "scooter_pilot_zone_2019.geojson"), facecolor="#C44E52", alpha=0.10, lw=0)
    _draw(ax, _geoms(RAW / "scooter_pilot_zone_2019.geojson"), color="#C44E52", lw=1.2)
    ax.set_aspect(1 / np.cos(np.radians(41.88))); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_map(st, panel):
    s18 = panel[(panel.year == 2018) & panel.date.dt.strftime("%m-%d").between("06-15", "10-15")]
    vol = s18.groupby("station_id")["starts"].sum()
    fig, ax = plt.subplots(figsize=(4.6, 5.6))
    _basemap(ax)
    for g in ("control", "buffer", "inside"):
        d = st[st.group == g]
        ax.scatter(d.lon, d.lat, s=3 + 40 * np.sqrt(d.station_id.map(vol).fillna(0) / vol.max()),
                   color=C[g], alpha=0.75, lw=0, label=f"{LABEL[g]} (n={len(d)})")
    ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.9, markerscale=1.5)
    ax.set_xlim(st.lon.min() - 0.03, st.lon.max() + 0.02); ax.set_ylim(st.lat.min() - 0.02, st.lat.max() + 0.02)
    ax.set_title("Divvy stations and the 2019 e-scooter pilot zone", fontsize=9)
    fig.savefig(ASSETS / "fig_map.png", bbox_inches="tight"); plt.close(fig)


def weekly_gap(panel):
    """Mean log(1+trips) inside minus control, by calendar week and year."""
    q = panel[panel.group != "buffer"]
    w = q.groupby(["year", "cweek", "group"])["ly_starts"].mean().unstack("group")
    return (w["inside"] - w["control"]).unstack("year")


def fig_trends(panel):
    gap = weekly_gap(panel)
    base = gap[[2017, 2018]].mean(axis=1)
    x = pd.Timestamp("2019-01-01") + pd.to_timedelta(gap.index * 7 + 3, "D")
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    for y, c, lw in [(2017, "#9aa5b1", 1), (2018, "#5b6b7a", 1), (2019, "#C44E52", 1.8)]:
        axes[0].plot(x, gap[y], color=c, lw=lw, label=str(y))
    axes[0].set_ylabel("inside − control\nmean log(1+trips)")
    axes[0].legend(fontsize=7, frameon=False, ncol=3)
    axes[1].plot(x, gap[2019] - base, color="#C44E52", lw=1.6)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("2019 gap minus\n2017–18 average")
    for ax in axes:
        ax.axvspan(*PILOT, color="#C44E52", alpha=0.08, lw=0)
    axes[0].text(PILOT[0] + pd.Timedelta(days=3), axes[0].get_ylim()[1], "scooter pilot", va="top", fontsize=7, color="#C44E52")
    axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    fig.savefig(ASSETS / "fig_trends.png", bbox_inches="tight"); plt.close(fig)


def fig_event(es, pre_p=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    pct = lambda v: 100 * (np.exp(v) - 1)
    ax.fill_between(es.k, pct(es.lo), pct(es.hi), color="#C44E52", alpha=0.15, lw=0)
    ax.plot(es.k, pct(es.coef), "o-", color="#C44E52", ms=3, lw=1.2)
    ax.axhline(0, color="k", lw=0.6)
    end = (PILOT[1] - PILOT[0]).days / 7
    ax.axvspan(-0.5, end, color="#C44E52", alpha=0.06, lw=0)
    ax.axvline(-0.5, color="k", lw=0.6, ls=":"); ax.axvline(end, color="k", lw=0.6, ls=":")
    ax.set_xlabel("weeks since the pilot began (June 15, 2019)")
    ax.set_ylabel("effect on Divvy trips (%)")
    if pre_p is not None:
        ax.text(0.01, 0.04, f"joint pre-trend test p = {pre_p:.2f}", transform=ax.transAxes, fontsize=7)
    fig.savefig(ASSETS / "fig_event_study.png", bbox_inches="tight"); plt.close(fig)


def fig_specs(main):
    m = main[main.term.isin(["inside_pilot", "fake"])].iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(m) + 0.8))
    y = np.arange(len(m))
    col = ["#888888" if ("DiD," in s or "Placebo" in s) else "#C44E52" for s in m.spec]
    ax.errorbar(m.pct, y, xerr=[m.pct - m.pct_lo, m.pct_hi - m.pct], fmt="none", ecolor=col, lw=1.2)
    ax.scatter(m.pct, y, color=col, zorder=3, s=18)
    ax.set_yticks(y, m.spec); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("estimated change in Divvy trips during the pilot (%)")
    fig.savefig(ASSETS / "fig_specifications.png", bbox_inches="tight"); plt.close(fig)


def fig_outcomes(out):
    o = out[out.term == "inside_pilot"].iloc[::-1]
    p = out[out.term == "inside_post"].set_index("spec").reindex(o.spec)
    fig, ax = plt.subplots(figsize=(5.8, 0.36 * len(o) + 0.9))
    y = np.arange(len(o))
    ax.errorbar(o.pct, y + 0.12, xerr=[o.pct - o.pct_lo, o.pct_hi - o.pct], fmt="o", color="#C44E52", ms=4, lw=1.2, label="during pilot")
    ax.errorbar(p.pct, y - 0.12, xerr=[p.pct - p.pct_lo, p.pct_hi - p.pct], fmt="s", color="#4C72B0", ms=3.5, lw=1.0, label="after pilot (Oct 16–Nov 30)")
    ax.set_yticks(y, o.spec); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change at stations inside the zone (%)"); ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.savefig(ASSETS / "fig_outcomes.png", bbox_inches="tight"); plt.close(fig)


def fig_dose(sc, col="scooter_trips_800m_per_day"):
    s = sc[sc.group == "inside"].dropna(subset=[col])
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.scatter(s[col], 100 * (np.exp(s.D) - 1), s=10, alpha=0.5, color="#C44E52", lw=0)
    q = pd.qcut(s[col].rank(method="first"), 5, labels=False)
    b = s.groupby(q).agg(x=(col, "mean"), y=("D", "mean"))
    ax.plot(b.x, 100 * (np.exp(b.y) - 1), "o-", color="k", ms=5, lw=1.2, label="quintile means")
    cm = sc.loc[sc.group == "control", "D"].mean()
    ax.axhline(100 * (np.exp(cm) - 1), color="#4C72B0", lw=1, ls="--", label="control-station mean")
    ax.set_xscale("symlog", linthresh=10); ax.set_xlim(left=0)
    ax.set_xlabel("scooter trips per day starting within 800 m\nof the station (pilot average, census-tract centroids)")
    ax.set_ylabel("station's 2019 pilot-window\nchange vs 2017–18 (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(ASSETS / "fig_dose_response.png", bbox_inches="tight"); plt.close(fig)


def fig_ri(null, obs, p):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.hist(100 * np.asarray(null), bins=60, color="#9aa5b1")
    ax.axvline(100 * obs, color="#C44E52", lw=2)
    ax.set_xlabel("difference in station contrast, treated − other (log points × 100)")
    ax.set_ylabel("permutations")
    ax.text(0.02, 0.92, f"observed = {100 * obs:.1f}\nrandomization p = {p:.3f}", transform=ax.transAxes, fontsize=7, va="top")
    fig.savefig(ASSETS / "fig_randomization.png", bbox_inches="tight"); plt.close(fig)


def gif_weekly_map(panel, st):
    """Week-by-week 2019: each station's ridership relative to its own 2017-18 level for that week,
    after removing the citywide (control) change, with the scooter pilot switching on and off."""
    from PIL import Image
    q = panel.copy()
    wk = q.groupby(["station_id", "year", "cweek"])["ly_starts"].mean().unstack("year")
    rel = (wk[2019] - wk[[2017, 2018]].mean(axis=1)).rename("rel").reset_index()
    rel = rel.merge(st[["station_id", "group", "lat", "lon"]], on="station_id")
    ctrl = rel[rel.group == "control"].groupby("cweek")["rel"].mean()
    rel["rel_adj"] = rel["rel"] - rel["cweek"].map(ctrl)
    # smooth with a centred 3-week window so the map is readable
    rel = rel.sort_values(["station_id", "cweek"])
    rel["sm"] = rel.groupby("station_id")["rel_adj"].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
    sc = pd.read_parquet(PROC / "scooter_daily.parquet")
    sc["cweek"] = (sc.date.dt.dayofyear - 1) // 7
    scw = sc.groupby("cweek")["trips"].sum()
    gap = rel[rel.group == "inside"].groupby("cweek")["rel_adj"].mean()
    weeks = sorted(rel.cweek.unique())
    frames = []
    for w in weeks:
        d = rel[rel.cweek == w]
        date = pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(w) * 7)
        on = PILOT[0] - pd.Timedelta(days=6) <= date <= PILOT[1]
        fig = plt.figure(figsize=(7.2, 5.0), dpi=100)
        ax = fig.add_axes([0.0, 0.15, 0.55, 0.75]); _basemap(ax)
        sca = ax.scatter(d.lon, d.lat, c=100 * (np.exp(d.sm) - 1), cmap="RdBu", vmin=-40, vmax=40, s=14, lw=0)
        ax.set_xlim(st.lon.min() - 0.02, st.lon.max() + 0.02); ax.set_ylim(st.lat.min() - 0.02, st.lat.max() + 0.02)
        fig.text(0.02, 0.95, f"Week of {date:%b %d, 2019}", fontsize=12, fontweight="bold")
        fig.text(0.02, 0.91, "SCOOTERS ON" if on else "no scooters", fontsize=10, color="#C44E52" if on else "#555555", fontweight="bold")
        cax = fig.add_axes([0.06, 0.1, 0.42, 0.022]); cb = fig.colorbar(sca, cax=cax, orientation="horizontal")
        cb.set_label("Divvy trips vs same week of 2017–18, net of control stations (%)", fontsize=7); cb.ax.tick_params(labelsize=7)
        a1 = fig.add_axes([0.64, 0.58, 0.33, 0.3]); a2 = fig.add_axes([0.64, 0.14, 0.33, 0.3])
        xs = [pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(k) * 7) for k in scw.index]
        a1.bar(xs, scw.values / 1000, width=6, color="#C44E52", alpha=0.35)
        m = [x <= date for x in xs]
        a1.bar([x for x, k in zip(xs, m) if k], [v / 1000 for v, k in zip(scw.values, m) if k], width=6, color="#C44E52")
        a1.set_title("e-scooter trips per week (thousands)", fontsize=8); a1.tick_params(labelsize=7)
        gx = [pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(k) * 7) for k in gap.index]
        a2.plot(gx, 100 * (np.exp(gap.values) - 1), color="#cccccc", lw=1)
        sel = [i for i, x in enumerate(gx) if x <= date]
        a2.plot([gx[i] for i in sel], [100 * (np.exp(gap.values[i]) - 1) for i in sel], color="#C44E52", lw=1.6)
        a2.axhline(0, color="k", lw=0.5); a2.axvspan(*PILOT, color="#C44E52", alpha=0.08)
        a2.set_title("inside-zone stations, net change (%)", fontsize=8); a2.tick_params(labelsize=7)
        for a in (a1, a2):
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b")); a.set_xlim(pd.Timestamp("2019-03-25"), pd.Timestamp("2019-12-05"))
        buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(ASSETS / "weekly_map_2019.gif", save_all=True, append_images=frames[1:],
                   duration=[450] * (len(frames) - 1) + [2500], loop=0)


def main():
    ASSETS.mkdir(exist_ok=True)
    panel = pd.read_parquet(PROC / "panel.parquet")
    st = pd.read_parquet(PROC / "stations.parquet").merge(panel.drop_duplicates("station_id")[["station_id", "group"]], on="station_id")
    main_t = pd.read_csv(RES / "main_estimates.csv")
    inf = json.load(open(RES / "inference.json"))
    fig_map(st, panel)
    fig_trends(panel)
    fig_event(pd.read_csv(RES / "event_study.csv"), inf.get("pretrend_p"))
    fig_specs(main_t)
    fig_outcomes(pd.read_csv(RES / "outcome_estimates.csv"))
    sc = pd.read_csv(RES / "station_contrasts.csv")
    fig_dose(sc)
    fig_ri(np.load(RES / "ri_null.npy"), inf["observed"], inf["p_two_sided"])
    gif_weekly_map(panel, st)
    print("figures written to", ASSETS)


if __name__ == "__main__":
    main()
