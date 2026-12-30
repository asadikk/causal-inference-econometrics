"""Raw downloads -> analysis-ready files in data/processed/.

    python -m scootdid.build

Produces
  stations.parquet      one row per Divvy station: coordinates, pilot-zone membership,
                        signed distance to the zone boundary, community area, scooter exposure
  station_day.parquet   station x day counts (2017-2019): trip starts and ends, split by
                        rider type, distance band and time of day
  scooter_daily.parquet citywide e-scooter trips per day during the 2019 pilot
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

RAW = Path("data/raw")
OUT = Path("data/processed")
LAT0 = 41.88
KX, KY = 111_320 * np.cos(np.radians(LAT0)), 110_540   # metres per degree near Chicago
MILE = 1609.34

PILOT_START, PILOT_END = pd.Timestamp("2019-06-15"), pd.Timestamp("2019-10-15")


# ------------------------------------------------------------------ geometry helpers
def xy(lon, lat):
    return np.asarray(lon) * KX, np.asarray(lat) * KY


def load_polygon(path: Path):
    gj = json.loads(path.read_text())
    feats = gj["features"] if "features" in gj else [gj]
    return unary_union([shape(f["geometry"]) for f in feats])


def project_geom(geom):
    from shapely.ops import transform
    return transform(lambda x, y, z=None: (np.asarray(x) * KX, np.asarray(y) * KY), geom)


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------ Divvy trips
STD = ["trip_id", "start_time", "end_time", "bikeid", "tripduration", "from_station_id",
       "from_station_name", "to_station_id", "to_station_name", "usertype", "gender", "birthyear"]


def _csv_members(zpath: Path):
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            base = n.split("/")[-1]
            if n.lower().endswith(".csv") and "__MACOSX" not in n and base.startswith("Divvy_Trips"):
                yield n, z.read(n)


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    sample = s.iloc[0]
    if "/" in sample:   # 2017 files: m/d/Y H:M[:S]
        return pd.to_datetime(s, format="%m/%d/%Y %H:%M:%S", errors="coerce").fillna(
            pd.to_datetime(s, format="%m/%d/%Y %H:%M", errors="coerce"))
    return pd.to_datetime(s.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="coerce")


def iter_trip_files():
    """Yield one tidy DataFrame per quarterly CSV (2017-2019), reading only the needed columns."""
    for zpath in sorted(RAW.glob("Divvy_Trips_201[789]_*.zip")):
        for name, blob in _csv_members(zpath):
            # positions are identical in every file even where the header text differs
            df = pd.read_csv(io.BytesIO(blob), header=0, dtype=str, usecols=[1, 4, 5, 7, 9])
            df.columns = ["start_time", "tripduration", "from_station_id", "to_station_id", "usertype"]
            out = pd.DataFrame({
                "start": _parse_dates(df["start_time"]),
                "from_id": pd.to_numeric(df["from_station_id"], errors="coerce"),
                "to_id": pd.to_numeric(df["to_station_id"], errors="coerce"),
                "member": df["usertype"].str.strip().isin(["Subscriber", "Member", "member"]),
            })
            del df
            n, bad = len(out), out["start"].isna().mean()
            out = out.dropna(subset=["start", "from_id", "to_id"])
            out[["from_id", "to_id"]] = out[["from_id", "to_id"]].astype("int32")
            print(f"  {zpath.name}/{name.split('/')[-1]}: {n:,} trips (unparsed dates {bad:.2%})", flush=True)
            yield out


def aggregate(tr: pd.DataFrame, co: pd.DataFrame, inside: pd.Series) -> pd.DataFrame:
    tr = tr[tr.from_id.isin(co.index) & tr.to_id.isin(co.index)].copy()
    a, b = co.loc[tr.from_id].to_numpy(), co.loc[tr.to_id].to_numpy()
    tr["dist_m"] = haversine_m(a[:, 0], a[:, 1], b[:, 0], b[:, 1]).astype("float32")
    tr["date"] = tr["start"].dt.normalize()
    hr, wd = tr["start"].dt.hour, tr["start"].dt.dayofweek
    tr["peak"] = (wd < 5) & hr.isin([7, 8, 9, 16, 17, 18])
    tr["band"] = pd.cut(tr["dist_m"], [-1, 1, MILE, 2 * MILE, np.inf], labels=["loop", "lt1mi", "1to2mi", "gt2mi"])
    tr["to_inside"] = tr["to_id"].map(inside).fillna(False).astype(bool)
    g = tr.groupby(["from_id", "date"])
    sd = pd.DataFrame({"starts": g.size(), "starts_member": g["member"].sum(), "starts_peak": g["peak"].sum(),
                       "starts_to_inside": g["to_inside"].sum(), "dist_sum_m": g["dist_m"].sum()})
    bands = tr.groupby(["from_id", "date", "band"], observed=False).size().unstack("band", fill_value=0)
    bands.columns = [f"starts_{c}" for c in bands.columns]
    sd = sd.join(bands)
    ends = tr.groupby(["to_id", "date"]).size().rename("ends")
    sd.index.names = ["station_id", "date"]; ends.index.names = ["station_id", "date"]
    return sd.join(ends, how="outer").fillna(0)


# ------------------------------------------------------------------ station coordinates
def station_coords() -> pd.DataFrame:
    parts = []
    z = RAW / "Divvy_Trips_2020_Q1.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zz:
            n = [m for m in zz.namelist() if m.endswith(".csv") and "__MACOSX" not in m][0]
            d = pd.read_csv(io.BytesIO(zz.read(n)), usecols=["start_station_id", "start_lat", "start_lng"])
        d = d.dropna().groupby("start_station_id")[["start_lat", "start_lng"]].median().reset_index()
        parts.append(d.rename(columns={"start_station_id": "station_id", "start_lat": "lat", "start_lng": "lon"}).assign(src="2020Q1"))
    z = RAW / "Divvy_Trips_2017_Q3Q4.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zz:
            n = [m for m in zz.namelist() if "Stations" in m and m.endswith(".csv") and "__MACOSX" not in m]
            if n:
                d = pd.read_csv(io.BytesIO(zz.read(n[0])))
                d = d.rename(columns={"id": "station_id", "latitude": "lat", "longitude": "lon"})
                parts.append(d[["station_id", "lat", "lon"]].assign(src="2017stations"))
    st = pd.concat(parts).drop_duplicates("station_id", keep="first")
    st["station_id"] = pd.to_numeric(st["station_id"], errors="coerce")
    return st.dropna(subset=["station_id"]).astype({"station_id": int})


# ------------------------------------------------------------------ main build
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("station coordinates")
    st = station_coords()
    print(f"  {len(st)} stations with coordinates")

    zone = load_polygon(RAW / "scooter_pilot_zone_2019.geojson")
    zone_p = project_geom(zone); zone_prep = prep(zone)
    cas = json.loads((RAW / "community_areas.geojson").read_text())["features"]
    ca_geoms = [(int(float(f["properties"].get("area_numbe") or f["properties"].get("area_num_1"))),
                 f["properties"].get("community", ""), prep(shape(f["geometry"]))) for f in cas]

    st["inside"] = [zone_prep.contains(Point(lo, la)) for lo, la in zip(st.lon, st.lat)]
    px, py = xy(st.lon, st.lat)
    bd = zone_p.boundary
    dist = np.array([bd.distance(Point(a, b)) for a, b in zip(px, py)])
    st["dist_boundary_m"] = np.where(st.inside, dist, -dist)   # + inside, - outside
    ca = []
    for lo, la in zip(st.lon, st.lat):
        p = Point(lo, la)
        hit = next(((num, name) for num, name, g in ca_geoms if g.contains(p)), (np.nan, ""))
        ca.append(hit)
    st["community_area"] = [c[0] for c in ca]
    st["community_name"] = [c[1] for c in ca]

    print("e-scooter trips (2019 pilot)")
    sc = pd.read_csv(RAW / "escooter_trips_2019.csv", low_memory=False)
    sc.columns = [c.strip().lower().replace(" ", "_") for c in sc.columns]
    tcol = "start_time" if "start_time" in sc else [c for c in sc.columns if "start" in c and "time" in c][0]
    sc["date"] = pd.to_datetime(sc[tcol], errors="coerce", format="mixed").dt.normalize()
    print(f"  {len(sc):,} scooter trips; columns: {list(sc.columns)[:20]}")
    sc[["date"]].value_counts().rename("trips").reset_index().sort_values("date").to_parquet(OUT / "scooter_daily.parquet")
    pilot_days = (PILOT_END - PILOT_START).days + 1
    # exposure 1: scooter trips per day starting in the station's community area
    ca_col = [c for c in sc.columns if "start" in c and "community_area_number" in c]
    if ca_col:
        per_ca = sc.groupby(sc[ca_col[0]])["date"].size() / pilot_days
        st["scooter_trips_ca_per_day"] = st["community_area"].map(per_ca).fillna(0.0)
    # exposure 2: scooter trips per day whose (tract-centroid) start lies within 800 m of the station
    la_col = [c for c in sc.columns if "start" in c and "latitude" in c]
    lo_col = [c for c in sc.columns if "start" in c and "longitude" in c]
    if la_col and lo_col:
        pts = sc[[la_col[0], lo_col[0]]].dropna().round(5).value_counts().reset_index(name="n")
        sx, sy = xy(pts[lo_col[0]], pts[la_col[0]])
        expo = []
        for a, b in zip(px, py):
            d2 = (sx - a) ** 2 + (sy - b) ** 2
            expo.append(pts["n"].to_numpy()[d2 <= 800 ** 2].sum() / pilot_days)
        st["scooter_trips_800m_per_day"] = expo

    print("Divvy trips 2017-2019 (aggregated file by file)")
    co = st.set_index("station_id")[["lat", "lon"]]
    inside = st.set_index("station_id")["inside"]
    parts, n_all, n_kept, missing = [], 0, 0, set()
    for tr in iter_trip_files():
        n_all += len(tr)
        missing |= (set(tr.from_id) | set(tr.to_id)) - set(co.index)
        n_kept += int((tr.from_id.isin(co.index) & tr.to_id.isin(co.index)).sum())
        parts.append(aggregate(tr, co, inside))
        del tr
    sd = pd.concat(parts).groupby(level=["station_id", "date"]).sum()
    print(f"  {n_all:,} trips; {len(missing)} station ids without coordinates; "
          f"{1 - n_kept / n_all:.2%} of trips dropped for that reason")
    sd["starts_casual"] = sd["starts"] - sd["starts_member"]
    sd["starts_offpeak"] = sd["starts"] - sd["starts_peak"]
    sd["mean_dist_m"] = np.where(sd["starts"] > 0, sd["dist_sum_m"] / sd["starts"].clip(lower=1), np.nan)
    sd = sd.drop(columns="dist_sum_m").reset_index()
    for c in sd.columns:
        if c.startswith(("starts", "ends")):
            sd[c] = sd[c].astype("int32")
    json.dump({"trips_read": n_all, "trips_kept": n_kept, "station_ids_missing_coords": sorted(int(x) for x in missing)},
              open(OUT / "build_log.json", "w"), indent=1)
    sd.to_parquet(OUT / "station_day.parquet", index=False)

    # station activity window (first/last day with any trip) to build a balanced panel later
    act = sd.groupby("station_id")["date"].agg(first_day="min", last_day="max")
    st = st.merge(act, left_on="station_id", right_index=True, how="left")
    st.to_parquet(OUT / "stations.parquet", index=False)
    print(f"done: {len(st)} stations ({int(st.inside.sum())} inside the pilot zone), {len(sd):,} station-days")


if __name__ == "__main__":
    main()
