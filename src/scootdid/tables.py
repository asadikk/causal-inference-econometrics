"""Collect the key numbers quoted in the report from results/ into results/key_numbers.json.

    python -m scootdid.tables
"""
import json
from pathlib import Path

import pandas as pd

RES = Path("results")


def main():
    m = pd.read_csv(RES / "main_estimates.csv")
    d = json.load(open(RES / "descriptives.json")); inf = json.load(open(RES / "inference.json"))
    main = m[(m.spec == "DDD (main)") & (m.term == "inside_pilot")].iloc[0]
    inside19 = d["summer_trips_by_group_year"]["inside"]["2019"]
    lost = {k: inside19 * (1 / (1 + main[k] / 100) - 1) for k in ("pct", "pct_lo", "pct_hi")}
    sc = d["scooter_trips_pilot_window"]
    loo = pd.read_csv(RES / "leave_one_area_out.csv")
    dr = pd.read_csv(RES / "dose_response.csv")
    key = {
        "main_pct": main.pct, "main_lo": main.pct_lo, "main_hi": main.pct_hi, "main_p": main.p,
        "main_p_wild": main.p_wild_ca, "main_p_rev": main.p_pilot_eq_post,
        "ri_p": inf["p_two_sided"], "ri_n": inf["n_perm"], "n_treated_areas": inf["n_treated_areas"], "n_areas": inf["n_areas"],
        "pretrend_p": inf["pretrend_p"], "inside_trips_2019": inside19, "lost": lost["pct"], "lost_lo": lost["pct_hi"], "lost_hi": lost["pct_lo"],
        "scooter_trips": sc, "per100": 100 * lost["pct"] / sc, "per100_lo": 100 * lost["pct_hi"] / sc, "per100_hi": 100 * lost["pct_lo"] / sc,
        "loo_min": loo.pct.min(), "loo_max": loo.pct.max(), **{f"n_{k}": v for k, v in d["n_stations"].items()},
        "n_station_days": d["n_station_days"],
        "dose_within_800": dr[(dr.spec.str.startswith("Dose within zone: scooter_trips_800m")) & (dr.term == "dose_pilot")].iloc[0][["coef", "p"]].to_dict(),
    }
    json.dump(key, open(RES / "key_numbers.json", "w"), indent=1, default=float)
    for k, v in key.items():
        print(k, round(v, 4) if isinstance(v, float) else v)


if __name__ == "__main__":
    main()
