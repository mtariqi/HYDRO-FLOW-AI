# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/heldout_block_bootstrap.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Space-time block bootstrap of held-out metrics (additional analysis, no refitting).

Daily exceedances cluster within floods, and floods are shared across nearby gauges,
so resampling single station-days or whole gauges alone can understate uncertainty.
This script resamples the frozen held-out predictions three ways and compares interval
widths:

  station   whole gauges with replacement (as in heldout_metrics.py)
  time      circular blocks of consecutive calendar days, the same dates for every
            gauge, so that shared storms stay together
  both      gauges and time blocks together

Metrics, for raw NWM and the 3x and 10x models, and as model minus raw NWM:
  daily Q99 hits, misses, false alarms, POD, FAR, CSI (training-period gauge Q99)
  Q99+ RMSE and mean bias; all-day RMSE and KGE

Usage
-----
python workflow/heldout_block_bootstrap.py results/heldout_test/heldout_predictions.csv \
    results/heldout_test --draws 2000 --block-days 30 90
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("NWM_flow", "residual_w3", "residual_w10")


def kge(o, s):
    if len(o) < 3 or o.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt(
        (r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2
    )


def scores(obs, sim, q99):
    hi_o, hi_s = obs >= q99, sim >= q99
    h, m, f = int(np.sum(hi_o & hi_s)), int(np.sum(hi_o & ~hi_s)), int(np.sum(~hi_o & hi_s))
    err = sim - obs
    return {
        "hits": h,
        "misses": m,
        "false_alarms": f,
        "pod": h / (h + m) if h + m else np.nan,
        "far": f / (h + f) if h + f else np.nan,
        "csi": h / (h + m + f) if h + m + f else np.nan,
        "q99_rmse": float(np.sqrt(np.mean(err[hi_o] ** 2))) if hi_o.any() else np.nan,
        "q99_bias": float(np.mean(err[hi_o])) if hi_o.any() else np.nan,
        "all_rmse": float(np.sqrt(np.mean(err**2))),
        "all_kge": kge(obs, sim),
    }


def evaluate(cols, idx):
    out = {}
    base = scores(cols["flow_cms"][idx], cols["NWM_flow"][idx], cols["q99"][idx])
    for m in MODELS:
        sc = (
            base
            if m == "NWM_flow"
            else scores(cols["flow_cms"][idx], cols[m][idx], cols["q99"][idx])
        )
        for k, v in sc.items():
            out[(m, k)] = v
            if m != "NWM_flow":
                out[(f"{m}_minus_NWM", k)] = v - base[k]
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("predictions", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--block-days", type=int, nargs="+", default=[30, 90])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    pred = pd.read_csv(a.predictions, dtype={"station_id": "string"}, parse_dates=["datetime"])
    stations = np.sort(pred.station_id.unique())
    dates = np.sort(pred.datetime.unique())
    s_idx = pd.Index(stations).get_indexer(pred.station_id)
    d_idx = pd.Index(dates).get_indexer(pred.datetime)
    grid = np.full((len(stations), len(dates)), -1, dtype=np.int64)
    grid[s_idx, d_idx] = np.arange(len(pred))
    cols = {c: pred[c].to_numpy(float) for c in ("flow_cms", "q99", *MODELS)}
    point = evaluate(cols, np.arange(len(pred)))

    rng = np.random.default_rng(a.seed)
    n_s, n_d = len(stations), len(dates)

    def time_sample(block):
        starts = rng.integers(0, n_d, int(np.ceil(n_d / block)))
        return ((starts[:, None] + np.arange(block)[None, :]) % n_d).ravel()[:n_d]

    schemes = [("station", None)] + [(f"time_{b}d", b) for b in a.block_days]
    schemes += [(f"both_{b}d", b) for b in a.block_days]
    rows = []
    for name, block in schemes:
        draws = []
        for _ in range(a.draws):
            st = (
                rng.integers(0, n_s, n_s)
                if name.startswith(("station", "both"))
                else np.arange(n_s)
            )
            dt = time_sample(block) if block else np.arange(n_d)
            idx = grid[np.ix_(st, dt)].ravel()
            draws.append(evaluate(cols, idx[idx >= 0]))
        d = pd.DataFrame(draws)
        for key in d.columns:
            lo, hi = np.nanpercentile(d[key], [2.5, 97.5])
            rows.append(
                {
                    "scheme": name,
                    "model": key[0],
                    "metric": key[1],
                    "estimate": point[key],
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "width": hi - lo,
                    "excludes_zero": bool(key[0].endswith("minus_NWM") and (lo > 0 or hi < 0)),
                }
            )
        print(f"finished {name}")
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "block_bootstrap_ci.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    focus = res[
        res.model.str.endswith("minus_NWM")
        & res.metric.isin(["pod", "far", "csi", "q99_rmse", "q99_bias", "all_rmse", "all_kge"])
    ]
    print(f"\nMODEL MINUS RAW NWM, 95% intervals by resampling scheme ({a.draws} draws each)")
    print(focus.round(4).to_string(index=False))
    print(f"\nSaved to {a.out / 'block_bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
