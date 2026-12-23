# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/ablation_climatology.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Climatology leakage ablation (Paper 1 experiment).

Trains the benchmark's residual model four ways and scores each on the
VALIDATION period only (the test period from 2016-02-20 stays unscored):

  A  baseline        10 frozen benchmark features
  B  leaky           A + stored min/max/mean/median (full-record climatology)
  C  safe            A + the same statistics recomputed from TRAINING rows only
  D  calendar        A + s1/s2

Leakage inflation = skill(B) - skill(C). If B beats C, the stored columns
were feeding the model information it could not have had.

Setup mirrors workflow/validate_high_flow.py: same eligible stations, cutoffs,
split-size check, model settings and high-flow weighting.

Usage (repository root):
  python workflow/ablation_climatology.py DATA.parquet STATION_QC.csv FEATURE_SUMMARY.csv \
      results/ablation_climatology
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BENCHMARK = [
    "dec_lat_va",
    "dec_long_va",
    "day_of_year",
    "forest_perc",
    "agri_perc",
    "imperv_perc",
    "basin_mean_slope",
    "basin_mean_elevation",
    "total_area",
    "NWM_flow",
]
CLIM = ["min", "max", "mean", "median"]
TRAIN_END, CUTOFF = "2011-07-11", "2016-02-20"


def kge(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if len(obs) < 3 or obs.std() == 0 or obs.mean() == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return 1 - np.sqrt(
        (r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2
    )


def nse(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    return 1 - ((obs - sim) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()


def detection(obs, sim, thr):
    hit = ((obs >= thr) & (sim >= thr)).sum()
    miss = ((obs >= thr) & (sim < thr)).sum()
    fa = ((obs < thr) & (sim >= thr)).sum()
    return {
        "pod": hit / (hit + miss) if hit + miss else np.nan,
        "far": fa / (hit + fa) if hit + fa else np.nan,
        "csi": hit / (hit + miss + fa) if hit + miss + fa else np.nan,
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("data", "stations", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--weight", type=float, default=3.0, help="High-flow sample weight (benchmark: 3 or 10)"
    )
    p.add_argument(
        "--expect-sizes", default="164530,38151", help="train,validation rows; 'none' to skip"
    )
    a = p.parse_args()

    qc = pd.read_csv(a.stations, dtype=str)
    eligible = qc.loc[
        qc.model_eligible.str.lower().eq("true")
        & qc.registry_status.eq("include")
        & qc.scale_flagged.str.lower().eq("false"),
        "station_id",
    ]
    registry = pd.read_csv(a.features, dtype=str)
    approved = set(
        registry.loc[
            registry.status.eq("include") & registry.approved.str.lower().eq("true"),
            "feature_name",
        ]
    )
    if not set(BENCHMARK) <= approved:
        raise ValueError("A benchmark feature is no longer approved in the registry.")

    cols = ["station_id", "datetime", "flow_cms", *BENCHMARK, *CLIM, "s1", "s2"]
    data = pd.read_parquet(a.data, columns=cols, filters=[("datetime", "<", pd.Timestamp(CUTOFF))])
    data = data.loc[data.station_id.isin(eligible)].sort_values(["station_id", "datetime"])
    if (
        data.datetime.ge(pd.Timestamp(CUTOFF)).any()
        or data.duplicated(["station_id", "datetime"]).any()
    ):
        raise ValueError("Invalid or out-of-scope station-days.")

    train = data.loc[data.datetime.lt(TRAIN_END)].copy()
    val = data.loc[data.datetime.ge(TRAIN_END)].copy()
    if a.expect_sizes != "none":
        expected = tuple(int(x) for x in a.expect_sizes.split(","))
        if (len(train), len(val)) != expected:
            raise ValueError(
                f"Unexpected split size {(len(train), len(val))}, expected {expected}."
            )

    # C: the same statistics, computed from training observations only
    safe = (
        train.groupby(["station_id", "day_of_year"])
        .flow_cms.agg(["min", "max", "mean", "median"])
        .add_prefix("train_")
        .reset_index()
    )
    train = train.merge(safe, on=["station_id", "day_of_year"], how="left")
    val = val.merge(safe, on=["station_id", "day_of_year"], how="left")  # unseen DOY -> NaN

    variants = {
        "A_baseline": BENCHMARK,
        "B_leaky_climatology": BENCHMARK + CLIM,
        "C_train_only_climatology": BENCHMARK + [f"train_{c}" for c in CLIM],
        "D_calendar_s1s2": BENCHMARK + ["s1", "s2"],
    }
    weight = np.where(train.flow_cms >= train.flow_cms.quantile(0.95), a.weight, 1.0)
    for name, feats in variants.items():
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1,
            random_state=42,
            early_stopping=False,
        )
        model.fit(train[feats], train.flow_cms - train.NWM_flow, sample_weight=weight)
        val[name] = (val.NWM_flow + model.predict(val[feats])).clip(0)
        print(f"trained {name} ({len(feats)} features)")

    q95 = train.groupby("station_id").flow_cms.quantile(0.95)
    q99 = train.groupby("station_id").flow_cms.quantile(0.99)
    val["q95"], val["q99"] = val.station_id.map(q95), val.station_id.map(q99)

    models = ["NWM_flow", *variants]
    pooled, stations = [], []
    for m in models:
        hi95, hi99 = val[val.flow_cms >= val.q95], val[val.flow_cms >= val.q99]
        per = val.groupby("station_id").apply(
            lambda g, m=m: pd.Series({"kge": kge(g.flow_cms, g[m]), "nse": nse(g.flow_cms, g[m])}),
            include_groups=False,
        )
        det = detection(val.flow_cms, val[m], val.q99)
        pooled.append(
            {
                "model": m,
                "pooled_kge": kge(val.flow_cms, val[m]),
                "pooled_nse": nse(val.flow_cms, val[m]),
                "rmse_cms": float(np.sqrt(((val[m] - val.flow_cms) ** 2).mean())),
                "rmse_q95_cms": float(np.sqrt(((hi95[m] - hi95.flow_cms) ** 2).mean())),
                "rmse_q99_cms": float(np.sqrt(((hi99[m] - hi99.flow_cms) ** 2).mean())),
                "median_station_kge": float(per.kge.median()),
                "q99_pod": det["pod"],
                "q99_far": det["far"],
                "q99_csi": det["csi"],
            }
        )
        stations.append(per.assign(model=m).reset_index())

    pooled = pd.DataFrame(pooled)
    stations = pd.concat(stations, ignore_index=True)
    b = pooled.set_index("model")
    inflation = (b.loc["B_leaky_climatology"] - b.loc["C_train_only_climatology"]).rename(
        "B_minus_C"
    )

    a.out.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(a.out / "pooled_metrics.csv", index=False)
    stations.to_csv(a.out / "station_metrics.csv", index=False)
    inflation.to_csv(a.out / "leakage_inflation.csv")

    pd.set_option("display.width", 160)
    print("\nVALIDATION METRICS (2011-07-11 to 2016-02-19; test period not scored)")
    print(pooled.round(4).to_string(index=False))
    print(
        "\nLEAKAGE INFLATION = leaky (B) minus training-only (C); "
        "positive skill / negative error = inflated"
    )
    print(inflation.round(4).to_string())
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
