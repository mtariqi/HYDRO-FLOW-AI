# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/validate_high_flow.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Retrospective validation; the held-out period is never scored."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "stations", "features", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    qc = pd.read_csv(args.stations, dtype=str)
    registry = pd.read_csv(args.features, dtype=str)
    features = registry.loc[
        registry.status.eq("include") & registry.approved.str.lower().eq("true"),
        "feature_name",
    ].tolist()
    allowed = {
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
    }
    # The benchmark's feature set is frozen for reproducibility; newly approved
    # features (e.g. s1/s2) do not enter it, but every frozen feature must stay approved.
    if not allowed <= set(features):
        raise ValueError("A benchmark feature is no longer approved in the registry.")
    features = sorted(allowed)
    eligible = qc.loc[
        qc.model_eligible.str.lower().eq("true")
        & qc.registry_status.eq("include")
        & qc.scale_flagged.str.lower().eq("false"),
        "station_id",
    ]
    if len(eligible) != 25 or qc.station_id.duplicated().any():
        raise ValueError("Unexpected station QC cohort.")
    cutoff = pd.Timestamp("2016-02-20")
    data = pd.read_parquet(
        args.data,
        columns=["station_id", "datetime", "flow_cms", *features],
        filters=[("datetime", "<", cutoff)],
    )
    data = data.loc[data.station_id.isin(eligible)].sort_values(["station_id", "datetime"])
    if (
        data.datetime.ge(cutoff).any()
        or data.datetime.isna().any()
        or data.duplicated(["station_id", "datetime"]).any()
        or not np.isfinite(data[["flow_cms", *features]]).all().all()
    ):
        raise ValueError("Invalid or out-of-scope station-days.")
    train = data.loc[data.datetime.lt("2011-07-11")]
    val = data.loc[data.datetime.ge("2011-07-11")].copy()
    if (len(train), len(val)) != (164530, 38151):
        raise ValueError("Unexpected benchmark split size.")
    for weight in (3, 10):
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1,
            random_state=42,
            early_stopping=False,
        )
        model.fit(
            train[features],
            train.flow_cms - train.NWM_flow,
            sample_weight=np.where(
                train.flow_cms >= train.flow_cms.quantile(0.95),
                weight,
                1.0,
            ),
        )
        val[f"weight_{weight}"] = (val.NWM_flow + model.predict(val[features])).clip(0)

    metrics, events = [], []
    for label, quantile in [("all", None), ("Q95", 0.95), ("Q99", 0.99)]:
        subset = val
        if quantile is not None:
            threshold = train.groupby("station_id").flow_cms.quantile(quantile)
            subset = val.loc[val.flow_cms.ge(val.station_id.map(threshold))]
        for station, group in [("pooled", subset), *subset.groupby("station_id")]:
            for name in ("NWM_flow", "weight_3", "weight_10"):
                error = group[name] - group.flow_cms
                metrics.append(
                    (label, station, name, len(group), np.sqrt((error**2).mean()), error.mean())
                )
                if quantile is None or station == "pooled":
                    continue
                blocks = group.datetime.diff().ne(pd.Timedelta(days=1)).cumsum()
                for _, event in group.groupby(blocks):
                    obs = event.loc[event.flow_cms.idxmax()]
                    pred = event.loc[event[name].idxmax()]
                    events.append(
                        (
                            label,
                            station,
                            name,
                            event.datetime.min(),
                            event.datetime.max(),
                            len(event),
                            pred[name] - obs.flow_cms,
                            (pred.datetime - obs.datetime).days,
                        )
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics, columns="regime station model days rmse_cms bias_cms".split()).to_csv(
        args.out / "metrics.csv",
        index=False,
    )
    pd.DataFrame(
        events,
        columns=(
            "regime station model start end days peak_error_cms peak_timing_error_days".split()
        ),
    ).to_csv(args.out / "events.csv", index=False)


if __name__ == "__main__":
    main()
