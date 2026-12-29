# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/heldout_metrics.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Extended metrics on the frozen held-out predictions (additional, post hoc).

Reads the predictions written once by workflow/heldout_test.py and changes no model.
The metrics below were added after the single test run and are reported as such.

Flow regimes (per-gauge thresholds from the TRAINING period, before 2011-07-11):
  low     flow <= Q10
  medium  Q10 < flow < Q90
  high    flow >= Q90
  Q95+    flow >= Q95        (pre-specified regime, kept for continuity)
  Q99+    flow >= Q99        (pre-specified regime, kept for continuity)
  all     every day

Metrics per regime and model: RMSE, MAE, bias, PBIAS, NSE, Pearson r, KGE and its
components r, alpha (sim std / obs std) and beta (sim mean / obs mean).
NSE and KGE inside a regime are conditional on that regime's own mean and spread.

Improvement relative to the raw NWM: percent reduction for RMSE and MAE,
percentage-point reduction in |PBIAS|, and absolute change for NSE, r and KGE
(percent change is undefined for skill scores that can be negative).

Uncertainty: station-block bootstrap (whole gauges resampled) of model minus raw
NWM for every pooled metric, 95% percentile intervals.

Outputs (results/heldout_test/):
  extended_regime_metrics.csv    pooled metrics and improvements by regime
  extended_station_metrics.csv   every gauge x regime x model
  extended_station_summary.csv   medians across gauges, gauges improved
  extended_bootstrap_ci.csv      bootstrap intervals for model minus NWM
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("NWM_flow", "residual_w3", "residual_w10")
TRAIN_END = "2011-07-11"
ERROR_METRICS = ("rmse_cms", "mae_cms")
SKILL_METRICS = ("nse", "r", "kge")


def metrics(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    out = {"days": len(obs)}
    err = sim - obs
    out["rmse_cms"] = float(np.sqrt(np.mean(err**2))) if len(obs) else np.nan
    out["mae_cms"] = float(np.mean(np.abs(err))) if len(obs) else np.nan
    out["bias_cms"] = float(np.mean(err)) if len(obs) else np.nan
    total = obs.sum()
    out["pbias_pct"] = float(100 * err.sum() / total) if total > 0 else np.nan
    var = np.sum((obs - obs.mean()) ** 2) if len(obs) else 0.0
    out["nse"] = float(1 - np.sum(err**2) / var) if var > 0 else np.nan
    ok = len(obs) > 2 and obs.std() > 0 and sim.std() > 0
    r = float(np.corrcoef(obs, sim)[0, 1]) if ok else np.nan
    alpha = float(sim.std() / obs.std()) if ok else np.nan
    beta = float(sim.mean() / obs.mean()) if len(obs) and obs.mean() > 0 else np.nan
    out["r"], out["kge_alpha"], out["kge_beta"] = r, alpha, beta
    out["kge"] = (
        float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
        if np.isfinite([r, alpha, beta]).all()
        else np.nan
    )
    return out


def improvement(model_row, nwm_row):
    out = {}
    for m in ERROR_METRICS:
        base = nwm_row[m]
        out[f"{m}_reduction_pct"] = 100 * (base - model_row[m]) / base if base > 0 else np.nan
    out["abs_pbias_reduction_pp"] = abs(nwm_row["pbias_pct"]) - abs(model_row["pbias_pct"])
    for m in SKILL_METRICS:
        out[f"{m}_change"] = model_row[m] - nwm_row[m]
    return out


def regime_masks(df):
    return {
        "low": df.flow_cms.le(df.q10),
        "medium": df.flow_cms.gt(df.q10) & df.flow_cms.lt(df.q90),
        "high": df.flow_cms.ge(df.q90),
        "Q95+": df.flow_cms.ge(df.q95),
        "Q99+": df.flow_cms.ge(df.q99),
        "all": pd.Series(True, index=df.index),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("predictions", type=Path, help="results/heldout_test/heldout_predictions.csv")
    p.add_argument("data", type=Path, help="data_model_input.parquet (for training thresholds)")
    p.add_argument("out", type=Path, help="output folder, e.g. results/heldout_test")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--expect-rows", default="41955", help="'none' to skip")
    a = p.parse_args()

    pred = pd.read_csv(a.predictions, dtype={"station_id": "string"}, parse_dates=["datetime"])
    if a.expect_rows != "none" and len(pred) != int(a.expect_rows):
        raise ValueError(f"Expected {a.expect_rows} held-out rows, found {len(pred)}.")
    if pred.duplicated(["station_id", "datetime"]).any():
        raise ValueError("Duplicate station-days in predictions.")
    if not np.isfinite(pred[["flow_cms", *MODELS]].to_numpy(float)).all():
        raise ValueError("Non-finite flows in predictions.")

    train = pd.read_parquet(a.data, columns=["station_id", "datetime", "flow_cms"])
    train["station_id"] = train.station_id.astype("string")
    train["datetime"] = pd.to_datetime(train.datetime)
    train = train.loc[train.datetime.lt(TRAIN_END) & train.station_id.isin(pred.station_id)]
    q = train.groupby("station_id").flow_cms.quantile([0.10, 0.90, 0.95, 0.99]).unstack()
    for col, level in (("q10", 0.10), ("q90", 0.90)):
        pred[col] = pred.station_id.map(q[level])
    # The predictions already carry training Q95/Q99; confirm they match.
    for col, level in (("q95", 0.95), ("q99", 0.99)):
        if not np.allclose(pred[col], pred.station_id.map(q[level])):
            raise ValueError(f"{col} in predictions does not match training thresholds.")
    if pred[["q10", "q90"]].isna().any().any():
        raise ValueError("Missing training thresholds for some gauges.")

    masks = regime_masks(pred)

    # Pooled metrics and improvements by regime
    rows = []
    for regime, mask in masks.items():
        sub = pred.loc[mask]
        base = metrics(sub.flow_cms, sub.NWM_flow)
        for m in MODELS:
            row = metrics(sub.flow_cms, sub[m])
            row.update(regime=regime, model=m, gauges=sub.station_id.nunique())
            row.update(improvement(row, base))
            rows.append(row)
    pooled = pd.DataFrame(rows)

    # Station by station
    st_rows = []
    for regime, mask in masks.items():
        for station, g in pred.loc[mask].groupby("station_id"):
            base = metrics(g.flow_cms, g.NWM_flow)
            for m in MODELS:
                row = metrics(g.flow_cms, g[m])
                row.update(regime=regime, station=station, model=m)
                row.update(improvement(row, base))
                st_rows.append(row)
    station = pd.DataFrame(st_rows)
    summ = []
    for (regime, m), g in station.groupby(["regime", "model"]):
        row = {"regime": regime, "model": m, "gauges": len(g)}
        for k in ("rmse_cms", "mae_cms", "pbias_pct", "nse", "r", "kge", "kge_alpha", "kge_beta"):
            row[f"median_{k}"] = g[k].median()
        if m != "NWM_flow":
            row["gauges_rmse_improved"] = int((g.rmse_cms_reduction_pct > 0).sum())
            row["gauges_kge_improved"] = int((g.kge_change > 0).sum())
            row["gauges_abs_pbias_improved"] = int((g.abs_pbias_reduction_pp > 0).sum())
        summ.append(row)
    summary = pd.DataFrame(summ)

    # Station-block bootstrap of model minus NWM
    rng = np.random.default_rng(0)
    idx_by_station = {s: g.index.to_numpy() for s, g in pred.groupby("station_id")}
    stations = list(idx_by_station)
    keys = ["rmse_cms", "mae_cms", "pbias_pct", "nse", "r", "kge"]
    draws = []
    for _ in range(a.bootstrap):
        pick = rng.integers(0, len(stations), len(stations))
        idx = np.concatenate([idx_by_station[stations[i]] for i in pick])
        boot = pred.loc[idx]
        bmasks = regime_masks(boot)
        for regime, mask in bmasks.items():
            sub = boot.loc[mask]
            if sub.empty:
                continue
            base = metrics(sub.flow_cms, sub.NWM_flow)
            for m in MODELS[1:]:
                row = metrics(sub.flow_cms, sub[m])
                d = {f"{k}": row[k] - base[k] for k in keys}
                d["abs_pbias_reduction_pp"] = abs(base["pbias_pct"]) - abs(row["pbias_pct"])
                d.update(regime=regime, model=m)
                draws.append(d)
    draws = pd.DataFrame(draws)
    ci = []
    for (regime, m), g in draws.groupby(["regime", "model"]):
        for k in [*keys, "abs_pbias_reduction_pp"]:
            ci.append(
                {
                    "regime": regime,
                    "model": m,
                    "metric_minus_nwm": k,
                    "ci95_low": float(np.nanpercentile(g[k], 2.5)),
                    "ci95_high": float(np.nanpercentile(g[k], 97.5)),
                }
            )
    ci = pd.DataFrame(ci)
    point = pooled.loc[pooled.model != "NWM_flow"].set_index(["regime", "model"])
    nwm = pooled.loc[pooled.model == "NWM_flow"].set_index("regime")

    def point_value(r):
        if r.metric_minus_nwm == "abs_pbias_reduction_pp":
            return point.loc[(r.regime, r.model), "abs_pbias_reduction_pp"]
        return (
            point.loc[(r.regime, r.model), r.metric_minus_nwm]
            - nwm.loc[r.regime, r.metric_minus_nwm]
        )

    ci.insert(3, "estimate", ci.apply(point_value, axis=1))

    a.out.mkdir(parents=True, exist_ok=True)
    order = ["regime", "model", "days", "gauges"]
    pooled = pooled[order + [c for c in pooled.columns if c not in order]]
    pooled.to_csv(a.out / "extended_regime_metrics.csv", index=False)
    station.to_csv(a.out / "extended_station_metrics.csv", index=False)
    summary.to_csv(a.out / "extended_station_summary.csv", index=False)
    ci.to_csv(a.out / "extended_bootstrap_ci.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show = [
        "regime",
        "model",
        "days",
        "gauges",
        "rmse_cms",
        "mae_cms",
        "pbias_pct",
        "nse",
        "r",
        "kge",
        "kge_alpha",
        "kge_beta",
    ]
    print("\nPOOLED METRICS BY FLOW REGIME (held-out, post hoc)")
    print(pooled[show].round(3).to_string(index=False))
    print("\nIMPROVEMENT RELATIVE TO RAW NWM")
    imp = [
        c for c in pooled.columns if c.endswith(("_pct", "_pp", "_change")) and c != "pbias_pct"
    ]
    print(
        pooled.loc[pooled.model != "NWM_flow", ["regime", "model", *imp]]
        .round(3)
        .to_string(index=False)
    )
    print("\nSTATION SUMMARY (medians across gauges; gauges improved)")
    print(summary.round(3).to_string(index=False))
    print(f"\nBOOTSTRAP 95% INTERVALS, model minus raw NWM ({a.bootstrap} station-block draws)")
    print(ci.round(3).to_string(index=False))
    print(f"\nSaved 4 tables to {a.out}")


if __name__ == "__main__":
    main()
