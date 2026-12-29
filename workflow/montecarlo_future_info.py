# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/montecarlo_future_info.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Monte Carlo evaluation of the future-information test.

Simulates many synthetic gauge networks with known truth and measures how often the
test flags a stored climatology as leaky (power) and how often it wrongly flags a safe
one (false-positive rate). No collaborator data are used.

Each replicate simulates daily flow at K gauges (lognormal seasonal cycle with AR(1)
day-to-day persistence and year-to-year variability, optional wetter later period),
then builds a stored station x day-of-year maximum and minimum under one of five truths:

  leaky_full      computed over the whole record, including rows later dropped from
                  the dataset (superset), as found in the study dataset
  leaky_partial   computed through one year after the boundary only
  leaky_smoothed  computed over the whole record from 7-day moving-average flows
                  (an averaging transformation that hides exact daily values)
  safe_train      computed from training rows only (before the boundary)
  safe_reference  computed from an earlier, independent reference window

Optional quantisation rounds flows (and stored values) to a reporting resolution,
which can create coincidental ties.

Test statistic (as in provenance_round3.py): among station x day-of-year groups whose
in-dataset record maximum (minimum) falls on/after the boundary and is strictly beyond
every earlier value, S_T is the share whose stored value equals that later observation.
Two decision rules, fixed in advance:
  strict     S_T >= 0.5 with at least 20 eligible groups (leakage across most of the
             post-boundary window)
  sensitive  at least 5 matching groups and S_T >= 0.02 (any systematic leakage;
             under a safe climatology matches arise only from coincidental ties)

Usage
-----
python workflow/montecarlo_future_info.py results/montecarlo_future_info --reps 200
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

DAYS = 365
FLAG_S, MIN_GROUPS, TOL = 0.5, 20, 1e-6
SENS_HITS, SENS_S = 5, 0.02


def simulate(rng, gauges, years, sigma, trend, wet_from):
    """Daily flow array of shape (gauges, years, 365)."""
    doy = np.arange(DAYS)
    season = 2.0 + np.sin(2 * np.pi * (doy - 80) / DAYS)
    level = rng.normal(0, 0.5, (gauges, 1, 1))
    yearly = rng.normal(0, 0.35 * sigma, (gauges, years, 1))
    shocks = rng.normal(0, np.sqrt(1 - 0.9**2), (gauges, years * DAYS))
    shocks[:, 0] = rng.normal(size=gauges)
    e = lfilter([1.0], [1.0, -0.9], shocks, axis=1).reshape(gauges, years, DAYS)
    out = np.exp(level + season[None, None, :] + yearly + sigma * e)
    if trend > 0:
        out[:, wet_from:, :] *= 1 + trend
    return out


def stored_values(q, truth, boundary_year, boundary_doy, ref_years, func):
    g, y, d = q.shape
    flat = q.reshape(g, y * d)
    b = boundary_year * d + boundary_doy
    if truth == "leaky_smoothed":
        kernel = np.ones(7) / 7
        flat = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="same"), 1, flat)
    if truth in ("leaky_full", "leaky_smoothed"):
        use = np.ones(y * d, bool)
    elif truth == "leaky_partial":
        use = np.arange(y * d) < b + DAYS
    elif truth == "safe_train":
        use = np.arange(y * d) < b
    elif truth == "safe_reference":
        use = np.arange(y * d) < ref_years * d
    else:
        raise ValueError(truth)
    fill = -np.inf if func is np.max else np.inf
    masked = np.where(use[None, :], flat, fill).reshape(g, y, d)
    return func(masked, axis=1)  # (gauges, 365)


def s_statistic(q_kept, kept_mask, stored, boundary_year, boundary_doy, func):
    """S_T and number of eligible groups. q_kept (g, y, d) with dropped rows as NaN."""
    g, y, d = q_kept.shape
    t = np.arange(y * d).reshape(y, d)
    after = (t >= boundary_year * d + boundary_doy)[None, :, :]
    sign = 1 if func is np.max else -1
    vals = np.where(kept_mask, sign * q_kept, -np.inf)
    pre = np.where(after, -np.inf, vals).max(axis=1)
    post = np.where(after, vals, -np.inf).max(axis=1)
    eligible = np.isfinite(post) & (post > pre + TOL)
    hit = eligible & (np.abs(sign * post - stored) <= TOL)
    n, h = int(eligible.sum()), int(hit.sum())
    return (h / n if n else np.nan), n, h


def run_replicate(rng, sc):
    years = sc["years"]
    boundary_year = years - sc["post_years"] - 1
    boundary_doy = 191  # 11 July
    q = simulate(rng, sc["gauges"], years, sc["sigma"], sc["trend"], boundary_year + 1)
    if sc["quantum"] > 0:
        q = np.round(q / sc["quantum"]) * sc["quantum"]
    kept = rng.random(q.shape) >= sc["drop"]
    q_kept = np.where(kept, q, np.nan)
    res = {}
    for name, func in (("max", np.max), ("min", np.min)):
        stored = stored_values(
            q, sc["truth"], boundary_year, boundary_doy, max(5, boundary_year // 2), func
        )
        if sc["quantum"] > 0:
            stored = np.round(stored / sc["quantum"]) * sc["quantum"]
        s, n, h = s_statistic(q_kept, kept, stored, boundary_year, boundary_doy, func)
        res[f"s_{name}"], res[f"n_{name}"], res[f"hits_{name}"] = s, n, h
        res[f"flag_{name}"] = bool(n >= MIN_GROUPS and s >= FLAG_S)
        res[f"sens_{name}"] = bool(h >= SENS_HITS and s >= SENS_S)
    return res


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", type=Path)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--quick", action="store_true", help="small grid for testing")
    a = p.parse_args()

    truths = ["leaky_full", "leaky_partial", "leaky_smoothed", "safe_train", "safe_reference"]
    grid = {
        "gauges": [25] if a.quick else [5, 25],
        "post_years": [2, 9] if not a.quick else [9],
        "sigma": [0.5, 1.0] if not a.quick else [0.7],
        "trend": [0.0, 0.3] if not a.quick else [0.3],
        "quantum": [0.0, 0.01, 0.1] if not a.quick else [0.01, 0.1],
        "drop": [0.05],
    }
    rng = np.random.default_rng(a.seed)
    rows = []
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        base = dict(zip(keys, combo), years=31)
        for truth in truths:
            sc = {**base, "truth": truth}
            for rep in range(a.reps):
                rows.append({**sc, "rep": rep, **run_replicate(rng, sc)})
    reps = pd.DataFrame(rows)

    group_cols = ["truth", *keys]
    summary = (
        reps.groupby(group_cols)
        .agg(
            reps=("rep", "size"),
            flag_rate_max=("flag_max", "mean"),
            flag_rate_min=("flag_min", "mean"),
            sens_rate_max=("sens_max", "mean"),
            sens_rate_min=("sens_min", "mean"),
            s_max_mean=("s_max", "mean"),
            s_max_p05=("s_max", lambda x: np.nanpercentile(x, 5)),
            s_max_p95=("s_max", lambda x: np.nanpercentile(x, 95)),
            s_min_mean=("s_min", "mean"),
            eligible_max_mean=("n_max", "mean"),
        )
        .reset_index()
    )
    summary["truly_leaky"] = summary.truth.str.startswith("leaky")
    overall = (
        summary.groupby("truth")
        .agg(
            scenarios=("reps", "size"),
            flag_rate_max=("flag_rate_max", "mean"),
            flag_rate_max_worst=("flag_rate_max", "min"),
            flag_rate_max_highest=("flag_rate_max", "max"),
            sens_rate_max=("sens_rate_max", "mean"),
            sens_rate_max_worst=("sens_rate_max", "min"),
            sens_rate_max_highest=("sens_rate_max", "max"),
            s_max_mean=("s_max_mean", "mean"),
        )
        .reset_index()
    )

    a.out.mkdir(parents=True, exist_ok=True)
    reps.to_csv(a.out / "montecarlo_replicates.csv", index=False)
    summary.to_csv(a.out / "montecarlo_summary.csv", index=False)
    overall.to_csv(a.out / "montecarlo_overall.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(
        f"\nMONTE CARLO: {a.reps} replicates per scenario; "
        f"strict rule S_T >= {FLAG_S} (>= {MIN_GROUPS} groups); "
        f"sensitive rule >= {SENS_HITS} matches and S_T >= {SENS_S}"
    )
    print("\nBY TRUTH (flag rate = power for leaky truths, false-positive rate for safe truths)")
    print(overall.round(3).to_string(index=False))
    print("\nBY SCENARIO (maxima)")
    show = [
        "truth",
        *keys,
        "flag_rate_max",
        "sens_rate_max",
        "s_max_mean",
        "s_max_p05",
        "s_max_p95",
        "eligible_max_mean",
    ]
    print(summary[show].round(3).to_string(index=False))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
