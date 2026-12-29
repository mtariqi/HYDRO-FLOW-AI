# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/risk_decision.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""Cost-sensitive risk analysis and mitigation policy for daily Q99 exceedance alerts.

Loss for a set of alerts, with k = cost of a missed exceedance relative to a false alarm:

    L(k) = F + k * M        (F false alarms, M missed exceedances; station-days)

The policy is LEARNED ON THE VALIDATION PERIOD and EVALUATED ONCE ON THE TEST PERIOD,
so that the decision boundaries are not chosen on the data used to report them.
No model is refitted: alert rules are applied to saved predictions.

Candidate alert rules (an exceedance is observed flow >= training Q99 at that gauge):
  source   NWM, 3x, 10x, NWM-or-3x, NWM-or-10x (alert if any member exceeds)
  scale    alert threshold = c * Q99, c in --scales (c < 1 issues alerts earlier,
           trading false alarms for fewer misses: cost-sensitive threshold calibration)

For each k on a grid, the rule with the lowest validation loss is selected (ties go to
the simpler rule). Consecutive k with the same selection form one branch of the
decision tree. The tree is then evaluated on the test period against the three fixed
models, and against the test-period oracle (the best rule chosen with hindsight).

Uncertainty: space-time block bootstrap of the test period (whole gauges and
30-day calendar blocks together), giving intervals for the loss difference between the
policy and raw NWM, and the probability that the policy beats each fixed model.

Inputs
  validation predictions at 3x and 10x weighting, written by ablation_climatology.py:
      results/ablation_climatology_boot_w3/validation_predictions.parquet
      results/ablation_climatology_boot_w10/validation_predictions.parquet
  test predictions written once by heldout_test.py:
      results/heldout_test/heldout_predictions.csv

Outputs (folder given as `out`)
  rule_counts.csv          hits, misses, false alarms per rule, both periods
  decision_tree.csv        k ranges, selected rule, validation and test losses
  decision_tree.md         the same tree as readable rules
  policy_evaluation.csv    test loss of the policy, fixed models and oracle at report k
  policy_bootstrap.csv     bootstrap intervals and win probabilities at report k
  mitigation_matrix.csv    risk indicators for the 3x model before and after mitigation
  risk_curves.png          test-period loss curves
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    "NWM": ("NWM_flow",),
    "3x": ("residual_w3",),
    "10x": ("residual_w10",),
    "NWM-or-3x": ("NWM_flow", "residual_w3"),
    "NWM-or-10x": ("NWM_flow", "residual_w10"),
}
REPORT_K = (1, 2, 5, 10, 20, 50)


def load_validation(p3, p10):
    v3 = pd.read_parquet(p3)
    v10 = pd.read_parquet(p10)
    keys = ["station_id", "datetime"]
    a = v3[[*keys, "flow_cms", "q99", "NWM_flow", "A_baseline"]].rename(
        columns={"A_baseline": "residual_w3"}
    )
    b = v10[[*keys, "A_baseline"]].rename(columns={"A_baseline": "residual_w10"})
    v = a.merge(b, on=keys, how="inner", validate="one_to_one")
    if len(v) != len(a):
        raise ValueError("3x and 10x validation predictions do not cover the same station-days.")
    return v


def alert_matrix(df, scales):
    """Boolean alerts (rows x rules) and rule metadata."""
    cols, meta = [], []
    for name, members in SOURCES.items():
        for c in scales:
            thr = c * df.q99.to_numpy(float)
            alert = np.zeros(len(df), bool)
            for m in members:
                alert |= df[m].to_numpy(float) >= thr
            cols.append(alert)
            complexity = (len(members) - 1) * 2 + (0 if np.isclose(c, 1.0) else 1)
            meta.append(
                {
                    "rule": f"{name} @ {c:g}xQ99",
                    "source": name,
                    "scale": c,
                    "complexity": complexity,
                }
            )
    return np.column_stack(cols), pd.DataFrame(meta)


def counts(alerts, event, idx=None):
    if idx is not None:
        alerts, event = alerts[idx], event[idx]
    ev = event[:, None]
    hits = (alerts & ev).sum(0)
    misses = (~alerts & ev).sum(0)
    fa = (alerts & ~ev).sum(0)
    return hits, misses, fa


def select(fa, misses, meta, k):
    loss = fa + k * misses
    order = np.lexsort((meta.complexity.to_numpy(), loss))  # lowest loss, then simplest
    return int(order[0]), loss


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("val_w3", type=Path)
    p.add_argument("val_w10", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--scales", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    )
    p.add_argument("--kmax", type=float, default=100.0)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--block-days", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    val = load_validation(a.val_w3, a.val_w10)
    test = pd.read_csv(a.test, dtype={"station_id": "string"}, parse_dates=["datetime"])
    Av, meta = alert_matrix(val, a.scales)
    At, _ = alert_matrix(test, a.scales)
    ev_v = val.flow_cms.to_numpy(float) >= val.q99.to_numpy(float)
    ev_t = test.flow_cms.to_numpy(float) >= test.q99.to_numpy(float)
    hv, mv, fv = counts(Av, ev_v)
    ht, mt, ft = counts(At, ev_t)
    rc = meta.assign(
        val_hits=hv,
        val_misses=mv,
        val_false_alarms=fv,
        test_hits=ht,
        test_misses=mt,
        test_false_alarms=ft,
    )

    # ----- learn the decision tree on validation -----
    kgrid = np.unique(np.round(np.geomspace(0.5, a.kmax, 600), 3))
    chosen = np.array([select(fv, mv, meta, k)[0] for k in kgrid])
    branches, start = [], 0
    for i in range(1, len(kgrid) + 1):
        if i == len(kgrid) or chosen[i] != chosen[start]:
            r = chosen[start]
            branches.append(
                {
                    "k_from": kgrid[start],
                    "k_to": kgrid[i - 1],
                    "rule": meta.rule[r],
                    "rule_index": r,
                }
            )
            start = i
    tree = pd.DataFrame(branches)
    for col, (f, m) in (("val", (fv, mv)), ("test", (ft, mt))):
        tree[f"{col}_loss_at_k_from"] = [
            f[r] + k * m[r] for r, k in zip(tree.rule_index, tree.k_from)
        ]

    def policy_rule(k):
        return (
            int(chosen[np.searchsorted(kgrid, k, side="right") - 1])
            if k >= kgrid[0]
            else int(chosen[0])
        )

    fixed = {
        "Raw NWM": int(meta.index[(meta.source == "NWM") & np.isclose(meta.scale, 1)][0]),
        "3x": int(meta.index[(meta.source == "3x") & np.isclose(meta.scale, 1)][0]),
        "10x": int(meta.index[(meta.source == "10x") & np.isclose(meta.scale, 1)][0]),
    }

    # ----- evaluate once on the test period -----
    ev_rows = []
    for k in REPORT_K:
        r = policy_rule(k)
        oracle, loss_t = select(ft, mt, meta, k)
        row = {
            "k": k,
            "policy_rule": meta.rule[r],
            "policy_loss": int(loss_t[r]),
            "policy_hits": int(ht[r]),
            "policy_misses": int(mt[r]),
            "policy_false_alarms": int(ft[r]),
            "oracle_rule": meta.rule[oracle],
            "oracle_loss": int(loss_t[oracle]),
            "regret_vs_oracle": int(loss_t[r] - loss_t[oracle]),
        }
        for name, idx in fixed.items():
            row[f"loss_{name}"] = int(loss_t[idx])
        row["reduction_vs_raw_NWM_pct"] = (
            100 * (loss_t[fixed["Raw NWM"]] - loss_t[r]) / loss_t[fixed["Raw NWM"]]
        )
        row["reduction_vs_best_fixed_pct"] = (
            100
            * (min(loss_t[i] for i in fixed.values()) - loss_t[r])
            / min(loss_t[i] for i in fixed.values())
        )
        ev_rows.append(row)
    evaluation = pd.DataFrame(ev_rows)

    # ----- space-time block bootstrap on the test period -----
    rng = np.random.default_rng(a.seed)
    stations = np.sort(test.station_id.unique())
    dates = np.sort(test.datetime.unique())
    grid = np.full((len(stations), len(dates)), -1, np.int64)
    grid[
        pd.Index(stations).get_indexer(test.station_id), pd.Index(dates).get_indexer(test.datetime)
    ] = np.arange(len(test))
    n_s, n_d, L = len(stations), len(dates), a.block_days
    pol = {k: policy_rule(k) for k in REPORT_K}
    draws = []
    for _ in range(a.draws):
        st = rng.integers(0, n_s, n_s)
        starts = rng.integers(0, n_d, int(np.ceil(n_d / L)))
        dt = ((starts[:, None] + np.arange(L)[None, :]) % n_d).ravel()[:n_d]
        idx = grid[np.ix_(st, dt)].ravel()
        idx = idx[idx >= 0]
        _, m_b, f_b = counts(At, ev_t, idx)
        for k in REPORT_K:
            loss = f_b + k * m_b
            d = {"k": k}
            for name, i in fixed.items():
                d[f"diff_vs_{name}"] = loss[pol[k]] - loss[i]
            draws.append(d)
    draws = pd.DataFrame(draws)
    boot = []
    for k, g in draws.groupby("k"):
        row = {"k": k, "policy_rule": meta.rule[pol[k]]}
        for name in fixed:
            col = g[f"diff_vs_{name}"]
            row[f"loss_diff_vs_{name}_ci95"] = (
                f"[{np.percentile(col, 2.5):.0f}, {np.percentile(col, 97.5):.0f}]"
            )
            row[f"prob_policy_not_worse_than_{name}"] = float((col <= 0).mean())
        boot.append(row)
    boot = pd.DataFrame(boot)

    # ----- mitigation matrix (quantified where the data allow) -----
    k_ref = 10
    r_mit = pol[k_ref]
    i3 = fixed["3x"]
    mit = pd.DataFrame(
        [
            {
                "risk": "Missed extreme-flow days",
                "indicator": "test misses (Q99 station-days)",
                "before_3x": int(mt[i3]),
                "after_policy_k10": int(mt[r_mit]),
                "mitigation": meta.rule[r_mit],
            },
            {
                "risk": "Excessive false alarms",
                "indicator": "test false alarms",
                "before_3x": int(ft[i3]),
                "after_policy_k10": int(ft[r_mit]),
                "mitigation": meta.rule[r_mit],
            },
            {
                "risk": "Detection rate",
                "indicator": "test POD",
                "before_3x": round(ht[i3] / (ht[i3] + mt[i3]), 3),
                "after_policy_k10": round(ht[r_mit] / (ht[r_mit] + mt[r_mit]), 3),
                "mitigation": meta.rule[r_mit],
            },
            {
                "risk": "Decision loss at k = 10",
                "indicator": "F + 10 M",
                "before_3x": int(ft[i3] + 10 * mt[i3]),
                "after_policy_k10": int(ft[r_mit] + 10 * mt[r_mit]),
                "mitigation": meta.rule[r_mit],
            },
        ]
    )

    # ----- outputs -----
    a.out.mkdir(parents=True, exist_ok=True)
    rc.to_csv(a.out / "rule_counts.csv", index=False)
    tree.drop(columns="rule_index").to_csv(a.out / "decision_tree.csv", index=False)
    evaluation.to_csv(a.out / "policy_evaluation.csv", index=False)
    boot.to_csv(a.out / "policy_bootstrap.csv", index=False)
    mit.to_csv(a.out / "mitigation_matrix.csv", index=False)
    lines = [
        "# Decision tree learned on the validation period",
        "",
        "Loss L(k) = F + k*M; k = cost of a missed Q99 exceedance relative to a false alarm.",
        "",
    ]
    for b in branches:
        lines.append(f"- if {b['k_from']:g} <= k <= {b['k_to']:g}: use **{b['rule']}**")
    (a.out / "decision_tree.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ks = np.geomspace(0.5, a.kmax, 200)
        fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
        for name, i, col in (
            ("Raw NWM", fixed["Raw NWM"], "#7A8791"),
            ("3x", fixed["3x"], "#006B6B"),
            ("10x", fixed["10x"], "#A84508"),
        ):
            ax.plot(ks, (ft[i] + ks * mt[i]) / ks, color=col, label=name)
        pol_loss = [(ft[policy_rule(k)] + k * mt[policy_rule(k)]) / k for k in ks]
        ax.plot(ks, pol_loss, color="#1f1f1f", lw=2, ls="--", label="Validation-learned policy")
        ax.set_xscale("log")
        ax.set_xlabel("k: cost of a missed exceedance relative to a false alarm")
        ax.set_ylabel("Test loss / k  (= M + F/k)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(a.out / "risk_curves.png")
    except ImportError:
        pass

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\nDECISION TREE (learned on validation)")
    print(tree.drop(columns="rule_index").to_string(index=False))
    print("\nTEST-PERIOD EVALUATION (policy applied once)")
    print(evaluation.round(2).to_string(index=False))
    print(
        f"\nSPACE-TIME BOOTSTRAP ({a.draws} draws, gauges + {a.block_days}-day blocks): "
        "policy minus fixed models"
    )
    print(boot.round(3).to_string(index=False))
    print("\nMITIGATION MATRIX (3x model before and after the k = 10 policy)")
    print(mit.to_string(index=False))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
