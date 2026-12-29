<p align="center">
  
  <img src="docs/assets/HYDRO-FLOW-AI-banner.png" alt="HYDRO-FLOW-AI architecture: NiFi ingestion, Snakemake workflow, physics-guided ML, graph-RAG diagnostics, Docker and CI" width="100%">
</p>

<h1 align="center">HYDRO-FLOW-AI</h1>

<p align="center"><strong>Physics-guided streamflow correction, reproducible workflows, and evidence-linked hydrological diagnostics.</strong></p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25739790"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25739790-1682D4?logo=zenodo&logoColor=white" alt="DOI"/></a>
  <a href="https://github.com/mtariqi/HYDRO-FLOW-AI"><img src="https://img.shields.io/badge/GitHub-mtariqi%2FHYDRO--FLOW--AI-181717?logo=github" alt="GitHub repository"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Snakemake-9.27-039475" alt="Snakemake 9.27">
  <img src="https://img.shields.io/badge/Apache%20NiFi-integration--ready-728E9B" alt="Apache NiFi integration-ready">
  <img src="https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/status-active%20research-2ea44f" alt="Active research">
</p>

<p align="center">
  <a href="https://github.com/mtariqi/HYDRO-FLOW-AI/actions"><img src="https://img.shields.io/github/actions/workflow/status/mtariqi/HYDRO-FLOW-AI/ci.yml?branch=main&label=CI&logo=githubactions" alt="CI"></a>
  <a href="https://github.com/mtariqi/HYDRO-FLOW-AI/issues"><img src="https://img.shields.io/github/issues/mtariqi/HYDRO-FLOW-AI?style=flat&logo=github" alt="GitHub issues"></a>
  <img src="https://img.shields.io/github/last-commit/mtariqi/HYDRO-FLOW-AI?style=flat&logo=git" alt="Last commit">
  <img src="https://img.shields.io/badge/domain-hydrology-0077B6" alt="Hydrology">
  <img src="https://img.shields.io/badge/reproducibility-priority-6f42c1" alt="Reproducibility priority">
</p>

---

## Contents

- [Overview](#overview)
- [Research question](#research-question)
- [Quick start](#quick-start)
- [Study workflow](#study-workflow)
- [Capability status](#capability-status)
- [Architecture](#architecture)
- [Snakemake v0.3.1 workflow](#snakemake-v031-workflow)
- [Current model](#current-model)
- [Evaluation](#evaluation)
- [Leakage audit and Monte Carlo evaluation](#leakage-audit-and-monte-carlo-evaluation)
- [Held-out evaluation and robustness](#held-out-evaluation-and-robustness)
- [Risk analysis and decision policy](#risk-analysis-and-decision-policy)
- [Reproducing the Paper 1 analyses](#reproducing-the-paper-1-analyses)
- [Graph-RAG diagnostics](#graph-rag-diagnostics)
- [Apache NiFi integration](#apache-nifi-integration)
- [Docker](#docker)
- [Real-data research foundation](#real-data-research-foundation)
- [Leakage controls](#leakage-controls)
- [Repository structure](#repository-structure)
- [Direct CLI use](#direct-cli-use)
- [Reproducibility principles](#reproducibility-principles)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Collaborator](#collaborator)
- [Upstream reference](#upstream-reference)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

## Overview

HYDRO-FLOW-AI is a research platform for diagnosing and correcting weak
streamflow estimates from the U.S. National Water Model (NWM). The current
v0.4.0 release learns a residual correction around an NWM-like physical
forecast, evaluates performance by station and flow event, and converts model
results into traceable evidence records for station-specific diagnostics.

The platform separates four concerns:

1. **Data movement and provenance** — Apache NiFi integration design for
   ingestion, validation, routing, back-pressure, and lineage.
2. **Reproducible research execution** — Snakemake rules for data generation,
   training, evaluation, evidence indexing, and diagnostic reporting.
3. **Forecast correction** — physics-guided machine learning that estimates
   the residual error around an NWM baseline.
4. **Evidence-grounded interpretation** — a graph-RAG-compatible evidence
   layer and FastAPI endpoints for station diagnostics.

> **Research status:** v0.4.0 validates the software workflow with synthetic
> data. Retrospective real-data analyses for Paper 1 (leakage audit, Monte Carlo
> evaluation, held-out benchmark, robustness and risk analysis) are complete and
> summarized below. None of these results demonstrates operational forecast
> skill, and the software must not be used as an official flood-warning system.

## Research question

> Can regime-aware, physics-guided machine learning improve weak NWM
> streamflow estimates while preserving temporal validity, hydrological
> interpretability, event-detection performance, and reproducibility?

<img width="1584" height="706" alt="image" src="https://github.com/user-attachments/assets/b3984cec-bd63-40c2-9614-902f43087528" />


## Study workflow

<p align="center">
  <img src="docs/assets/paper1_workflow.png" alt="Four-layer study workflow: provenance audit, Monte Carlo evaluation, model evaluation and uncertainty, and risk analysis with decision-tree matrix and mitigation matrix" width="85%">
</p>

The Paper 1 workflow has four layers. **(1)** A provenance audit registers and
adjudicates all 25 dataset columns. **(2)** Climatology columns are excluded on the
observed evidence, and a Monte Carlo study checks when the future-information test
detects or misses leakage. **(3)** A validation ablation measures the leak, a single held-out
evaluation scores frozen models, and space-time block resampling tests the
robustness of every difference. **(4)** A cost-sensitive alert policy is learned
on validation predictions, applied once to the test period, and summarized as a
decision-tree matrix and a mitigation matrix. Validation predictions train every
choice; held-out test predictions are used only for single, final evaluations.

## Capability status

| Component | Status | Notes |
|---|---|---|
| Synthetic hydrological generator | Implemented | Runs without external credentials |
| Residual ML correction | Implemented | Histogram gradient boosting around NWM-like flow |
| Chronological splitting | Implemented | Synthetic demo: 70% train, 15% validation, 15% test; retrospective benchmark: fixed chronological date cutoffs |
| Station and event metrics | Implemented | KGE, NSE, RMSE, MAE, bias, CSI and detection metrics |
| Snakemake workflow | Implemented | Local and Slurm profiles |
| Real-data USGS/NWM benchmark | Completed — validation and held-out test | Validation: 38,151 station-days (2011-07-11 to 2016-02-19). Held-out test: 41,955 station-days from 2016-02-20, scored once with frozen models by `workflow/heldout_test.py`. Not evidence of operational forecast skill |
| High-flow validation workflow | Implemented — merged | Standalone [Snakemake workflow](workflow/HighFlowValidation.smk) compares raw NWM, 3×, and 10× weighting on validation data and reports gauge-level and peak errors |
| Daily Q99+ detection report | Completed | Hits, misses, false alarms, POD, FAR and CSI on validation and held-out data, using training-derived gauge thresholds (`results/heldout_test/detection.csv`) |
| Feature-provenance audit | Completed — 21 of 25 columns adjudicated | Registry, screens, reconstruction, direction and future-information tests; four leaky climatology columns excluded; four columns await the data provider |
| Monte Carlo sensitivity check of the leakage test | Completed | 5 truths × 48 scenarios × 200 replicates, maxima and minima (`workflow/montecarlo_future_info.py`) |
| Extended held-out metrics | Completed — post hoc | Six flow regimes, PBIAS, NSE, MAE, r, KGE components, station-level results, gauge bootstrap (`workflow/heldout_metrics.py`) |
| Space-time block bootstrap | Completed | Gauges, 30/90-day calendar blocks, and both (`workflow/heldout_block_bootstrap.py`) |
| Cost-sensitive risk analysis | Completed — retrospective | Alert policy learned on validation, evaluated once on test, with decision-tree and mitigation matrices (`workflow/risk_decision.py`) |
| Evidence graph | Implemented | Deterministic offline retrieval baseline |
| Station-constrained diagnosis | Implemented | Prevents cross-station evidence contamination |
| FastAPI service | Implemented | Prediction, health and diagnostic endpoints |
| Docker and Compose | Implemented | Reproducible API packaging |
| GitHub Actions | Implemented | Linting, tests and smoke workflow |
| Apache NiFi | Integration-ready | Intended for continuous ingestion and provenance |
| Airflow | Integration-ready | Outer scheduling of batch retraining |
| Operational USGS/NWM forecast pilot | Planned | Requires verified forecast issue times, lead times, and predictor availability |
| Multi-horizon forecasting | Planned | 15 minutes to 24 hours |
| Quantile uncertainty | Planned | P05/P50/P95 and calibration |
| River-network GNN | Planned | Travel-time-aware upstream/downstream learning |

## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data and scientific validation"]
        A["USGS, NWM, climate, SWE, reservoirs,<br/>and basin attributes"]
        B["Reconstruction-validation cohort<br/><b>5,740 / 5,740 rows · complete</b>"]
        C["Multi-station baseline and QC<br/><b>296,161 station-days · 30 stations · complete</b>"]
        D["Feature-provenance audit<br/><b>21 / 25 columns · complete</b>"]
        M["Monte Carlo evaluation of the leakage test<br/><b>48,000 replicates · complete</b>"]
        E["Temporal features and<br/>leakage-safe split"]
        A --> B --> C --> D --> E
        M -. "validates" .-> D
    end

    subgraph SCIENCE["Model development and evaluation"]
        F["Residual correction<br/>Q corrected = Q NWM + predicted residual"]
        G["Extreme-aware evaluation<br/>KGE · NSE · RMSE · Q95/Q99 · POD · FAR · CSI"]
        BT["Held-out test and space-time bootstrap<br/><b>complete</b>"]
        RK["Risk analysis: validation-learned alert policy<br/><b>complete</b>"]
        H["Uncertainty quantification<br/><b>planned</b>"]
        I["Advanced AI<br/>LSTM/Transformer · river-network GNN<br/><b>longer-term roadmap</b>"]
        F --> G --> BT --> RK --> H --> I
    end

    subgraph PLATFORM["Reproducibility and deployment"]
        N["Apache NiFi<br/><b>integration-ready ingestion</b>"]
        S["Snakemake v0.3.1<br/><b>implemented research DAG</b>"]
        K["Docker + Compose<br/><b>implemented runtime</b>"]
        C1["GitHub Actions<br/><b>implemented CI</b>"]
        AF["Airflow<br/><b>integration-ready scheduling</b>"]
        R["Local · Slurm · Cloud"]
        N --> S
        K --> S
        C1 --> S
        AF --> S
        S --> R
    end

    E --> F
    N -. "validated inputs" .-> A
    S -. "orchestrates reproducible stages" .-> E
    S -. "records model and evaluation artifacts" .-> G

    classDef complete fill:#1b4332,stroke:#2d6a4f,color:#fff;
    classDef next fill:#7c2d12,stroke:#ea580c,color:#fff;
    classDef active fill:#023047,stroke:#219ebc,color:#fff;
    classDef planned fill:#3c3744,stroke:#7a7788,color:#fff;
    classDef integration fill:#fff3cd,stroke:#d97706,color:#111827;

    class B,C,D,M,BT,RK complete;
    class E,F,G,S,K,C1 active;
    class H,I planned;
    class N,AF integration;
```

The research stages and the platform layer intentionally have different status
labels. The real-data cohorts and quality-control results are not outputs of the
synthetic v0.3.1 demonstration, while the Snakemake/Docker/CI implementation is
the reproducible software foundation used to extend that research safely.

### Separation of responsibilities

| Technology | Responsibility |
|---|---|
| Apache NiFi | Continuous collection, routing, schema checks, provenance, replay and back-pressure |
| Snakemake | File-based scientific dependency graph and reproducible execution |
| Airflow | Scheduled triggering and outer workflow coordination |
| Docker | Portable runtime for the API and repeatable deployments |
| GitHub Actions | Automated linting, testing and smoke validation |
| FastAPI | Online prediction and station-diagnostic interface |
| Graph-RAG layer | Links stations, experiments, metrics, documents and evidence |

NiFi is not used to train models, and Snakemake is not used as a streaming
engine. This boundary keeps the analytical workflow testable and the ingestion
layer operationally manageable.

## Snakemake v0.3.1 workflow

The validated workflow executes six dependency-aware steps:

```text
make_demo
    └── train
          └── evaluate
                └── build_knowledge
                      └── diagnose_station
                            └── all
```

Run it locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,api,workflow]"

snakemake \
  --snakefile workflow/Snakefile \
  --workflow-profile workflow/profiles/local \
  --cores 8 \
  --dry-run

snakemake \
  --snakefile workflow/Snakefile \
  --workflow-profile workflow/profiles/local \
  --cores 8
```

Expected outputs:

```text
data/demo.csv
artifacts/residual_corrector.joblib
artifacts/training_summary.json
artifacts/evaluation.json
artifacts/test_predictions.csv
artifacts/evidence_graph.json
reports/diagnostic_S000.txt
```

An unchanged repeat run should report:

```text
Nothing to be done (all requested files are present and up to date).
```

See [workflow/README.md](workflow/README.md) for local and Slurm execution.

## Current model

The v0.4.0 baseline estimates the residual between observed discharge and the
physical forecast:

$$
e_t = Q_{\mathrm{obs},t} - Q_{\mathrm{NWM},t}
$$

The histogram-gradient-boosting model learns the conditional residual from the
predictor vector $\mathbf{X}_t$:

$$
\widehat{e}_t = f_{\boldsymbol{\theta}}(\mathbf{X}_t).
$$

The final non-negative discharge estimate is

$$
\widehat{Q}_{\mathrm{corrected},t}
= \max\!\left(0,\;Q_{\mathrm{NWM},t}+\widehat{e}_t\right).
$$

Features include NWM-like flow, precipitation, temperature, soil moisture,
snow-water equivalent, reservoir-storage change, recent residuals, upstream
flow context, basin attributes, regulation status, and cyclical seasonality.

Day of year is encoded without an artificial discontinuity between December
and January:

$$
\mathrm{DOY}_{\sin,t}=\sin\!\left(\frac{2\pi\,\mathrm{DOY}_t}{365.25}\right),
\qquad
\mathrm{DOY}_{\cos,t}=\cos\!\left(\frac{2\pi\,\mathrm{DOY}_t}{365.25}\right).
$$

High-flow observations receive additional training weight. The current model is
a same-time residual-correction baseline; multi-horizon targets are future work.

## Evaluation

The workflow reports KGE, NSE, RMSE, MAE, percent bias, bias ratio, variability
ratio, correlation, critical success index, probability of detection,
false-alarm ratio, station-level KGE change, failure-cohort recovery, and
degradation counts for initially strong stations.

For $n$ observations $Q_i$ and predictions $\widehat{Q}_i$, the principal
continuous metrics are

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}
\left(\widehat{Q}_i-Q_i\right)^2},
\qquad
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}\left|\widehat{Q}_i-Q_i\right|,
$$

$$
\mathrm{PBIAS}=100\,
\frac{\sum_{i=1}^{n}\left(\widehat{Q}_i-Q_i\right)}
{\sum_{i=1}^{n}Q_i},
$$

$$
\mathrm{NSE}=1-
\frac{\sum_{i=1}^{n}\left(Q_i-\widehat{Q}_i\right)^2}
{\sum_{i=1}^{n}\left(Q_i-\overline{Q}\right)^2},
$$

and

$$
\mathrm{KGE}=1-\sqrt{(r-1)^2+(\alpha-1)^2+(\beta-1)^2},
$$

where $r$ is the observed–predicted correlation,
$\alpha=\sigma_{\widehat{Q}}/\sigma_Q$ is the variability ratio, and
$\beta=\mu_{\widehat{Q}}/\mu_Q$ is the bias ratio.

For high-flow event detection, with hits $H$, misses $M$, and false alarms
$F$, the workflow reports

$$
\mathrm{POD}=\frac{H}{H+M},
\qquad
\mathrm{FAR}=\frac{F}{H+F},
\qquad
\mathrm{CSI}=\frac{H}{H+M+F}.
$$

### Synthetic verification result

One validated v0.4.0 run produced:

| Measure | Result |
|---|---:|
| Stations evaluated | 12 |
| Negative-KGE stations | 2 |
| Negative-KGE stations moved above zero | 2 |
| Negative-KGE stations moved above KGE 0.5 | 2 |
| Median station-level ΔKGE | +0.373 |
| Initially strong stations degraded | 0 |
| Pooled validation KGE | 0.474 → 0.935 |
| Validation RMSE | 2.243 → 0.684 |

These values validate pipeline behavior only. Synthetic relationships are more
regular than operational hydrology and cannot establish real-world skill.

## Leakage audit and Monte Carlo evaluation

Four derived columns (station × day-of-year `min`, `max`, `mean`, `median`) were
found to be a climatology consistent with a larger source record than the dataset holds.
Among groups with a new post-training record, the stored maximum matched that
later observation in **99.8%** of cases and the stored minimum in **98.0%**. This
is direct evidence of leakage for `min` and `max`; `mean` and `median` share the
construction but their reference period could not be verified, so they were
withheld as a precaution. In a validation
ablation, the leaky columns left pooled KGE statistically unchanged (difference
−0.006, 95% gauge-bootstrap interval −0.015 to 0.007) but raised daily Q99 CSI from
0.057 to 0.163. All four columns are excluded from every model.

The exclusion rests on these observed matches. Separately, a Monte Carlo
sensitivity check evaluated when the future-information test detects or misses
leakage, using simulated gauge networks with known truth (5 truths × 48 scenarios
× 200 replicates). Flag rates for **stored maxima**:

| Construction of the stored maximum | Strict rule (S_T ≥ 0.5) | Sensitive rule (≥ 5 matches, S_T ≥ 0.02) |
|---|---:|---:|
| Leaky, whole record | 1.000 | 1.000 |
| Leaky, one year past the boundary | 0.034 | 0.999 |
| Leaky, 7-day averaged | 0.000 | 0.033 |
| Safe, training rows only | 0.000 | 0.000 |
| Safe, earlier reference window | 0.000 | 0.000 |

<p align="center">
  <img src="docs/assets/montecarlo_detection_heatmap.png" alt="Monte Carlo flag rates by truth, decision rule, post-boundary length and network size" width="85%">
</p>

For maxima, the test detects exact-value leakage reliably, including leakage
confined to a single year, and flagged none of the 19,200 safe simulations. For
minima, the sensitive rule flagged 45 safe simulations, all at the coarsest
reporting precision (0.1 m³ s⁻¹), where rounding creates coincidental ties. The
test cannot detect leakage hidden by averaging, so a negative result does not
establish safety.

## Held-out evaluation and robustness

The test period (41,955 station-days from 2016-02-20, 25 gauges) was scored once
with frozen models. Additional metrics were computed afterwards on the same frozen
predictions.

| Measure (3× residual model vs raw NWM) | Result |
|---|---|
| All-day RMSE | 14.37 → 7.68 m³ s⁻¹ (−46.6%) |
| All-day KGE | 0.45 → 0.85; higher at all 25 gauges |
| Medium-flow RMSE (Q10–Q90) | −55.8% |
| Q99+ RMSE (331 days, 21 gauges) | −9.8%; KGE change not distinguishable from zero |
| Q99 detection (hits / misses / false alarms) | 115 / 216 / 909 → 77 / 254 / 247 |
| Low-flow PBIAS (≤ Q10) | +314% → +171% |

Space-time block resampling (gauges, 30- or 90-day calendar blocks, and both)
shows which differences are robust:

<p align="center">
  <img src="docs/assets/block_bootstrap_intervals.png" alt="95% intervals for the 3× model minus raw NWM under five resampling schemes" width="85%">
</p>

The fall in Q99 probability of detection and the all-day RMSE and KGE gains hold
under every scheme. The Q99 CSI gain and the Q99+ RMSE reduction do not survive
joint space-time resampling, and the Q99+ bias change is never distinguishable
from zero.

## Risk analysis and decision policy

Decision loss for daily Q99 alerts is L(k) = F + k·M, where F counts false alarms,
M counts missed exceedances, and k is the cost of a miss relative to a false
alarm. Forty candidate alert rules (raw NWM, 3×, 10×, NWM-or-3×, NWM-or-10×, each
at 0.5–1.2 × Q99) were compared. The policy is **learned on the validation period
and applied once to the test period**, so its boundaries are not chosen on the
data used to report them.

**Decision-tree matrix (learned on validation; ranges on the evaluated grid k = 0.5–100)**

| Cost ratio k | Alert rule |
|---|---|
| 0.5 – 0.997 | 3× at 1.2 × Q99 |
| 1.006 – 1.42 | 3× at 1.1 × Q99 |
| 1.433 – 2.985 | 10× at 1.1 × Q99 |
| 3.012 – 12.51 | 3× at Q99 |
| 12.621 – 33.393 | 10× at 0.8 × Q99 |
| 33.69 – 100 | 10× at 0.7 × Q99 |

**Test-period evaluation and mitigation (space-time bootstrap, 2,000 draws)**

| k | Policy rule | Misses / false alarms | Loss vs fixed raw NWM at Q99 | 95% interval (loss difference) |
|---:|---|---|---:|---|
| 1 | 3× at 1.2 × Q99 | 299 / 92 | −65% | −1,568 to −158 |
| 2 | 10× at 1.1 × Q99 | 267 / 176 | −47% | −1,402 to −103 |
| 10 | 3× at Q99 | 254 / 247 | −9% | −1,024 to 301 |
| 50 | 10× at 0.7 × Q99 | 117 / 1,899 | −34% | −10,303 to −120 |

<p align="center">
  <img src="docs/assets/risk_policy_curves.png" alt="Test loss relative to raw NWM across cost ratios for fixed models and the validation-learned policy" width="80%">
</p>

The policy never reverts to raw NWM. Against the fixed 3× correction at Q99, the
mitigation works in both directions: at k = 1 it raises the threshold, cutting
false alarms from 247 to 92 while misses rise from 254 to 299; at k = 50 it lowers
the threshold, cutting misses from 254 to 117 (POD 0.23 to 0.65) while false
alarms rise from 247 to 1,899. Regret against a hindsight oracle is small for k ≤ 5 but large at
k = 50, where the threshold rests on only 84 validation exceedances. Costs are
illustrative and do not estimate economic damages.

## Reproducing the Paper 1 analyses

The processed USGS–NWM dataset belongs to the data provider and is not
redistributed; prediction files derived from it stay local (`.gitignore`). With
the dataset at `data/raw/collaborator/Hydrologic-AI/`:

```bash
# validation ablation with gauge bootstrap (3x and 10x)
python workflow/ablation_climatology.py data/raw/collaborator/Hydrologic-AI/data_model_input.parquet \
    results/metrics/station_qc_summary.csv results/metrics/feature_provenance_summary.csv \
    results/ablation_climatology_boot_w3 --weight 3 --bootstrap 2000
python workflow/ablation_climatology.py data/raw/collaborator/Hydrologic-AI/data_model_input.parquet \
    results/metrics/station_qc_summary.csv results/metrics/feature_provenance_summary.csv \
    results/ablation_climatology_boot_w10 --weight 10 --bootstrap 2000

# held-out test (scored once; refuses to overwrite) and post hoc analyses
python workflow/heldout_test.py data/raw/collaborator/Hydrologic-AI/data_model_input.parquet \
    results/metrics/station_qc_summary.csv results/metrics/feature_provenance_summary.csv results/heldout_test
python workflow/heldout_metrics.py results/heldout_test/heldout_predictions.csv \
    data/raw/collaborator/Hydrologic-AI/data_model_input.parquet results/heldout_test
python workflow/heldout_block_bootstrap.py results/heldout_test/heldout_predictions.csv results/heldout_test

# Monte Carlo evaluation of the future-information test (no collaborator data)
python workflow/montecarlo_future_info.py results/montecarlo_future_info --reps 200

# risk analysis: policy learned on validation, evaluated once on test
python workflow/risk_decision.py \
    results/ablation_climatology_boot_w3/validation_predictions.parquet \
    results/ablation_climatology_boot_w10/validation_predictions.parquet \
    results/heldout_test/heldout_predictions.csv results/risk_decision
```

All random procedures use fixed seeds, so reruns reproduce the committed tables.

## Previous graph-ML and Kafka research

Earlier HYDRO-FLOW-AI experiments investigated river-network-aware machine
learning and Kafka-assisted streaming analysis. These experiments remain
scientifically relevant because they established an architectural foundation
for representing upstream–downstream dependencies and transporting
high-frequency hydrological events.

They are retained as a distinct research track. The current v0.3.1 release
reproduces the Snakemake-orchestrated residual-correction baseline and the
deterministic evidence graph; it does not yet reproduce every earlier graph-ML
or Kafka result. Those findings should therefore be reported with their
original datasets, temporal splits, model configurations, checkpoints, metric
definitions, and software versions.

The components serve different purposes:

| Component | Primary responsibility | Current status |
|---|---|---|
| River-network graph ML | Learn predictive upstream–downstream dependencies | Previous experimental track |
| Evidence graph / Graph-RAG | Retrieve source-linked station and experiment evidence | Implemented deterministic baseline |
| Apache Kafka | Transport high-frequency event messages | Previous streaming prototype |
| Apache NiFi | Ingest, validate, route, trace and replay source data | Integration-ready |
| Snakemake | Reproduce file-based scientific analyses | Implemented |

Graph-ML predictive results must not be pooled with the synthetic v0.3.1
verification statistics unless both are regenerated under the same documented
evaluation protocol.

## Planned uncertainty outputs

Future multi-horizon models will estimate conditional quantiles
$\widehat{Q}^{(\tau)}_{t+h}$ and calibrated prediction intervals. The intended
extreme-event output is the probability of exceeding a decision threshold,

$$
\Pr\!\left(Q_{t+h}>Q_{\mathrm{critical}}\mid\mathbf{X}_t\right),
$$

rather than only a single deterministic discharge estimate. Coverage,
sharpness, calibration, and threshold reliability will be assessed separately
from point-prediction accuracy.

## Graph-RAG diagnostics

The evidence layer connects gauges, catchments, NWM reaches, dataset versions,
model runs, features, metrics, modelling decisions, and diagnostic reports.

```bash
hydroflow build-knowledge --artifacts artifacts
hydroflow diagnose --artifacts artifacts --station S000
```

Station diagnosis uses an exact station-entity constraint. A report for S000
cannot retrieve S001 merely because both records contain terms such as “KGE” or
“NWM.” Every statement includes its evidence identifier and source.

## Apache NiFi integration

NiFi is the proposed operational ingestion layer for USGS observations, NWM
forecast vintages, meteorological forecasts, SNOTEL snow-water equivalent,
reservoir operations, and station/catchment metadata.

```text
Fetch or receive data
    → attach source and issue-time metadata
    → validate schema and freshness
    → reject duplicates
    → quarantine invalid records
    → retain an immutable raw copy
    → publish validated data for Snakemake
```

NiFi deployment is optional in v0.3.1. The synthetic workflow remains fully
runnable without it.

## Docker

```bash
docker build -t hydro-flow-ai:0.3.1 .
docker compose up --build
```

Open `http://localhost:8000/docs`. API output is research guidance, not an
official forecast or warning.

## Real-data research foundation

The broader repository contains two complementary real-data scopes.

### Validated reconstruction cohort

- 5,740 daily observations;
- two Utah USGS gauges;
- 2012–2019;
- one-to-one date reconstruction independently validated;
- intended to establish a leakage-aware temporal modelling workflow.

| NWIS site | Station |
|---|---|
| `10133800` | East Canyon Creek near Jeremy Ranch, Utah |
| `10133600` | McLeod Creek near Park City, Utah |

### Multi-station NWM evaluation cohort

- 296,161 station-day observations;
- 30 USGS stations;
- approximately 1990–2020, depending on station availability;
- intended for raw NWM baselines, high-flow diagnostics, scale-anomaly
  screening and eligibility assessment.

Five stations are currently flagged for scientific review before pooled
modelling. A flag does not establish that a station is erroneous; unresolved
stations remain outside the model-eligible cohort.

## Leakage controls

- Use chronological or event-based splitting.
- Keep complete storms within one split.
- Use only forecast vintages available at issue time.
- Fit scalers and imputers using training data only.
- Prevent lagged observations from crossing the forecast issue time.
- Incorporate realistic upstream travel times.
- Derive event thresholds from training data or official thresholds.
- Evaluate unseen basins and extreme periods.
- Register every column with its source window and forecast-time availability.
- Test derived columns for future information before modelling.
- Rebuild climatologies and other target-derived features from training rows only.
- Choose thresholds and decision rules on validation data, never on the test period.

## Repository structure

```text
HYDRO-FLOW-AI/
├── .github/workflows/ci.yml
├── configs/
├── dags/hydroflow_pipeline.py
├── docs/
├── knowledge/
├── src/
│   ├── hydro_flow_ai/          # original reconstruction package
│   └── hydroflow_ai/           # v0.3.1 correction/diagnostic package
├── tests/
├── results/                    # committed summary tables and figures only
│   ├── provenance/
│   ├── ablation_climatology*/
│   ├── heldout_test/
│   ├── montecarlo_future_info/
│   └── risk_decision/
├── workflow/
│   ├── Snakefile
│   ├── HighFlowValidation.smk
│   ├── validate_high_flow.py
│   ├── ablation_climatology.py
│   ├── heldout_test.py
│   ├── heldout_metrics.py
│   ├── heldout_block_bootstrap.py
│   ├── montecarlo_future_info.py
│   ├── risk_decision.py
│   ├── envs/
│   └── profiles/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

Generated data, models, reports, Snakemake state, and virtual environments are
excluded from version control.

## Direct CLI use

```bash
hydroflow make-demo --output data/demo.csv
hydroflow train --data data/demo.csv --output artifacts
hydroflow evaluate --data data/demo.csv --artifacts artifacts
hydroflow build-knowledge --artifacts artifacts
hydroflow diagnose --artifacts artifacts --station S000
hydroflow serve --artifacts artifacts
hydroflow smoke
```

## Reproducibility principles

- Configuration is separated from code.
- Intermediate artifacts are explicit workflow products.
- Chronological splits replace random row splitting.
- Dependencies are declared in `pyproject.toml`.
- Docker provides a portable runtime.
- CI executes linting, tests, and a smoke workflow.
- Diagnostics include evidence identifiers and sources.
- Strong stations are monitored for degradation, not only weak stations for gain.

## Roadmap

### v0.4

- issue-time-safe multi-horizon targets from 15 minutes to 24 hours;
- per-station validation summaries and explicit skill classes;
- official or training-derived event thresholds;
- probabilistic quantiles and calibration;
- real USGS/NWM ingestion adapters.

### Paper 1 follow-up

- matched comparison with the original PP-ML method on identical held-out gauge-days;
- refit bootstrap and event-based resampling of flood detection;
- provider confirmation for precipitation, temperature, storage and SWE;
- archival release with a DOI for the exact Paper 1 code version.

### Later research

- temporal GRU or Temporal Fusion Transformer;
- travel-time-aware river-network GNN;
- adaptive NWM/GBM/GNN gating;
- NiFi deployment and replay testing;
- Airflow champion-challenger scheduling;
- drift and data-freshness monitoring;
- transfer evaluation on unseen basins.

## Documentation

- [Workflow instructions](workflow/README.md)
- [Project plan](docs/PROJECT_PLAN.md)
- [Model card](docs/MODEL_CARD.md)
- [Knowledge graph](docs/KNOWLEDGE_GRAPH.md)
- [References](docs/REFERENCES.md)

## Citation

If you use this research software, cite the repository and the exact release or
commit used. A formal archival citation will be added after an archival release.

## Contributing

Contributions should preserve temporal validity, source provenance,
station-level evaluation, deterministic workflow behavior, and the distinction
between implemented capabilities and future research claims.

## License

MIT License. See [LICENSE](LICENSE).
