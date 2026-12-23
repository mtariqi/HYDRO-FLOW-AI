# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/HighFlowValidation.smk
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

# Run from the repository root with a local --configfile.
OUT = "results/high_flow_validation"

rule validate_high_flow:
    input:
        script="workflow/validate_high_flow.py",
        data=config["validation_parquet"],
        stations=config["validation_station_qc"],
        features=config["validation_feature_registry"],
    output:
        metrics=f"{OUT}/metrics.csv",
        events=f"{OUT}/events.csv",
    params:
        out=OUT,
    threads: 4
    shell:
        "OMP_NUM_THREADS={threads} python {input.script:q} {input.data:q} "
        "{input.stations:q} {input.features:q} {params.out:q}"
