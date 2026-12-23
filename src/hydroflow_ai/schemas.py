# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : src/hydroflow_ai/schemas.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Split:
    train: Any
    validation: Any
    test: Any


@dataclass(frozen=True)
class MetricBundle:
    kge: float
    nse: float
    rmse: float
    mae: float
    percent_bias: float
    correlation: float
    variability_ratio: float
    bias_ratio: float

    def as_dict(self) -> dict[str, float]:
        return self.__dict__.copy()
