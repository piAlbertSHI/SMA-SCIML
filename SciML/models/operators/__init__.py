"""Dependency-light neural-operator prototypes for the audited WP4 corpus."""

from .data import OperatorBatch, load_protocol_holdout, manifest_coverage
from .deeponet import DeepONetStyleRandomFeatureRegressor
from .metrics import operator_metrics, training_temperature_range
from .spectral import SpectralResidualBaseline
from .fno2d import FNO2DConfig, SpaceTimeFNO2d, SpectralConv2d
from .graph_operator import GraphOperatorConfig, GraphMessageLayer, PathGraphSpaceTimeOperator
from .hro_general import HROGeneralConfig, HROGeneralOperator, make_hro_general_config
from .general_baselines import (
    PointOperatorConfig,
    PointDeepONet,
    GraphNeuralOperator,
    RegularGridFNO,
    RegularGridPointAdapter,
)

__all__ = [
    "OperatorBatch",
    "SpectralResidualBaseline",
    "DeepONetStyleRandomFeatureRegressor",
    "load_protocol_holdout",
    "manifest_coverage",
    "operator_metrics",
    "training_temperature_range",
    "FNO2DConfig",
    "SpaceTimeFNO2d",
    "SpectralConv2d",
    "GraphOperatorConfig",
    "GraphMessageLayer",
    "PathGraphSpaceTimeOperator",
    "HROGeneralConfig",
    "HROGeneralOperator",
    "make_hro_general_config",
    "PointOperatorConfig",
    "PointDeepONet",
    "GraphNeuralOperator",
    "RegularGridFNO",
    "RegularGridPointAdapter",
]
