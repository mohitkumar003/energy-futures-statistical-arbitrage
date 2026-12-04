"""Econometrics package: Engle-Granger, Johansen VECM, ADF, and OU diagnostics."""

from energy_stat_arb.econometrics.cointegration import (
    ADFResult,
    DeterministicTrend,
    EngleGrangerResult,
    OUHalfLifeResult,
    adfuller_test,
    engle_granger_test,
    estimate_ou_half_life,
    generate_cointegrated_pair,
    generate_independent_random_walks,
    mackinnon_critical_values,
)
from energy_stat_arb.econometrics.johansen import (
    DetOrder,
    JohansenResult,
    generate_cointegrated_basket,
    generate_independent_multivariate_walks,
    johansen_critical_values,
    johansen_test,
    select_cointegration_rank,
)

__all__ = [
    "ADFResult",
    "DetOrder",
    "DeterministicTrend",
    "EngleGrangerResult",
    "JohansenResult",
    "OUHalfLifeResult",
    "adfuller_test",
    "engle_granger_test",
    "estimate_ou_half_life",
    "generate_cointegrated_basket",
    "generate_cointegrated_pair",
    "generate_independent_multivariate_walks",
    "generate_independent_random_walks",
    "johansen_critical_values",
    "johansen_test",
    "mackinnon_critical_values",
    "select_cointegration_rank",
]
