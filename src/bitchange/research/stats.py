"""Pure statistics for honest, overfitting-aware strategy validation.

These helpers exist to answer one question the current pipeline cannot:
after trying many strategy variants and picking the best, is the surviving
edge real or just the luckiest draw? The deflated Sharpe ratio penalises the
observed Sharpe for the number of trials, the skew/kurtosis of the returns,
and the sample length, so a strategy cannot pass simply by being searched for.

No numpy/scipy dependency: the normal CDF / inverse-CDF come from
``statistics.NormalDist`` (Python 3.8+).

References:
- Bailey & López de Prado, "The Sharpe Ratio Efficient Frontier" (2012).
- Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014).
"""

from __future__ import annotations

import math
from statistics import NormalDist

_NORMAL = NormalDist()
_EULER_MASCHERONI = 0.5772156649015329


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def stdev(values: list[float], ddof: int = 1) -> float:
    """Sample standard deviation. Returns 0.0 when undefined."""

    count = len(values)
    if count - ddof <= 0:
        return 0.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / (count - ddof)
    return math.sqrt(max(variance, 0.0))


def _central_moment(values: list[float], order: int) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    avg = mean(values)
    return sum((value - avg) ** order for value in values) / count


def skewness(values: list[float]) -> float:
    """Population (biased) skewness. 0.0 when variance is degenerate."""

    if len(values) < 3:
        return 0.0
    m2 = _central_moment(values, 2)
    if m2 <= 1e-18:
        return 0.0
    m3 = _central_moment(values, 3)
    return m3 / (m2**1.5)


def kurtosis(values: list[float]) -> float:
    """Non-excess kurtosis (a normal distribution has 3.0)."""

    if len(values) < 4:
        return 3.0
    m2 = _central_moment(values, 2)
    if m2 <= 1e-18:
        return 3.0
    m4 = _central_moment(values, 4)
    return m4 / (m2**2)


def sharpe_ratio(returns: list[float], risk_free: float = 0.0) -> float:
    """Per-observation Sharpe ratio (not annualised). 0.0 when undefined."""

    if len(returns) < 2:
        return 0.0
    excess = [value - risk_free for value in returns]
    deviation = stdev(excess, ddof=1)
    if deviation <= 1e-18:
        return 0.0
    return mean(excess) / deviation


def t_statistic(returns: list[float]) -> float:
    """One-sample t statistic of the mean against zero."""

    count = len(returns)
    if count < 2:
        return 0.0
    deviation = stdev(returns, ddof=1)
    if deviation <= 1e-18:
        return 0.0
    return mean(returns) / (deviation / math.sqrt(count))


def two_sided_p_value(returns: list[float]) -> float:
    """Two-sided p-value for mean != 0, using a normal approximation.

    A normal approximation (rather than Student-t) keeps the module
    dependency-free. With few observations it is mildly optimistic, which is
    acceptable because the deflated Sharpe ratio is the primary gate.
    """

    if len(returns) < 2:
        return 1.0
    t_value = abs(t_statistic(returns))
    return 2.0 * (1.0 - _NORMAL.cdf(t_value))


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    skew: float,
    kurt: float,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sharpe``.

    All Sharpe inputs are per-observation (not annualised).
    """

    if n_observations < 2:
        return 0.0
    denominator = 1.0 - skew * observed_sharpe + ((kurt - 1.0) / 4.0) * observed_sharpe**2
    if denominator <= 1e-18:
        return 0.0
    numerator = (observed_sharpe - benchmark_sharpe) * math.sqrt(n_observations - 1)
    return _NORMAL.cdf(numerator / math.sqrt(denominator))


def expected_max_sharpe(variance_of_trials: float, n_trials: int) -> float:
    """Expected maximum Sharpe from ``n_trials`` independent strategies.

    This is the multiple-testing benchmark a real edge must clear. It grows
    with the number of variants searched, so trying more strategies raises the
    bar instead of handing out a free pass.
    """

    if n_trials < 1 or variance_of_trials <= 0.0:
        return 0.0
    trials = max(2, n_trials)
    sigma = math.sqrt(variance_of_trials)
    z1 = _NORMAL.inv_cdf(1.0 - 1.0 / trials)
    z2 = _NORMAL.inv_cdf(1.0 - 1.0 / (trials * math.e))
    return sigma * ((1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    skew: float,
    kurt: float,
    n_trials: int,
    variance_of_trials: float,
) -> float:
    """Probabilistic Sharpe ratio deflated by the number of trials.

    Returns the probability (0..1) that the selected strategy's true Sharpe is
    positive *after* accounting for the fact that it was the best of
    ``n_trials`` searched variants. Values above ~0.95 indicate the edge is
    unlikely to be a data-snooping artefact.
    """

    benchmark = expected_max_sharpe(variance_of_trials, n_trials)
    return probabilistic_sharpe_ratio(
        observed_sharpe,
        n_observations,
        skew,
        kurt,
        benchmark_sharpe=benchmark,
    )
