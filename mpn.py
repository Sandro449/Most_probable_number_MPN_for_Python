import math
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp
from typing import Any


def mpn_maximum_likelihood_estimation(experiment: Any, inoculum_amounts: list[float] | np.ndarray, positives: list[int] | np.ndarray, replicates: int) -> float:
    """
    Estimate Most-probable number (MPN) using Maximum Likelihood Estimation (MLE).

    Parameters:
        experiment (Any): Experiment identifier for error report purposes.
        inoculum_amounts (list[float] | np.ndarray): Log10 of sample inoculum (g | ml) (e.g., [-1.0, -2.0, -3.0, ...]).
        positives (list[int] | np.ndarray): Number of positive tubes at each dilution.
        replicates (int): Number of replicates per dilution.

    Returns:
        mpn (float): MPN estimate (0.0 if all tubes are negative, math.inf if all tubes are positive)
    """
    log10_w = np.asarray(inoculum_amounts, dtype=float)
    pos = np.asarray(positives, dtype=float)

    if log10_w.size == 0 or log10_w.shape != pos.shape:
        raise ValueError(f"Experiment {experiment}: inoculum_amounts and positives must be non-empty and the same length")
    if replicates <= 0 or not np.isfinite(replicates):
        raise ValueError(f"Experiment {experiment}: replicates must be a positive number")
    if not (np.all(np.isfinite(log10_w)) and np.all(np.isfinite(pos))):
        raise ValueError(f"Experiment {experiment}: inoculum_amounts and positives must be finite")
    if np.any(pos < 0) or np.any(pos > replicates):
        raise ValueError(f"Experiment {experiment}: positives must be between 0 and replicates")

    if np.sum(pos) == 0:
        return 0.0
    if np.all(pos == replicates):
        return math.inf

    # Shift log10 inoculum amounts so the largest dilution has scaled weight 1.0.
    # Let u = ln(lambda * 10**shift); then lambda * w_i = exp(u + log_w_i).
    shift = float(np.max(log10_w))
    log_w = (log10_w - shift) * math.log(10.0)
    w_scaled = np.exp(log_w)
    log_rhs = math.log(float(replicates) * float(np.sum(w_scaled)))

    pos_mask = pos > 0
    log_pos = np.log(pos[pos_mask])
    log_w_pos = log_w[pos_mask]
    neg_mask = pos < replicates

    def log_score(u: float) -> float:
        """
        Log-transformed exact Halvorson-Ziegler score equation:
        ln(sum(x_i * w_i / (1 - exp(-lambda * w_i)))) - ln(sum(n_i * w_i)).
        Strictly decreasing in u = ln(lambda * 10**shift).
        """
        log_z = u + log_w_pos
        log_prob = np.empty_like(log_z)
        small = log_z < -30.0
        large = log_z > 40.0
        mid = ~(small | large)
        if np.any(small):
            z_small = np.exp(log_z[small])
            log_prob[small] = log_z[small] - 0.5 * z_small
        if np.any(mid):
            log_prob[mid] = np.log(-np.expm1(-np.exp(log_z[mid])))
        if np.any(large):
            log_prob[large] = 0.0
        log_lhs = float(logsumexp(log_pos + log_w_pos - log_prob))
        return log_lhs - log_rhs

    # Initial bracket anchored to the positive/negative dilution window, widened dynamically
    u_low = -float(np.max(log_w_pos)) - 20.0
    u_high = -float(np.min(log_w[neg_mask])) + 20.0

    step = 20.0
    while log_score(u_low) <= 0.0:
        u_low -= step
        step *= 2.0
        if u_low < -1e6:
            raise ValueError(f"Experiment {experiment}: failed to bracket lower bound of MPN estimate")

    step = 20.0
    while log_score(u_high) >= 0.0:
        u_high += step
        step *= 2.0
        if u_high > 1e6:
            raise ValueError(f"Experiment {experiment}: failed to bracket upper bound of MPN estimate")

    u_root = brentq(log_score, u_low, u_high, xtol=1e-12, rtol=1e-12, maxiter=1000)
    log_mpn = u_root - shift * math.log(10.0)
    if log_mpn > math.log(np.finfo(float).max):
        return math.inf
    return float(math.exp(log_mpn))


def calculate_mpn_adjustment(mpn: float, sigma: float, skewness: float, z_alpha_over_2: float) -> tuple[float, float]:
    """
    Calculate the confidence interval given the MPN value.

    Parameters:
        mpn (float): The MPN estimate
        sigma (float): The standard deviation
        skewness (float): The skewness of the distribution
        z_alpha_over_2 (float): The critical value for the confidence interval (e.g., 1.96 for 95% CI)

    Returns:
        confidence_interval (tuple[float, float]): Confidence interval limits (CI_low, CI_high) in linear scale
    """
    if mpn < 0:
        raise ValueError("MPN estimate must be non-negative")
    if mpn == 0:
        return (0.0, math.nan)
    if math.isinf(mpn):
        return (math.nan, math.inf)

    # Convert MPN to log10
    log_mpn = np.log10(mpn)

    # Apply Cornish-Fisher skewness term with the same sign to both quantiles,
    # since ((-z)**2 - 1) / 6 == (z**2 - 1) / 6.
    skew_shift = (((z_alpha_over_2 ** 2) - 1) / 6) * skewness * sigma
    log_adjusted_mpn_low = log_mpn - z_alpha_over_2 * sigma + skew_shift
    log_adjusted_mpn_high = log_mpn + z_alpha_over_2 * sigma + skew_shift

    # Convert to linear scale
    adjusted_mpn_low = float(10 ** log_adjusted_mpn_low)
    adjusted_mpn_high = float(10 ** log_adjusted_mpn_high)

    return (adjusted_mpn_low, adjusted_mpn_high)


def calculate_mpn(data: pd.DataFrame, replicates: int, column_names: list[str], sigma: float=0.2, skewness: float=0.1, z_alpha_over_2: float=1.96, transform_inoculum_log10: bool=True) -> pd.DataFrame:
    """
    Calculate Most-probable number (MPN) for a DataFrame using Maximum Likelihood Estimation (MLE),
    and compute confidence intervals.

    Parameters:
        data (pd.DataFrame): Input data with three columns for (1) experiment identifier, (2) inoculum used in g or ml, and (3) the number of positive outcomes.
        column_names (list[str]): List containing the three column names for (1) experiment identifier, (2) inoculum used in g or ml, and (3) the number of positive outcomes.
        replicates (int): Number of indipendent trials per dilution level.
        sigma (float, optional): Standard deviation for confidence interval calculation.
        skewness (float, optional): Skewness for confidence interval calculation.
        z_alpha_over_2 (float, optional): The critical value for the confidence interval (default 1.96 for 95% CI).
        transform_inoculum_log10 (bool, optional): Boolean if inoculum is not yet log10 transfomed (True if inoculum = [0.1, 0.01, 0.001, etc ...]).

    Returns:
        result (pandas.DataFrame): Contains experiment identifier, MPN, and confidence intervals.
    """

    print("\nInitiate mpn calculation.\n")

    data = data.copy()
    results = []
    if transform_inoculum_log10:
        data[column_names[1]] = np.log10(data[column_names[1]])
        print("Transform inoculum amount to log10.\n")

    for experiment, group in data.groupby(column_names[0]):
        inoculum_amounts = group[column_names[1]].tolist()  # Convert to list
        positives = group[column_names[2]].tolist()  # Convert to list
        print(f"Calculate mpn for {experiment}.")

        try:
            mpn = mpn_maximum_likelihood_estimation(experiment, inoculum_amounts=inoculum_amounts, positives=positives, replicates=replicates)
            ci_limits = calculate_mpn_adjustment(mpn, sigma, skewness, z_alpha_over_2)
            results.append({
                column_names[0]: experiment,
                "MPN": mpn,
                "CI_low": ci_limits[0],
                "CI_high": ci_limits[1]
            })
        except ValueError as e:
            print(f"Error for experiment {experiment}: {e}")

    print("\nMPN calculation done.\n")
    return pd.DataFrame(results)
