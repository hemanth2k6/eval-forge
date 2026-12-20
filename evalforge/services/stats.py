"""Statistical helpers for run comparisons (percentiles, paired bootstrap, Wilcoxon)."""

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

SignificanceMethod = Literal["bootstrap", "wilcoxon"]


@dataclass(frozen=True, slots=True)
class SignificanceResult:
    """Result of a paired significance test on `candidate - baseline` differences."""

    method: SignificanceMethod
    n_pairs: int
    mean_diff: float
    p_value: float
    alpha: float
    significant: bool
    ci_low: float | None = None
    ci_high: float | None = None
    statistic: float | None = None


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute a linear-interpolated percentile in [0, 100] (PostgreSQL PERCENTILE_CONT)."""
    if not values:
        return None
    if pct < 0.0 or pct > 100.0:
        raise ValueError("pct must be between 0 and 100.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(ordered[lower])
    fraction = pos - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def paired_bootstrap_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> SignificanceResult:
    """Two-sided paired bootstrap test and percentile CI on `candidate - baseline`."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate sequences must have the same length.")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    n = len(baseline)
    if n == 0:
        return SignificanceResult(
            method="bootstrap",
            n_pairs=0,
            mean_diff=0.0,
            p_value=1.0,
            alpha=alpha,
            significant=False,
        )

    diffs = [float(c - b) for b, c in zip(baseline, candidate, strict=True)]
    observed_diff = statistics.fmean(diffs)
    if n < 2:
        return SignificanceResult(
            method="bootstrap",
            n_pairs=n,
            mean_diff=observed_diff,
            p_value=1.0,
            alpha=alpha,
            significant=False,
            ci_low=observed_diff,
            ci_high=observed_diff,
        )

    if all(abs(d) <= 1e-12 for d in diffs):
        return SignificanceResult(
            method="bootstrap",
            n_pairs=n,
            mean_diff=0.0,
            p_value=1.0,
            alpha=alpha,
            significant=False,
            ci_low=0.0,
            ci_high=0.0,
        )

    rng = random.Random(seed)
    centered = [d - observed_diff for d in diffs]
    ci_means: list[float] = []
    exceed_count = 0
    abs_obs = abs(observed_diff) - 1e-12

    for _ in range(n_resamples):
        # Sample indices once so CI and H0 centered bootstrap share identical effort.
        idxs = rng.choices(range(n), k=n)
        ci_means.append(sum(diffs[i] for i in idxs) / n)
        null_mean = sum(centered[i] for i in idxs) / n
        if abs(null_mean) >= abs_obs:
            exceed_count += 1

    # Phipson-Smyth add-1 correction avoids reporting an impossible exact 0.0 p-value.
    p_value = (exceed_count + 1) / (n_resamples + 1)
    ci_low = percentile(ci_means, (alpha / 2.0) * 100.0)
    ci_high = percentile(ci_means, (1.0 - alpha / 2.0) * 100.0)

    return SignificanceResult(
        method="bootstrap",
        n_pairs=n,
        mean_diff=observed_diff,
        p_value=round(p_value, 6),
        alpha=alpha,
        significant=p_value < alpha,
        ci_low=round(ci_low, 6) if ci_low is not None else None,
        ci_high=round(ci_high, 6) if ci_high is not None else None,
    )


def _average_ranks(abs_values: Sequence[float]) -> tuple[list[float], list[int]]:
    indexed = sorted(enumerate(abs_values), key=lambda pair: pair[1])
    ranks = [0.0] * len(abs_values)
    tie_sizes: list[int] = []
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and abs(indexed[j][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        group_size = j - i
        if group_size > 1:
            tie_sizes.append(group_size)
        i = j
    return ranks, tie_sizes


def wilcoxon_signed_rank_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Two-sided Wilcoxon signed-rank test on paired `candidate - baseline` differences."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate sequences must have the same length.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    n_total = len(baseline)
    if n_total == 0:
        return SignificanceResult(
            method="wilcoxon",
            n_pairs=0,
            mean_diff=0.0,
            p_value=1.0,
            alpha=alpha,
            significant=False,
            statistic=0.0,
        )

    diffs = [float(c - b) for b, c in zip(baseline, candidate, strict=True)]
    mean_diff = statistics.fmean(diffs)
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return SignificanceResult(
            method="wilcoxon",
            n_pairs=n_total,
            mean_diff=0.0,
            p_value=1.0,
            alpha=alpha,
            significant=False,
            statistic=0.0,
        )

    ranks, tie_sizes = _average_ranks([abs(d) for d in nonzero])
    w_pos = sum(rank for rank, d in zip(ranks, nonzero, strict=True) if d > 0)
    w_neg = sum(rank for rank, d in zip(ranks, nonzero, strict=True) if d < 0)
    w_stat = min(w_pos, w_neg)

    # Exact sign-flip distribution for small samples (including ties).
    if n <= 12:
        total_outcomes = 1 << n
        extreme = 0
        total_rank_sum = sum(ranks)
        for mask in range(total_outcomes):
            pos_sum = sum(ranks[idx] for idx in range(n) if (mask >> idx) & 1)
            stat = min(pos_sum, total_rank_sum - pos_sum)
            if stat <= w_stat + 1e-12:
                extreme += 1
        p_value = min(1.0, extreme / total_outcomes)
    else:
        mean_w = n * (n + 1) / 4.0
        tie_corr = sum(t**3 - t for t in tie_sizes) / 48.0
        var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
        if var_w <= 0.0:
            p_value = 1.0
        else:
            z = max(0.0, abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
            p_value = min(1.0, math.erfc(z / math.sqrt(2.0)))

    return SignificanceResult(
        method="wilcoxon",
        n_pairs=n_total,
        mean_diff=mean_diff,
        p_value=round(p_value, 6),
        alpha=alpha,
        significant=p_value < alpha,
        statistic=round(w_stat, 4),
    )


def run_significance_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    method: SignificanceMethod = "bootstrap",
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 42,
) -> SignificanceResult:
    """Dispatch to the configured paired significance test."""
    if method == "wilcoxon":
        return wilcoxon_signed_rank_test(baseline, candidate, alpha=alpha)
    if method == "bootstrap":
        return paired_bootstrap_test(
            baseline,
            candidate,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed,
        )
    raise ValueError(f"Unsupported significance method: {method!r}.")
