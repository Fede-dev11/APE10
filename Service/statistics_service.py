from dataclasses import dataclass
import numpy as np
from Model.distribution import Distribution


@dataclass(frozen=True)
class StatisticsResult:
    distribution_name: str
    experimental_mean: float
    theoretical_mean: float
    experimental_variance: float
    theoretical_variance: float
    experimental_std: float
    theoretical_std: float
    mean_error_pct: float
    variance_error_pct: float


class StatisticsService:
    @staticmethod
    def evaluate(distribution: Distribution, samples: np.ndarray) -> StatisticsResult:
        # E_exp = (1 / n) * sum(x_i)
        exp_mean = float(np.mean(samples))
        # s^2 = sum((x_i - media)^2) / (n - 1)
        exp_var = float(np.var(samples, ddof=1))
        # s = sqrt(s^2)
        exp_std = float(np.std(samples, ddof=1))

        theo_mean = distribution.theoretical_mean()
        theo_var = distribution.theoretical_variance()
        theo_std = distribution.theoretical_std()

        # Error% = |exp - teo| / |teo| * 100
        mean_err = abs(exp_mean - theo_mean) / abs(theo_mean) * 100.0 if theo_mean != 0 else 0.0
        var_err = abs(exp_var - theo_var) / abs(theo_var) * 100.0 if theo_var != 0 else 0.0

        return StatisticsResult(
            distribution_name=distribution.name,
            experimental_mean=exp_mean,
            theoretical_mean=theo_mean,
            experimental_variance=exp_var,
            theoretical_variance=theo_var,
            experimental_std=exp_std,
            theoretical_std=theo_std,
            mean_error_pct=mean_err,
            variance_error_pct=var_err,
        )