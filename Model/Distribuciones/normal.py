import math
import numpy as np
from scipy.stats import norm
from Model.distribution import Distribution


class NormalDistribution(Distribution):
    def __init__(self, mu: float = 0.0, sigma: float = 1.0) -> None:
        if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("mu debe ser finito y sigma debe ser finito y mayor que 0.")
        self.mu = float(mu)
        self.sigma = float(sigma)

    @property
    def name(self) -> str:
        return "Normal"

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        # X = mu + sigma * Phi^(-1)(U)
        return norm.ppf(u_arr, loc=self.mu, scale=self.sigma)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        # f(x) = (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((x - mu) / sigma)^2)
        coeff = 1.0 / (self.sigma * math.sqrt(2.0 * math.pi))
        return coeff * np.exp(-0.5 * ((x_arr - self.mu) / self.sigma) ** 2)

    def theoretical_mean(self) -> float:
        # E[X] = mu
        return self.mu

    def theoretical_variance(self) -> float:
        # Var(X) = sigma^2
        return self.sigma ** 2