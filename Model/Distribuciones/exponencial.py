import math
import numpy as np
from Model.distribution import Distribution


class ExponentialDistribution(Distribution):
    def __init__(self, lam: float) -> None:
        if isinstance(lam, bool) or lam <= 0:
            raise ValueError("lambda debe ser mayor que 0.")
        self.lam = float(lam)

    @property
    def name(self) -> str:
        return "Exponencial"

    def uniforms_per_sample(self) -> int:
        return 1

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        # X = -ln(1 - U) / lambda
        return -np.log(1.0 - u_arr) / self.lam

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        # f(x) = lambda * e^(-lambda * x) para x >= 0
        density = self.lam * np.exp(-self.lam * x_arr)
        return np.where(x_arr >= 0.0, density, 0.0)

    def theoretical_mean(self) -> float:
        # E[X] = 1 / lambda
        return 1.0 / self.lam

    def theoretical_variance(self) -> float:
        # Var(X) = 1 / lambda^2
        return 1.0 / (self.lam ** 2)
