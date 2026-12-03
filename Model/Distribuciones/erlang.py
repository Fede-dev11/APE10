import math
import numpy as np
from Model.distribution import Distribution


class ErlangDistribution(Distribution):
    def __init__(self, k: int, lam: float) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k debe ser un entero mayor o igual a 1.")
        if lam <= 0:
            raise ValueError("lambda debe ser mayor que 0.")
        self.k = k
        self.lam = float(lam)

    @property
    def name(self) -> str:
        return "Erlang"

    def uniforms_per_sample(self) -> int:
        return self.k

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1, self.k)
        # X = -(1 / lambda) * sum(ln(1 - U_i)), i = 1..k
        return -np.sum(np.log(1.0 - u_arr), axis=1) / self.lam

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        x_safe = np.maximum(x_arr, 0.0)
        # f(x) = (lambda^k * x^(k - 1) * e^(-lambda * x)) / (k - 1)!
        density = (
            (self.lam ** self.k)
            * (x_safe ** (self.k - 1))
            * np.exp(-self.lam * x_safe)
            / math.factorial(self.k - 1)
        )
        return np.where(x_arr >= 0.0, density, 0.0)

    def theoretical_mean(self) -> float:
        # E[X] = k / lambda
        return self.k / self.lam

    def theoretical_variance(self) -> float:
        # Var(X) = k / lambda^2
        return self.k / (self.lam ** 2)