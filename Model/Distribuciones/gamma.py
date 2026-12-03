import math
import numpy as np
from Model.distribution import Distribution


class GammaDistribution(Distribution):
    def __init__(self, k: float, lam: float) -> None:
        if isinstance(k, bool) or k <= 0:
            raise ValueError("k (shape) debe ser mayor que 0.")
        if isinstance(lam, bool) or lam <= 0:
            raise ValueError("lambda (rate) debe ser mayor que 0.")
        self.k = float(k)
        self.lam = float(lam)

    @property
    def name(self) -> str:
        return "Gamma"

    def uniforms_per_sample(self) -> int:
        if float(self.k).is_integer():
            return int(self.k)
        return 1

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        if float(self.k).is_integer():
            # Suma de k exponenciales (forma cerrada, igual que Erlang)
            k_int = int(self.k)
            u_arr = u_arr.reshape(-1, k_int)
            return -np.sum(np.log(1.0 - u_arr), axis=1) / self.lam
        # Gamma general: inversa de la CDF via scipy (el proyecto ya depende de scipy)
        from scipy.stats import gamma as _gamma
        return _gamma.ppf(u_arr, a=self.k, scale=1.0 / self.lam)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        x_safe = np.maximum(x_arr, 0.0)
        # f(x) = (lambda^k * x^(k-1) * e^(-lambda*x)) / Gamma(k)
        # Se computa en escala logaritmica con lgamma para estabilidad numerica.
        log_density = (
            self.k * math.log(self.lam)
            + (self.k - 1.0) * np.log(np.maximum(x_safe, 1e-300))
            - self.lam * x_safe
            - math.lgamma(self.k)
        )
        density = np.exp(log_density)
        return np.where(x_arr >= 0.0, density, 0.0)

    def theoretical_mean(self) -> float:
        # E[X] = k / lambda
        return self.k / self.lam

    def theoretical_variance(self) -> float:
        # Var(X) = k / lambda^2
        return self.k / (self.lam ** 2)
