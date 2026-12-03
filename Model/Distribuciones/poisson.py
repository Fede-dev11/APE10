import math
import numpy as np
from Model.distribution import Distribution


class PoissonDistribution(Distribution):
    def __init__(self, lam: float) -> None:
        if isinstance(lam, bool) or lam <= 0:
            raise ValueError("lambda debe ser mayor que 0.")
        self.lam = float(lam)
        # Tabla de la CDF acumulada, hasta una cola despreciable (> 20 sigma)
        k_max = int(math.ceil(self.lam + 20.0 * math.sqrt(self.lam) + 50.0))
        ks = np.arange(0, k_max + 1)
        self._cdf = np.cumsum(self._pmf(ks))

    @property
    def name(self) -> str:
        return "Poisson"

    def _pmf(self, k: np.ndarray) -> np.ndarray:
        k_arr = np.asarray(k, dtype=np.float64)
        # p(k) = (e^(-lambda) * lambda^k) / k!  (se usa lgamma para estabilidad numérica)
        log_p = -self.lam + k_arr * math.log(self.lam) - np.vectorize(math.lgamma)(k_arr + 1.0)
        return np.exp(log_p)

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        # X = min{k : F(k) >= U}, con F(k) = sum_{i=0..k} p(i)
        k = np.searchsorted(self._cdf, u_arr, side="left")
        return np.minimum(k, len(self._cdf) - 1).astype(np.float64)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        # Función de masa de probabilidad (distribución discreta): p(k) para k entero >= 0
        x_arr = np.asarray(x, dtype=np.float64)
        is_valid = (x_arr >= 0.0) & (x_arr == np.floor(x_arr))
        pmf = self._pmf(np.where(is_valid, x_arr, 0.0))
        return np.where(is_valid, pmf, 0.0)

    def theoretical_mean(self) -> float:
        # E[X] = lambda
        return self.lam

    def theoretical_variance(self) -> float:
        # Var(X) = lambda
        return self.lam
