from math import exp, pi, sqrt
from operator import index

import numpy as np
from scipy.special import expit
from scipy.stats import johnsonsb

from Model.distribution import Distribution


class JohnsonDistribution(Distribution):
    """Johnson SB para variables continuas acotadas, como proporciones de uso.

    Por defecto, a=0.5 introduce asimetría y b=1.0 fija la forma.
    """

    def __init__(self, a: float = 0.5, b: float = 1.0, semilla: int = 42) -> None:
        if not np.isfinite(a) or not np.isfinite(b) or b <= 0:
            raise ValueError("a debe ser finito y b debe ser finito y positivo")
        self.a = a
        self.b = b
        self.distribucion = johnsonsb(a, b)
        self.rng = np.random.default_rng(semilla)
        self.tasa_aceptacion = None

    @property
    def name(self) -> str:
        return "Johnson SB"

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        return self.distribucion.ppf(u)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return self.distribucion.pdf(x)

    def theoretical_mean(self) -> float:
        return float(self.distribucion.mean())

    def theoretical_variance(self) -> float:
        return float(self.distribucion.var())

    def generar(self, cantidad: int = 10_000) -> np.ndarray:
        """Genera muestras por aceptación-rechazo y guarda la tasa observada."""
        cantidad = index(cantidad)
        if cantidad < 1:
            raise ValueError("La cantidad de muestras debe ser positiva")

        normales = []
        intentos = 0
        constante_normal = 1 / sqrt(2 * pi)
        while len(normales) < cantidad:
            z = self.rng.laplace()
            intentos += 1
            # Propuesta Laplace(0, 1) y envolvente 2: aceptación teórica del 50 %.
            probabilidad = constante_normal * exp(abs(z) - z**2 / 2)
            if self.rng.random() < probabilidad:
                normales.append(z)

        self.tasa_aceptacion = cantidad / intentos
        return expit((np.asarray(normales) - self.a) / self.b)
