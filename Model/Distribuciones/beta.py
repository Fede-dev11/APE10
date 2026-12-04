from math import isfinite as es_finito

import numpy as np
from scipy.stats import beta as distribucion_beta

from Model.distribution import Distribution


class DistribucionBeta(Distribution):
    def __init__(self, alfa: float, beta: float) -> None:
        if not es_finito(alfa) or alfa <= 0:
            raise ValueError("alfa debe ser finito y mayor que 0.")
        if not es_finito(beta) or beta <= 0:
            raise ValueError("beta debe ser finito y mayor que 0.")
        self.alfa = float(alfa)
        self.beta = float(beta)

    @property
    def name(self) -> str:
        return "Beta"

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        probabilidades = u
        # ppf es la inversa de la función de distribución acumulada.
        return distribucion_beta.ppf(probabilidades, self.alfa, self.beta)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        valores = x
        # SciPy evalúa la densidad en [0, 1] y devuelve cero fuera.
        return distribucion_beta.pdf(valores, self.alfa, self.beta)

    def theoretical_mean(self) -> float:
        return self.alfa / (self.alfa + self.beta)

    def theoretical_variance(self) -> float:
        suma_parametros = self.alfa + self.beta
        media = self.theoretical_mean()
        return media * (self.beta / suma_parametros) / (suma_parametros + 1.0)
