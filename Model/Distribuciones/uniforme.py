from math import isfinite as es_finito

import numpy as np

from Model.distribution import Distribution


class DistribucionUniforme(Distribution):
    def __init__(self, limite_inferior: float, limite_superior: float) -> None:
        if not (
            es_finito(limite_inferior)
            and es_finito(limite_superior)
            and limite_inferior < limite_superior
        ):
            raise ValueError("Los límites deben ser finitos y el inferior debe ser menor.")
        self.limite_inferior = float(limite_inferior)
        self.limite_superior = float(limite_superior)

    @property
    def name(self) -> str:
        return "Uniforme"

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        probabilidades = np.asarray(u, dtype=np.float64)
        amplitud = self.limite_superior - self.limite_inferior
        # Lleva las probabilidades de [0, 1] al intervalo entre los límites.
        return self.limite_inferior + probabilidades * amplitud

    def pdf(self, x: np.ndarray) -> np.ndarray:
        valores = np.asarray(x, dtype=np.float64)
        dentro_del_intervalo = (self.limite_inferior <= valores) & (
            valores <= self.limite_superior
        )
        amplitud = self.limite_superior - self.limite_inferior
        return np.where(dentro_del_intervalo, 1.0 / amplitud, 0.0)

    def theoretical_mean(self) -> float:
        return (self.limite_inferior + self.limite_superior) / 2.0

    def theoretical_variance(self) -> float:
        amplitud = self.limite_superior - self.limite_inferior
        return amplitud ** 2 / 12.0
