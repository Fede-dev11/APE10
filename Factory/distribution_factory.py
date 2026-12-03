from Model.distribution import Distribution
from Model.Distribuciones.erlang import ErlangDistribution
from Model.Distribuciones.triangular import TriangularDistribution
from Model.Distribuciones.poisson import PoissonDistribution


class DistributionFactory:
    _REGISTRY: dict[str, type[Distribution]] = {
        "erlang": ErlangDistribution,
        "triangular": TriangularDistribution,
        "poisson": PoissonDistribution,
    }

    @classmethod
    def create(cls, name: str, params: dict[str, int | float]) -> Distribution:
        key = name.strip().lower()
        if key not in cls._REGISTRY:
            raise ValueError(f"Distribución no registrada: {name}")
        return cls._REGISTRY[key](**params)