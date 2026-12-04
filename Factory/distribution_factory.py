from Model.distribution import Distribution
from Model.Distribuciones.beta import DistribucionBeta
from Model.Distribuciones.erlang import ErlangDistribution
from Model.Distribuciones.exponencial import ExponentialDistribution
from Model.Distribuciones.gamma import GammaDistribution
from Model.Distribuciones.johnson import JohnsonDistribution
from Model.Distribuciones.normal import NormalDistribution
from Model.Distribuciones.poisson import PoissonDistribution
from Model.Distribuciones.triangular import TriangularDistribution
from Model.Distribuciones.uniforme import DistribucionUniforme


class DistributionFactory:
    _REGISTRY: dict[str, type[Distribution]] = {
        "uniforme": DistribucionUniforme,
        "beta": DistribucionBeta,
        "erlang": ErlangDistribution,
        "triangular": TriangularDistribution,
        "exponencial": ExponentialDistribution,
        "gamma": GammaDistribution,
        "poisson": PoissonDistribution,
        "johnson": JohnsonDistribution,
        "normal": NormalDistribution,
    }

    @classmethod
    def create(cls, name: str, params: dict[str, int | float]) -> Distribution:
        key = name.strip().lower()
        if key not in cls._REGISTRY:
            raise ValueError(f"Distribución no registrada: {name}")
        return cls._REGISTRY[key](**params)