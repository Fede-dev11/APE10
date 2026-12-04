from dataclasses import dataclass
import numpy as np
from Factory.distribution_factory import DistributionFactory
from Model.distribution import Distribution
from Model.Escenario.escenario import Escenario
from Service.generator_strategy import GeneratorStrategy
from Service.statistics_service import StatisticsResult, StatisticsService


@dataclass(frozen=True)
class SimulationOutput:
    distribution: Distribution
    samples: np.ndarray
    statistics: StatisticsResult


class SimulationController:
    def __init__(
        self,
        escenario: Escenario,
        generator: GeneratorStrategy,
        statistics_service: StatisticsService,
    ) -> None:
        self._escenario = escenario
        self._generator = generator
        self._statistics_service = statistics_service

    def run(self) -> list[SimulationOutput]:
        outputs: list[SimulationOutput] = []
        for idx, (name, params) in enumerate(self._escenario.distributions.items()):
            distribution = DistributionFactory.create(name, params)
            samples = self._generator.generate(
                distribution,
                self._escenario.n,
                self._escenario.seed + idx,
            )
            stats = self._statistics_service.evaluate(distribution, samples)
            outputs.append(
                SimulationOutput(
                    distribution=distribution,
                    samples=samples,
                    statistics=stats,
                )
            )
        return outputs