from dataclasses import dataclass
import numpy as np
from Factory.distribution_factory import DistributionFactory
from Model.distribution import Distribution
from Model.Escenario.escenario import Escenario
from Service.acceptance_rejection import AcceptanceRateResult, AcceptanceRejectionGenerator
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
        acceptance_generator: AcceptanceRejectionGenerator | None = None,
    ) -> None:
        self._escenario = escenario
        self._generator = generator
        self._statistics_service = statistics_service
        self._acceptance_generator = acceptance_generator or AcceptanceRejectionGenerator()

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

    def run_acceptance_rates(self) -> list[AcceptanceRateResult]:
        results: list[AcceptanceRateResult] = []
        for idx, name in enumerate(self._escenario.acceptance_distributions):
            if name not in self._escenario.distributions:
                raise ValueError(f"Distribución no configurada en el escenario: {name}")
            distribution = DistributionFactory.create(name, self._escenario.distributions[name])
            results.append(
                self._acceptance_generator.evaluate_acceptance_rate(
                    distribution,
                    self._escenario.n,
                    self._escenario.seed + idx,
                )
            )
        return results