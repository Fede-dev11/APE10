from dataclasses import dataclass
import numpy as np
from Model.distribution import Distribution
from Service.generator_strategy import GeneratorStrategy


@dataclass(frozen=True)
class AcceptanceRateResult:
    distribution_name: str
    support: tuple[float, float]
    theoretical_efficiency_pct: float
    experimental_efficiency_pct: float


class AcceptanceRejectionGenerator(GeneratorStrategy):
    def __init__(self) -> None:
        self.last_acceptance_rate: float | None = None

    def _get_support(self, distribution: Distribution) -> tuple[float, float]:
        if hasattr(distribution, "limite_inferior") and hasattr(distribution, "limite_superior"):
            return float(distribution.limite_inferior), float(distribution.limite_superior)
        if hasattr(distribution, "a") and hasattr(distribution, "b") and hasattr(distribution, "c"):
            return float(distribution.a), float(distribution.b)
        if distribution.name.lower() in ("beta", "johnson sb"):
            return 0.0, 1.0

        mean = distribution.theoretical_mean()
        std = distribution.theoretical_std()
        if distribution.name.lower() in ("exponencial", "erlang", "gamma"):
            return 0.0, mean + 6.0 * std
        return mean - 5.0 * std, mean + 5.0 * std

    def _sample_uniform_proposal(
        self,
        distribution: Distribution,
        n: int,
        seed: int,
        margin: float = 1.0,
    ) -> tuple[np.ndarray, float, float, tuple[float, float]]:
        if n <= 0:
            raise ValueError("n debe ser mayor que 0.")
        if distribution.name.lower() == "poisson":
            raise ValueError("Aceptación-rechazo continua no aplica a la distribución discreta Poisson.")

        low, high = self._get_support(distribution)
        grid = np.linspace(low + 1e-9, high - 1e-9, 200_001)
        f_max = float(np.max(distribution.pdf(grid)))
        m_bound = f_max * margin
        if not np.isfinite(m_bound) or m_bound <= 0.0:
            raise ValueError(f"No se pudo acotar M para {distribution.name}.")

        rng = np.random.default_rng(seed)
        accepted_chunks: list[np.ndarray] = []
        accepted_total = 0
        attempts = 0
        batch_size = max(n, 1024)

        while accepted_total < n:
            x_cand = rng.uniform(low, high, size=batch_size)
            u_cand = rng.uniform(0.0, m_bound, size=batch_size)
            mask = u_cand <= distribution.pdf(x_cand)
            hits = np.flatnonzero(mask)
            needed = n - accepted_total

            if hits.size >= needed:
                attempts += int(hits[needed - 1]) + 1
                accepted_chunks.append(x_cand[hits[:needed]])
                accepted_total = n
                break

            attempts += batch_size
            accepted_chunks.append(x_cand[hits])
            accepted_total += hits.size

        samples = np.concatenate(accepted_chunks)
        experimental_rate = n / attempts
        theoretical_rate = 1.0 / (m_bound * (high - low))
        self.last_acceptance_rate = experimental_rate
        return samples, theoretical_rate, experimental_rate, (low, high)

    def generate(self, distribution: Distribution, n: int, seed: int) -> np.ndarray:
        if n <= 0:
            raise ValueError("n debe ser mayor que 0.")

        if hasattr(distribution, "generar"):
            samples = distribution.generar(n, semilla=seed)
            self.last_acceptance_rate = getattr(distribution, "tasa_aceptacion", None)
            return samples

        samples, _, _, _ = self._sample_uniform_proposal(distribution, n, seed, margin=1.05)
        return samples

    def evaluate_acceptance_rate(
        self,
        distribution: Distribution,
        n: int,
        seed: int,
    ) -> AcceptanceRateResult:
        _, theoretical_rate, experimental_rate, support = self._sample_uniform_proposal(
            distribution,
            n,
            seed,
            margin=1.0,
        )
        return AcceptanceRateResult(
            distribution_name=distribution.name,
            support=support,
            theoretical_efficiency_pct=theoretical_rate * 100.0,
            experimental_efficiency_pct=experimental_rate * 100.0,
        )