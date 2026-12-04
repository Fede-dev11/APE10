import numpy as np
from Model.distribution import Distribution
from Service.generator_strategy import GeneratorStrategy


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

    def generate(self, distribution: Distribution, n: int, seed: int) -> np.ndarray:
        if n <= 0:
            raise ValueError("n debe ser mayor que 0.")

        if hasattr(distribution, "generar"):
            samples = distribution.generar(n, semilla=seed)
            self.last_acceptance_rate = getattr(distribution, "tasa_aceptacion", None)
            return samples

        if distribution.name.lower() == "poisson":
            raise ValueError("Aceptación-rechazo continua no aplica a la distribución discreta Poisson.")

        low, high = self._get_support(distribution)
        grid = np.linspace(low + 1e-6, high - 1e-6, 2000)
        m_bound = float(np.max(distribution.pdf(grid))) * 1.05
        if not np.isfinite(m_bound) or m_bound <= 0.0:
            raise ValueError(f"No se pudo acotar M para {distribution.name}.")

        rng = np.random.default_rng(seed)
        accepted_chunks: list[np.ndarray] = []
        accepted_total = 0
        attempts = 0
        batch_size = max(n, 1024)

        while accepted_total < n:
            x_cand = rng.uniform(low, high, size=batch_size)
            u_cand = rng.random(batch_size)
            # Aceptar si U <= f(X) / M
            mask = u_cand <= (distribution.pdf(x_cand) / m_bound)
            valid = x_cand[mask]
            attempts += batch_size
            accepted_chunks.append(valid)
            accepted_total += valid.size

        self.last_acceptance_rate = accepted_total / attempts
        return np.concatenate(accepted_chunks)[:n]