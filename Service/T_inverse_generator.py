import numpy as np
from Model.distribution import Distribution
from Service.generator_strategy import GeneratorStrategy


class TInverseGenerator(GeneratorStrategy):
    def generate(self, distribution: Distribution, n: int, seed: int) -> np.ndarray:
        if n <= 0:
            raise ValueError("n debe ser mayor que 0.")
        rng = np.random.default_rng(seed)
        k = distribution.uniforms_per_sample()
        u = rng.random(n) if k == 1 else rng.random((n, k))
        u = np.clip(u, 1e-12, 1.0 - 1e-12)
        return distribution.inverse_transform(u)