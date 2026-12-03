from abc import ABC, abstractmethod
import numpy as np
from Model.distribution import Distribution


class GeneratorStrategy(ABC):
    @abstractmethod
    def generate(self, distribution: Distribution, n: int, seed: int) -> np.ndarray:
        pass