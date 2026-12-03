from abc import ABC, abstractmethod
import math
import numpy as np


class Distribution(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def uniforms_per_sample(self) -> int:
        return 1

    @abstractmethod
    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def pdf(self, x: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def theoretical_mean(self) -> float:
        pass

    @abstractmethod
    def theoretical_variance(self) -> float:
        pass

    def theoretical_std(self) -> float:
        # sigma = sqrt(Var(X))
        return math.sqrt(self.theoretical_variance())