import numpy as np
from Model.distribution import Distribution


class TriangularDistribution(Distribution):
    def __init__(self, a: float, c: float, b: float) -> None:
        if not (a < c < b):
            raise ValueError("Debe cumplirse a < c < b.")
        self.a = float(a)
        self.c = float(c)
        self.b = float(b)

    @property
    def name(self) -> str:
        return "Triangular"

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        # F(c) = (c - a)/(b - a); X = a + sqrt(U(b - a)(c - a)) si U < F(c), sino b - sqrt((1 - U)(b - a)(b - c))
        fc = (self.c - self.a) / (self.b - self.a)
        left = self.a + np.sqrt(u_arr * (self.b - self.a) * (self.c - self.a))
        right = self.b - np.sqrt((1.0 - u_arr) * (self.b - self.a) * (self.b - self.c))
        return np.where(u_arr < fc, left, right)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        # f(x) = 2(x - a)/((b - a)(c - a)) en [a, c]; 2(b - x)/((b - a)(b - c)) en (c, b]
        left = 2.0 * (x_arr - self.a) / ((self.b - self.a) * (self.c - self.a))
        right = 2.0 * (self.b - x_arr) / ((self.b - self.a) * (self.b - self.c))
        return np.where(
            (x_arr >= self.a) & (x_arr <= self.c),
            left,
            np.where((x_arr > self.c) & (x_arr <= self.b), right, 0.0),
        )

    def theoretical_mean(self) -> float:
        # E[X] = (a + b + c) / 3
        return (self.a + self.b + self.c) / 3.0

    def theoretical_variance(self) -> float:
        # Var(X) = (a^2 + b^2 + c^2 - ab - ac - bc) / 18
        return (
            self.a ** 2
            + self.b ** 2
            + self.c ** 2
            - self.a * self.b
            - self.a * self.c
            - self.b * self.c
        ) / 18.0