from dataclasses import dataclass, field


@dataclass(frozen=True)
class Escenario:
    n: int = 10_000
    seed: int = 42
    distributions: dict[str, dict[str, int | float]] = field(
        default_factory=lambda: {
            "uniforme": {"limite_inferior": 0.0, "limite_superior": 10.0},
            "beta": {"alfa": 2.0, "beta": 5.0},
            "erlang": {"k": 3, "lam": 0.5},
            "triangular": {"a": 2.0, "c": 5.0, "b": 10.0},
            "exponencial": {"lam": 0.5},
            "gamma": {"k": 2.5, "lam": 0.5},
            "poisson": {"lam": 4.0},
            "johnson": {"a": 0.5, "b": 1.0},
            "normal": {"mu": 10.0, "sigma": 1.0},
        }
    )
    acceptance_distributions: tuple[str, ...] = ("triangular", "beta", "johnson")