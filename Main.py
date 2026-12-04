from Controller.controller import SimulationController
from Model.Escenario.escenario import Escenario
from Service.statistics_service import StatisticsService
from Service.T_inverse_generator import TInverseGenerator
from Views.console_view import ConsoleView
from Views.graphics_view import GraphicsView
import numpy as np
from scipy import stats

# Usa los mismos valores que en tu simulación para que sea reproducible
N = 10000
SEMILLA = 42   # <-- cámbiala por la semilla que ya usas en tu proyecto


def aceptacion_rechazo(pdf, a, b, fmax, n, rng):
    """Aceptación-rechazo con propuesta uniforme U(a, b)."""
    muestras, intentos = [], 0
    while len(muestras) < n:
        x = rng.uniform(a, b)
        u = rng.uniform(0, fmax)
        intentos += 1
        if u <= pdf(x):
            muestras.append(x)
    return np.array(muestras), n / intentos


def tasas_aceptacion() -> None:
    rng = np.random.default_rng(SEMILLA)
    casos = {
        "Triangular": (stats.triang(c=(5 - 2) / (10 - 2), loc=2, scale=8), 2, 10),
        "Beta":       (stats.beta(2, 5), 0, 1),
        "Johnson SB": (stats.johnsonsb(0.5, 1, loc=0, scale=1), 0, 1),
    }

    print("\n=== TASAS DE ACEPTACIÓN ===")
    for nombre, (d, a, b) in casos.items():
        xs = np.linspace(a + 1e-9, b - 1e-9, 200001)
        fmax = d.pdf(xs).max()
        muestras, tasa = aceptacion_rechazo(d.pdf, a, b, fmax, N, rng)
        efic_teo = 1 / (fmax * (b - a))
        print(f"{nombre}: eficiencia teórica {efic_teo * 100:.2f} % | "
              f"experimental {tasa * 100:.2f} %")


def main() -> None:
    escenario = Escenario()
    generator = TInverseGenerator()
    statistics_service = StatisticsService()

    controller = SimulationController(
        escenario=escenario,
        generator=generator,
        statistics_service=statistics_service,
    )
    outputs = controller.run()

    console_view = ConsoleView()
    graphics_view = GraphicsView()

    console_view.render(outputs)
    tasas_aceptacion()          # se imprime junto a la tabla, antes de abrir los gráficos
    graphics_view.render(outputs)


if __name__ == "__main__":
    main()
