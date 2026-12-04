from Controller.controller import SimulationController
from Model.Escenario.escenario import Escenario
from Service.statistics_service import StatisticsService
from Service.T_inverse_generator import TInverseGenerator
from Views.console_view import ConsoleView
from Views.graphics_view import GraphicsView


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
    graphics_view.render(outputs)


if __name__ == "__main__":
    main()