from Controller.controller import SimulationOutput
from Service.acceptance_rejection import AcceptanceRateResult


class ConsoleView:
    def render(self, outputs: list[SimulationOutput]) -> None:
        columns = [
            ("Distribución", 13),
            ("Media teo.", 10),
            ("Media exp.", 10),
            ("Var. teo.", 10),
            ("Var. exp.", 10),
            ("Desv. teo.", 10),
            ("Desv. exp.", 10),
            ("Err. med.", 9),
            ("Err. var.", 9),
        ]

        border = "+" + "+".join("-" * (w + 2) for _, w in columns) + "+"
        header = "|" + "|".join(f" {title:^{w}} " for title, w in columns) + "|"

        print("\n=== TABLA COMPARATIVA DE DISTRIBUCIONES ===")
        print(border)
        print(header)
        print(border)

        for out in outputs:
            s = out.statistics
            row = (
                f"| {s.distribution_name:<13} "
                f"| {s.theoretical_mean:>10.4f} "
                f"| {s.experimental_mean:>10.4f} "
                f"| {s.theoretical_variance:>10.4f} "
                f"| {s.experimental_variance:>10.4f} "
                f"| {s.theoretical_std:>10.4f} "
                f"| {s.experimental_std:>10.4f} "
                f"| {s.mean_error_pct:>8.2f}% "
                f"| {s.variance_error_pct:>8.2f}% |"
            )
            print(row)

        print(border)

    def render_acceptance_rates(self, results: list[AcceptanceRateResult]) -> None:
        print("\n=== TASAS DE ACEPTACIÓN ===")
        for res in results:
            print(
                f"{res.distribution_name}: eficiencia teórica {res.theoretical_efficiency_pct:.2f} % | "
                f"experimental {res.experimental_efficiency_pct:.2f} %"
            )