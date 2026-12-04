from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from Controller.controller import SimulationOutput


class GraphicsView:
    def render(
        self,
        outputs: list[SimulationOutput],
        save_dir: str | None = None,
        show: bool = True,
    ) -> None:
        output_path = Path(save_dir) if save_dir else None
        if output_path:
            output_path.mkdir(parents=True, exist_ok=True)

        for out in outputs:
            fig, ax = plt.subplots(figsize=(8, 5))
            dist = out.distribution
            samples = out.samples
            stats = out.statistics

            if dist.name.lower() == "poisson":
                k_min = int(np.min(samples))
                k_max = int(np.max(samples))
                bins = np.arange(k_min, k_max + 2) - 0.5
                ax.hist(
                    samples,
                    bins=bins,
                    density=True,
                    alpha=0.6,
                    edgecolor="black",
                    label="Histograma empírico",
                )
                ks = np.arange(k_min, k_max + 1)
                ax.plot(ks, dist.pdf(ks), "ro-", linewidth=1.8, markersize=5, label="PMF teórica")
                ax.set_ylabel("Probabilidad")
            else:
                x_min = float(np.min(samples))
                x_max = float(np.max(samples))
                x_vals = np.linspace(x_min, x_max, 400)
                ax.hist(
                    samples,
                    bins=40,
                    density=True,
                    alpha=0.6,
                    edgecolor="black",
                    label="Histograma normalizado",
                )
                ax.plot(x_vals, dist.pdf(x_vals), "r-", linewidth=2.0, label="PDF teórica")
                ax.set_ylabel("Densidad")

            ax.axvline(
                stats.experimental_mean,
                color="blue",
                linestyle="--",
                linewidth=1.8,
                label=f"Media experimental ({stats.experimental_mean:.4f})",
            )
            ax.axvline(
                stats.theoretical_mean,
                color="green",
                linestyle=":",
                linewidth=2.2,
                label=f"Media teórica ({stats.theoretical_mean:.4f})",
            )

            ax.set_title(f"Distribución {dist.name} (N = {samples.size:,})")
            ax.set_xlabel("x")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()

            if output_path:
                filename = f"{dist.name.lower().replace(' ', '_')}.png"
                fig.savefig(output_path / filename, dpi=150)

        if show:
            plt.show()