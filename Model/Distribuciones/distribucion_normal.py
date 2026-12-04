
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# ==========================================
# 1. Parámetros de la distribución normal
# ==========================================

mu = 100
sigma = 15
n = 10000
semilla = 42

rng = np.random.default_rng(semilla)

# ==========================================
# 2. Algoritmo de aceptación y rechazo
# ==========================================

muestras = []
intentos = 0

while len(muestras) < n:

    # Generar candidato mediante una distribución Laplace
    z = rng.laplace(0, 1)

    # Generar número aleatorio uniforme
    u = rng.random()

    intentos += 1

    # Condición de aceptación
    if u <= np.exp(-0.5 * (abs(z) - 1)**2):

        # Transformar a la distribución normal deseada
        x = mu + sigma * z
        muestras.append(x)

muestras = np.array(muestras)

# ==========================================
# 3. Medidas estadísticas experimentales
# ==========================================

media_exp = np.mean(muestras)
varianza_exp = np.var(muestras, ddof=1)
desviacion_exp = np.std(muestras, ddof=1)

# ==========================================
# 4. Medidas estadísticas teóricas
# ==========================================

media_teo = mu
varianza_teo = sigma**2
desviacion_teo = sigma

# ==========================================
# 5. Tabla comparativa de resultados
# ==========================================

tabla = pd.DataFrame({
    "Medida": [
        "Media",
        "Varianza",
        "Desviación estándar"
    ],
    "Teórico": [
        media_teo,
        varianza_teo,
        desviacion_teo
    ],
    "Experimental": [
        media_exp,
        varianza_exp,
        desviacion_exp
    ]
})

tabla["Error absoluto"] = abs(
    tabla["Teórico"] - tabla["Experimental"]
)

print("\nDISTRIBUCIÓN NORMAL")
print(tabla.to_string(index=False))

# Guardar resultados en CSV
tabla.to_csv("resultados_normal.csv", index=False)

# ==========================================
# 6. Tasa de aceptación
# ==========================================

tasa_aceptacion = (n / intentos) * 100

eficiencia_teorica = np.sqrt(
    np.pi / (2 * np.e)
) * 100

print("\nALGORITMO DE ACEPTACIÓN Y RECHAZO")
print(f"Total de intentos: {intentos}")
print(f"Muestras aceptadas: {n}")
print(f"Muestras rechazadas: {intentos - n}")
print(f"Tasa de aceptación: {tasa_aceptacion:.2f}%")
print(f"Eficiencia teórica: {eficiencia_teorica:.2f}%")
print(f"Diferencia respecto al 50%: "
      f"{tasa_aceptacion - 50:.2f} puntos porcentuales")

# ==========================================
# 7. Representación gráfica
# ==========================================

x = np.linspace(
    min(muestras.min(), mu - 4 * sigma),
    max(muestras.max(), mu + 4 * sigma),
    500
)

densidad = norm.pdf(x, loc=mu, scale=sigma)

plt.figure(figsize=(10, 6))

# Histograma normalizado
plt.hist(
    muestras,
    bins=40,
    density=True,
    alpha=0.6,
    color="skyblue",
    edgecolor="white",
    label="Muestras generadas"
)

# Curva de densidad teórica
plt.plot(
    x,
    densidad,
    color="black",
    linewidth=2,
    label="Densidad teórica"
)

# Media experimental
plt.axvline(
    media_exp,
    color="red",
    linestyle="--",
    label=f"Media experimental: {media_exp:.2f}"
)

# Media teórica
plt.axvline(
    media_teo,
    color="green",
    linestyle=":",
    linewidth=2,
    label=f"Media teórica: {media_teo}"
)

plt.title("Distribución Normal - Aceptación y Rechazo")
plt.xlabel("Tiempo de respuesta (ms)")
plt.ylabel("Densidad de probabilidad")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

# Guardar gráfico para el informe
plt.savefig("distribucion_normal.png", dpi=300)

plt.show()
