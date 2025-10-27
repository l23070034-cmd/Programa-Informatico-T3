import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


# MÉTODOS DE GENERACIÓN DE VARIABLES

# --- MÉTODO DE LA TRANSFORMADA INVERSA (para Exponencial) ---
def exponencial_inversa(lmbda, n):
    """Genera variables exponenciales usando la transformada inversa."""
    u = np.random.rand(n)
    x = -np.log(1 - u) / lmbda
    return x


# --- MÉTODO DE CONVOLUCIÓN (para Normal) ---
def normal_convolucion(mu, sigma, n):
    """Aproxima una Normal(mu, sigma) usando el Teorema del Límite Central."""
    # Suma de 12 uniformes(0,1) - 6 ≈ N(0,1)
    z = np.sum(np.random.rand(n, 12), axis=1) - 6
    x = mu + sigma * z
    return x


# VISUALIZACIÓN

def graficar_histograma(x, distribucion, params, bins=30):
    """Muestra histograma y densidad teórica."""
    plt.figure(figsize=(8, 5))
    plt.hist(x, bins=bins, density=True, alpha=0.6, color='skyblue', edgecolor='black')

    # Crear rango de valores para la curva teórica
    t = np.linspace(min(x), max(x), 200)

    if distribucion == "exponencial":
        lmbda = params[0]
        plt.plot(t, stats.expon.pdf(t, scale=1/lmbda), 'r', lw=2, label='Teórica Exponencial')

    elif distribucion == "normal":
        mu, sigma = params
        plt.plot(t, stats.norm.pdf(t, mu, sigma), 'r', lw=2, label='Teórica Normal')

    elif distribucion == "poisson":
        lmbda = params[0]
        valores = np.arange(0, np.max(x)+1)
        plt.bar(valores, stats.poisson.pmf(valores, lmbda), alpha=0.4, color='red', label='Teórica Poisson')

    elif distribucion == "binomial":
        n_bin, p = params
        valores = np.arange(0, n_bin+1)
        plt.bar(valores, stats.binom.pmf(valores, n_bin, p), alpha=0.4, color='red', label='Teórica Binomial')

    plt.title(f"Distribución {distribucion.capitalize()}")
    plt.xlabel("x")
    plt.ylabel("Densidad / Frecuencia")
    plt.legend()
    plt.grid(True)
    plt.show()

# PRUEBAS ESTADÍSTICAS

def prueba_chi2(x, distribucion, params):
    """Aplica prueba Chi-cuadrado para variables discretas."""
    vals, freqs = np.unique(x, return_counts=True)
    n = len(x)

    if distribucion == "poisson":
        lmbda = params[0]
        esperadas = stats.poisson.pmf(vals, lmbda) * n
    elif distribucion == "binomial":
        n_bin, p = params
        esperadas = stats.binom.pmf(vals, n_bin, p) * n
    else:
        esperadas = np.zeros_like(freqs)

    chi2 = np.sum((freqs - esperadas)**2 / esperadas)
    pval = 1 - stats.chi2.cdf(chi2, len(vals)-1)
    return chi2, pval


def prueba_ks(x, distribucion, params):
    """Aplica prueba Kolmogorov–Smirnov para variables continuas."""
    if distribucion == "exponencial":
        D, pval = stats.kstest(x, 'expon', args=(0, 1/params[0]))
    elif distribucion == "normal":
        D, pval = stats.kstest(x, 'norm', args=params)
    else:
        D, pval = np.nan, np.nan
    return D, pval


# MENÚ PRINCIPAL

def main():
    print("=== GENERADOR DE VARIABLES ALEATORIAS ===")
    print("1. Binomial (discreta)")
    print("2. Poisson (discreta)")
    print("3. Exponencial (continua, método inversa)")
    print("4. Normal (continua, método convolución)")
    opcion = int(input("Selecciona una opción (1-4): "))
    n = int(input("Número de muestras a generar: "))

    if opcion == 1:
        # Binomial
        n_bin = int(input("Número de ensayos (n): "))
        p = float(input("Probabilidad de éxito (p): "))
        x = np.random.binomial(n_bin, p, n)
        chi2, pval = prueba_chi2(x, "binomial", [n_bin, p])
        print(f"Chi-cuadrado = {chi2:.3f}, p-valor = {pval:.3f}")
        graficar_histograma(x, "binomial", [n_bin, p])

    elif opcion == 2:
        # Poisson
        lmbda = float(input("Lambda (λ): "))
        x = np.random.poisson(lmbda, n)
        chi2, pval = prueba_chi2(x, "poisson", [lmbda])
        print(f"Chi-cuadrado = {chi2:.3f}, p-valor = {pval:.3f}")
        graficar_histograma(x, "poisson", [lmbda])

    elif opcion == 3:
        # Exponencial (método transformada inversa)
        lmbda = float(input("Lambda (λ): "))
        x = exponencial_inversa(lmbda, n)
        D, pval = prueba_ks(x, "exponencial", [lmbda])
        print(f"KS = {D:.3f}, p-valor = {pval:.3f}")
        graficar_histograma(x, "exponencial", [lmbda])

    elif opcion == 4:
        # Normal (método convolución)
        mu = float(input("Media (μ): "))
        sigma = float(input("Desviación estándar (σ): "))
        x = normal_convolucion(mu, sigma, n)
        D, pval = prueba_ks(x, "normal", [mu, sigma])
        print(f"KS = {D:.3f}, p-valor = {pval:.3f}")
        graficar_histograma(x, "normal", [mu, sigma])

    else:
        print("Opción no válida.")



if __name__ == "__main__":
    main()