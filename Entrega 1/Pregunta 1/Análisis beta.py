import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os


# =========== 
# Preliminar 
# =========== 
ruta = os.path.join("..", "DatosInput", "preparacion_pizzas.csv")
preparacion_pizzas = pd.read_csv(ruta)

preparacion_pizzas["HORA_INICIO_ORDEN"] = pd.to_datetime(preparacion_pizzas["HORA_INICIO_ORDEN"], format="%H:%M:%S", errors="coerce")
preparacion_pizzas["HORA_FIN_ORDEN"] = pd.to_datetime(preparacion_pizzas["HORA_FIN_ORDEN"], format="%H:%M:%S", errors="coerce")

preparacion_pizzas.dropna(subset=['HORA_FIN_ORDEN'], inplace=True) # Hay 5000 ordenes!

preparacion_pizzas["duracion_min"] = ((preparacion_pizzas["HORA_FIN_ORDEN"] - preparacion_pizzas["HORA_INICIO_ORDEN"]).dt.total_seconds()/ 60)

duraciones = preparacion_pizzas["duracion_min"].dropna()
duraciones = duraciones[duraciones > 0] 

print("Estadísticas datos:")
print("Media =", np.mean(duraciones), "\tVarianza =", np.var(duraciones))

# ======================= 
# Ajustar distribuciones 
# ======================= 
candidatas = {}

print("Parámetros posibles distribuciones:")
# Gamma
param_gamma = stats.gamma.fit(duraciones, floc=0)
candidatas["gamma"] = param_gamma
print("Gamma -> a=%.4f, loc=%.4f, scale=%.4f" % param_gamma)

# Lognormal
param_lognorm = stats.lognorm.fit(duraciones, floc=0)
candidatas["lognorm"] = param_lognorm
print("Lognormal -> s=%.4f, loc=%.4f, scale=%.4f" % param_lognorm)

# Weibull
param_weibull = stats.weibull_min.fit(duraciones, floc=0)
candidatas["weibull_min"] = param_weibull
print("Weibull -> c=%.4f, loc=%.4f, scale=%.4f" % param_weibull)


# =========================== 
# Test de Kolmogorov-Smirnov 
# =========================== 
print("\n=== Test Kolmogorov-Smirnov ===")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name)
    ks_stat, ks_pvalue = stats.kstest(duraciones, dist_name, args=params)
    print(f"{dist_name}: KS stat={ks_stat:.4f}, p-value={ks_pvalue:.4f}")

# ===================== 
# Test de Chi-cuadrado 
# ===================== 
def chi_cuadrado_test(data, dist_name, params, k=15):
    dist = getattr(stats, dist_name)
    n = len(data)

    min_data, max_data = np.min(data), np.max(data)
    bins = np.linspace(min_data, max_data, k + 1)
    
    obs, _ = np.histogram(data, bins=bins)
    cdf_values = dist.cdf(bins, *params)
    probs = np.diff(cdf_values)
    exp = n * probs             # frec. esperada

    # Verificar frec. esperada > 5
    obs_comb, exp_comb = [], []
    obs_actual, exp_actual = 0, 0
    
    for i in range(len(exp)):
        obs_actual += obs[i]
        exp_actual += exp[i]
        
        if exp_actual >= 5:
            obs_comb.append(obs_actual)
            exp_comb.append(exp_actual)
            obs_actual, exp_actual = 0, 0

    if exp_actual > 0:
        if exp_comb:
            obs_comb[-1] += obs_actual
            exp_comb[-1] += exp_actual
        else:
            return np.nan, np.nan

    # Estadístico con exp. verificados
    obs_comb, exp_comb = np.array(obs_comb), np.array(exp_comb)
    T = np.sum((obs_comb - exp_comb) ** 2 / exp_comb)
    
    num_bins_final = len(obs_comb)
    grados_libertad = num_bins_final - len(params) - 1
    

    pval = 1 - stats.chi2.cdf(T, grados_libertad)
    
    return T, pval

print("\n=== Test Chi-cuadrado ===")
for dist_name, params in candidatas.items():
    T, pval = chi_cuadrado_test(duraciones, dist_name, params)
    print(f"{dist_name}: Chi2={T:.4f}, p-value={pval:.4f}")

# ====================== 
# Graficar ajuste final 
# ====================== 
x = np.linspace(min(duraciones), max(duraciones), 200)

# Histograma con TODAS las distribuciones
plt.hist(duraciones, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name)
    pdf = dist.pdf(x, *params)
    plt.plot(x, pdf, label=dist_name)
plt.legend()
plt.xlabel("Duración (min)")
plt.ylabel("Densidad")
plt.title("Histograma y ajustes de todas las distribuciones")
plt.show()

# Histograma con la distribución seleccionada (la mejor?)
plt.hist(duraciones, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name in ["gamma"]:
    params = candidatas[dist_name]
    dist = getattr(stats, dist_name)
    pdf = dist.pdf(x, *params)
    plt.plot(x, pdf, label=dist_name)
plt.legend()
plt.xlabel("Duración (min)")
plt.ylabel("Densidad")
plt.title("Histograma y ajuste mejor distribución")
plt.show()

