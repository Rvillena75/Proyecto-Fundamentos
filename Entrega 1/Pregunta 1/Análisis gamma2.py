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

preparacion_pizzas["HORA_INICIO_QUESO"] = pd.to_datetime(preparacion_pizzas["HORA_INICIO_QUESO"], format="%H:%M:%S", errors="coerce")
preparacion_pizzas["HORA_FIN_QUESO"] = pd.to_datetime(preparacion_pizzas["HORA_FIN_QUESO"], format="%H:%M:%S", errors="coerce")

preparacion_pizzas.dropna(subset=['HORA_FIN_QUESO'], inplace=True) 

preparacion_pizzas["tpo_queso"] = ((preparacion_pizzas["HORA_FIN_QUESO"] - preparacion_pizzas["HORA_INICIO_QUESO"]).dt.total_seconds()/ 60)

tpo_queso = preparacion_pizzas["tpo_queso"].dropna()
tpo_queso = tpo_queso[tpo_queso > 0] 
print(tpo_queso)
print("Estadísticas datos:")
print("Media =", np.mean(tpo_queso), "\tVarianza =", np.var(tpo_queso))

# ======================= 
# Ajustar distribuciones 
# ======================= 
candidatas = {}

print("Parámetros posibles distribuciones:")

# Gamma
param_gamma = stats.gamma.fit(tpo_queso, floc=0)
candidatas["gamma"] = param_gamma
print("Gamma -> a=%.4f, loc=%.4f, scale=%.4f" % param_gamma)

# Lognormal
param_lognorm = stats.lognorm.fit(tpo_queso, floc=0)
candidatas["lognorm"] = param_lognorm
print("Lognormal -> s=%.4f, loc=%.4f, scale=%.4f" % param_lognorm)

# Weibull
param_weibull = stats.weibull_min.fit(tpo_queso, floc=0)
candidatas["weibull_min"] = param_weibull
print("Weibull -> c=%.4f, loc=%.4f, scale=%.4f" % param_weibull)

# Beta (requiere datos normalizados en [0,1])
eps = 1e-6
scaled = (tpo_queso - min(tpo_queso)) / (max(tpo_queso) - min(tpo_queso))
scaled = scaled.clip(eps, 1 - eps)
param_beta = stats.beta.fit(scaled, floc=0, fscale=1)
candidatas["beta"] = param_beta
print("Beta -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % param_beta)

# Johnson SU
param_johnsonsu = stats.johnsonsu.fit(tpo_queso)
candidatas["johnsonsu"] = param_johnsonsu
print("JohnsonSU -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % param_johnsonsu)

# Johnson SB
param_johnsonsb = stats.johnsonsb.fit(scaled, floc=0, fscale=1)
candidatas["johnsonsb"] = param_johnsonsb
print("JohnsonSB -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % param_johnsonsb)


# =========================== 
# Test de Kolmogorov-Smirnov 
# =========================== 
print("\n=== Test Kolmogorov-Smirnov ===")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name)
    data = scaled if dist_name in ["beta", "johnsonsb"] else tpo_queso
    ks_stat, ks_pvalue = stats.kstest(data, dist_name, args=params)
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
    data = scaled if dist_name in ["beta", "johnsonsb"] else tpo_queso
    T, pval = chi_cuadrado_test(data, dist_name, params)
    print(f"{dist_name}: Chi2={T:.4f}, p-value={pval:.4f}")

# ====================== 
# Graficar ajuste final 
# ====================== 
x = np.linspace(min(tpo_queso), max(tpo_queso), 200)

# Histograma con TODAS las distribuciones
plt.hist(tpo_queso, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name)
    pdf = dist.pdf(x, *params)
    plt.plot(x, pdf, label=dist_name)
plt.legend()
plt.xlabel("Duración (min)")
plt.ylabel("Densidad")
plt.title("Histograma y ajustes de todas las distribuciones")
plt.show()


# Histograma con distribuciones elegidas manualmente!!!!
plt.hist(tpo_queso, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name in ["johnsonsu","lognorm", "gamma"]:
    params = candidatas[dist_name]
    dist = getattr(stats, dist_name)
    pdf = dist.pdf(x, *params)
    plt.plot(x, pdf, label=dist_name)
plt.legend()
plt.xlabel("Duración (min)")
plt.ylabel("Densidad")
plt.title("Histograma y ajustes de 3 distribuciones seleccionadas")
plt.show()

# Histograma con la distribución seleccionada (la mejor?)
plt.hist(tpo_queso, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name in ["johnsonsu"]:
    params = candidatas[dist_name]
    dist = getattr(stats, dist_name)
    pdf = dist.pdf(x, *params)
    plt.plot(x, pdf, label=dist_name)
plt.legend()
plt.xlabel("Duración (min)")
plt.ylabel("Densidad")
plt.title("Histograma y ajuste mejor distribución")
plt.show()

