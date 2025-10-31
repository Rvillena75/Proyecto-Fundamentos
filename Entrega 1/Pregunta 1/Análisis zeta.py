import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os


# =========== 
# Preliminar 
# =========== 
ruta = os.path.join("..", "DatosInput", "despachos.csv")
despachos = pd.read_csv(ruta)

despachos["TIEMPO_SALIDA"] = pd.to_datetime(despachos["TIEMPO_SALIDA"], format="%H:%M:%S", errors="coerce")
despachos["TIEMPO_ENTREGA_CLIENTE"] = pd.to_datetime(despachos["TIEMPO_ENTREGA_CLIENTE"], format="%H:%M:%S", errors="coerce")
despachos["TIEMPO_VUELTA_LOCAL"] = pd.to_datetime(despachos["TIEMPO_VUELTA_LOCAL"], format="%H:%M:%S", errors="coerce")


despachos.dropna(subset=['TIEMPO_ENTREGA_CLIENTE'], inplace=True) 

despachos["tpo_entrega"] = ((despachos["TIEMPO_ENTREGA_CLIENTE"] - despachos["TIEMPO_SALIDA"]).dt.total_seconds()/ 60)
despachos["tpo_vuelta"] = ((despachos["TIEMPO_VUELTA_LOCAL"] - despachos["TIEMPO_ENTREGA_CLIENTE"]).dt.total_seconds()/ 60)


tpo_entrega_vuelta = pd.concat([despachos["tpo_entrega"].dropna(), despachos["tpo_vuelta"].dropna()])
tpo_entrega_vuelta = tpo_entrega_vuelta[tpo_entrega_vuelta > 0] 
print(tpo_entrega_vuelta)
print("Estadísticas datos:")
print("Media =", np.mean(tpo_entrega_vuelta), "\tVarianza =", np.var(tpo_entrega_vuelta))

# ======================= 
# Ajustar distribuciones 
# ======================= 
candidatas = {}

print("Parámetros posibles distribuciones:")

# Gamma
param_gamma = stats.gamma.fit(tpo_entrega_vuelta, floc=0)
candidatas["gamma"] = param_gamma
print("Gamma -> a=%.4f, loc=%.4f, scale=%.4f" % param_gamma)

# Lognormal
param_lognorm = stats.lognorm.fit(tpo_entrega_vuelta, floc=0)
candidatas["lognorm"] = param_lognorm
print("Lognormal -> s=%.4f, loc=%.4f, scale=%.4f" % param_lognorm)

# Weibull
param_weibull = stats.weibull_min.fit(tpo_entrega_vuelta, floc=0)
candidatas["weibull_min"] = param_weibull
print("Weibull -> c=%.4f, loc=%.4f, scale=%.4f" % param_weibull)

# Triangular
param_tri = stats.triang.fit(tpo_entrega_vuelta)
candidatas["triang"] = param_tri
print("Triangular -> c=%.4f, loc=%.4f, scale=%.4f" % param_tri)

# Johnson SU
param_johnsonsu = stats.johnsonsu.fit(tpo_entrega_vuelta)
candidatas["johnsonsu"] = param_johnsonsu
print("JohnsonSU -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % param_johnsonsu)

# Johnson SB
param_johnson = stats.johnsonsb.fit(tpo_entrega_vuelta)
candidatas["johnsonsb"] = param_johnson
print("Johnson SB -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % param_johnson)

# Beta (reescalar datos al rango [0,1])
eps = 1e-6
scaled = (tpo_entrega_vuelta - min(tpo_entrega_vuelta)) / (max(tpo_entrega_vuelta) - min(tpo_entrega_vuelta))
scaled = scaled.clip(eps, 1 - eps)
param_beta = stats.beta.fit(scaled, floc=0, fscale=1)
candidatas["beta"] = (param_beta[0], param_beta[1], tpo_entrega_vuelta.min(), tpo_entrega_vuelta.max() - tpo_entrega_vuelta.min())
print("Beta -> a=%.4f, b=%.4f, loc=%.4f, scale=%.4f" % candidatas["beta"])

# =========================== 
# Test de Kolmogorov-Smirnov 
# =========================== 
print("\n=== Test Kolmogorov-Smirnov ===")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name, None)
    if dist_name == "beta":
        ks_stat, ks_pvalue = stats.kstest(scaled, "beta", args=param_beta)
    else:
        ks_stat, ks_pvalue = stats.kstest(tpo_entrega_vuelta, dist_name, args=params)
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
    T, pval = chi_cuadrado_test(tpo_entrega_vuelta, dist_name, params)
    print(f"{dist_name}: Chi2={T:.4f}, p-value={pval:.4f}")

# ====================== 
# Graficar ajuste final 
# ====================== 
x = np.linspace(min(tpo_entrega_vuelta), max(tpo_entrega_vuelta), 200)

# Histograma con TODAS las distribuciones
plt.hist(tpo_entrega_vuelta, bins=30, density=True, alpha=0.6, color="g", label="Datos")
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
plt.hist(tpo_entrega_vuelta, bins=30, density=True, alpha=0.6, color="g", label="Datos")
for dist_name in ["gamma","johnsonsu", "johnsonsb"]:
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
plt.hist(tpo_entrega_vuelta, bins=30, density=True, alpha=0.6, color="g", label="Datos")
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