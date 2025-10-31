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

cantidad_pepperoni = preparacion_pizzas["CANTIDAD_PEPPERONI"].dropna().astype(int)
cantidad_pepperoni = cantidad_pepperoni[cantidad_pepperoni > 0] 
print(cantidad_pepperoni)
print("Estadísticas datos:")
print("Media =", np.mean(cantidad_pepperoni), "\tVarianza =", np.var(cantidad_pepperoni))

# ======================= 
# Ajustar distribuciones discretas
# ======================= 
candidatas = {}

print("\nParámetros posibles distribuciones:")

lambda_poisson = np.mean(cantidad_pepperoni)
candidatas["poisson"] = (lambda_poisson,)
print(f"Poisson -> lambda={lambda_poisson:.4f}")

media = np.mean(cantidad_pepperoni)
var = np.var(cantidad_pepperoni)
p_binom = 1 - var/media if var < media else 0.5
n_binom = int(round(media / p_binom)) if p_binom > 0 else 1
candidatas["binom"] = (n_binom, p_binom)
print(f"Binomial -> n={n_binom}, p={p_binom:.4f}")

if var > media:
    p_nbinom = media / var
    r_nbinom = media * p_nbinom / (1 - p_nbinom)
    candidatas["nbinom"] = (r_nbinom, p_nbinom)
    print(f"Neg. Binomial -> r={r_nbinom:.4f}, p={p_nbinom:.4f}")
else:
    print("Neg. Binomial descartada (var < media)")

# ===================== 
# Test de Chi-cuadrado 
# ===================== 
def chi_cuadrado_test_discreto(data, dist_name, params, min_exp=5):
    dist = getattr(stats, dist_name)
    n = len(data)
    valores = np.arange(min(data), max(data) + 1)
    frec_obs = np.array([(data == v).sum() for v in valores])
    exp_prob = dist.pmf(valores, *params)
    frec_exp = n * exp_prob
    # Frec. esperada > 5
    f_agrup_obs, f_agrup_exp = [], []
    temp_obs, temp_exp = 0, 0
    for o, e in zip(frec_obs, frec_exp):
        temp_obs += o
        temp_exp += e
        if temp_exp >= min_exp:
            f_agrup_obs.append(temp_obs)
            f_agrup_exp.append(temp_exp)
            temp_obs, temp_exp = 0, 0
    if temp_exp > 0:
        f_agrup_obs[-1] += temp_obs
        f_agrup_exp[-1] += temp_exp
    f_agrup_obs = np.array(f_agrup_obs)
    f_agrup_exp = np.array(f_agrup_exp)
    # Valor p
    T = np.sum((f_agrup_obs - f_agrup_exp) ** 2 / f_agrup_exp)
    df = len(f_agrup_obs) - 1 - len(params)
    pval = 1 - stats.chi2.cdf(T, df)
    return T, pval, f_agrup_obs, f_agrup_exp

print("\n=== Test Chi-cuadrado ===")
for dist_name, params in candidatas.items():
    T, pval, obs, exp = chi_cuadrado_test_discreto(cantidad_pepperoni, dist_name, params)
    print(f"{dist_name}: Chi2={T:.4f}, p-value={pval:.4f}")

# ====================== 
# Graficar ajuste final 
# ====================== 
valores = np.arange(min(cantidad_pepperoni), max(cantidad_pepperoni) + 1)

# Ajuste con TODAS las distribuciones
plt.hist(cantidad_pepperoni, bins=np.arange(min(cantidad_pepperoni), max(cantidad_pepperoni)+2)-0.5,
         density=True, alpha=0.6, color="g", label="Datos")
for dist_name, params in candidatas.items():
    dist = getattr(stats, dist_name)
    pmf = dist.pmf(valores, *params)
    plt.plot(valores, pmf, marker="o", linestyle="--", label=dist_name)
plt.legend()
plt.xlabel("Cantidad de pepperoni")
plt.ylabel("Probabilidad")
plt.title("Histograma y ajustes de todas las distribuciones discretas")
plt.show()


# Histograma con distribuciones elegidas manualmente
plt.hist(cantidad_pepperoni, bins=np.arange(min(cantidad_pepperoni), max(cantidad_pepperoni)+2)-0.5,
         density=True, alpha=0.6, color="g", label="Datos")
for dist_name in ["nbinom", "poisson","binom"]:
    params = candidatas[dist_name]
    dist = getattr(stats, dist_name)
    pmf = dist.pmf(valores, *params)
    plt.plot(valores, pmf, marker="o", linestyle="--", label=dist_name)
plt.legend()
plt.xlabel("Cantidad de pepperoni")
plt.ylabel("Probabilidad")
plt.title("Histograma y ajustes de mejores 3 distribuciones")
plt.show()


# Histograma con la mejor distribución 
plt.hist(cantidad_pepperoni, bins=np.arange(min(cantidad_pepperoni), max(cantidad_pepperoni)+2)-0.5,
         density=True, alpha=0.6, color="g", label="Datos")
params = candidatas["nbinom"]
dist = getattr(stats, "nbinom")
pmf = dist.pmf(valores, *params)
plt.plot(valores, pmf, marker="o", linestyle="--", label="nbinom")
plt.legend()
plt.xlabel("Cantidad de pepperoni")
plt.ylabel("Probabilidad")
plt.title("Histograma y ajuste mejor distribución")
plt.show()
