from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy import stats

from parte1_simpy import EstadisticasReplica, SimuladorPizzeria, TipoCliente

COLUMNAS: Dict[str, str] = {
    "pedidos": "Pedidos Ingresados",
    "prop_llamadas_perdidas": "Proporcion Llamadas Perdidas",
    "prop_tardios_total": "Proporcion Pedidos Tard\u00edos",
    "prop_tardios_normal": "Proporcion Tard\u00edos Normal",
    "prop_tardios_premium": "Proporcion Tard\u00edos Premium",
    "tiempo_promedio_total": "Tiempo Medio para Procesar un Pedido (min)",
    "tiempo_promedio_normal": "Tiempo Medio para Procesar un Pedido Normal (min)",
    "tiempo_promedio_premium": "Tiempo Medio para Procesar un Pedido Premium (min)",
    "utilidad": "Utilidad",
}


@dataclass
class DatosMetrica:
    nombre: str
    observados: List[float]
    simulados: List[float]


def cargar_datos_observados(ruta: Path) -> Dict[str, List[float]]:
    metricas: Dict[str, List[float]] = {clave: [] for clave in COLUMNAS}
    with ruta.open("r", encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        for fila in lector:
            for clave, columna in COLUMNAS.items():
                valor = float(fila[columna])
                metricas[clave].append(valor)
    return metricas


def _metricas_desde_estadistica(est: EstadisticasReplica) -> Dict[str, float]:
    pedidos_por_tipo = est.pedidos_por_tipo
    procesados_por_tipo = est.pedidos_procesados_por_tipo
    tardios_por_tipo = est.pedidos_tardios_por_tipo
    tiempo_por_tipo = est.tiempo_total_procesamiento_por_tipo

    total_pedidos = sum(pedidos_por_tipo.values())
    total_procesados = sum(procesados_por_tipo.values())
    total_tardios = sum(tardios_por_tipo.values())
    tiempo_total = sum(tiempo_por_tipo.values())

    promedio_total = tiempo_total / total_procesados if total_procesados else 0.0
    promedio_normal = est.tiempo_promedio_procesamiento(TipoCliente.NORMAL)
    promedio_premium = est.tiempo_promedio_procesamiento(TipoCliente.PREMIUM)

    prop_tardios_total = total_tardios / total_procesados if total_procesados else 0.0
    prop_tardios_normal = (
        tardios_por_tipo[TipoCliente.NORMAL] / procesados_por_tipo[TipoCliente.NORMAL]
        if procesados_por_tipo[TipoCliente.NORMAL]
        else 0.0
    )
    prop_tardios_premium = (
        tardios_por_tipo[TipoCliente.PREMIUM] / procesados_por_tipo[TipoCliente.PREMIUM]
        if procesados_por_tipo[TipoCliente.PREMIUM]
        else 0.0
    )

    return {
        "pedidos": float(total_pedidos),
        "prop_llamadas_perdidas": est.proporcion_llamadas_perdidas(),
        "prop_tardios_total": prop_tardios_total,
        "prop_tardios_normal": prop_tardios_normal,
        "prop_tardios_premium": prop_tardios_premium,
        "tiempo_promedio_total": promedio_total,
        "tiempo_promedio_normal": promedio_normal,
        "tiempo_promedio_premium": promedio_premium,
        "utilidad": est.utilidad(),
    }


def simular_metricas(
    replicas: int,
    semilla_base: int,
) -> Dict[str, List[float]]:
    resultados: Dict[str, List[float]] = {clave: [] for clave in COLUMNAS}
    for indice in range(replicas):
        simulador = SimuladorPizzeria()
        estadistica = simulador.simular(semilla=semilla_base + indice, generar_log=False)
        metricas_simuladas = _metricas_desde_estadistica(estadistica)
        for clave, valor in metricas_simuladas.items():
            resultados[clave].append(valor)
    return resultados


def mann_whitney(simulados: List[float], observados: List[float]) -> Tuple[float, float]:
    estadistico, pvalue = stats.mannwhitneyu(simulados, observados, alternative="two-sided")
    return float(estadistico), float(pvalue)


def intervalo_diferencia_medias(
    simulados: List[float],
    observados: List[float],
    alpha: float,
) -> Tuple[float, float, float]:
    array_sim = np.asarray(simulados, dtype=float)
    array_obs = np.asarray(observados, dtype=float)

    media_diff = float(array_sim.mean() - array_obs.mean())
    var_sim = float(array_sim.var(ddof=1))
    var_obs = float(array_obs.var(ddof=1))

    n_sim = len(array_sim)
    n_obs = len(array_obs)
    error = np.sqrt(var_sim / n_sim + var_obs / n_obs)
    z = stats.norm.ppf(1 - alpha / 2)

    margen = float(z * error)
    return media_diff, media_diff - margen, media_diff + margen


def preparar_muestras(
    datos_observados: Dict[str, List[float]],
    datos_simulados: Dict[str, List[float]],
) -> Iterable[DatosMetrica]:
    for clave in COLUMNAS:
        yield DatosMetrica(
            nombre=COLUMNAS[clave],
            observados=datos_observados[clave],
            simulados=datos_simulados[clave],
        )


def ejecutar_validacion(
    ruta_csv: Path,
    replicas: int,
    semilla_base: int,
    alpha: float = 0.05,
) -> None:
    observados = cargar_datos_observados(ruta_csv)
    simulados = simular_metricas(replicas=replicas, semilla_base=semilla_base)

    print("=== Validación del modelo ===")
    print(f"Muestras observadas: {len(next(iter(observados.values())))}")
    print(f"Réplicas simuladas: {replicas}")
    print(f"Nivel de significancia: {alpha:.2f}")
    print()

    for muestra in preparar_muestras(observados, simulados):
        w, pvalue = mann_whitney(muestra.simulados, muestra.observados)
        diff, limite_inf, limite_sup = intervalo_diferencia_medias(
            muestra.simulados,
            muestra.observados,
            alpha,
        )
        print(f"--- Métrica: {muestra.nombre} ---")
        print(f"Mann-Whitney U = {w:.3f}, p-value = {pvalue:.4f}")
        print(
            "IC diferencia medias (sim - obs): "
            f"[{limite_inf:.4f}, {limite_sup:.4f}] "
            f"-> Incluye 0?: {limite_inf <= 0.0 <= limite_sup}"
        )
        print()


if __name__ == "__main__":
    RUTA_DATOS = Path(__file__).parent / "validar_pizzeria.csv"
    ejecutar_validacion(
        ruta_csv=RUTA_DATOS,
        replicas=100,
        semilla_base=4242,
        alpha=0.05,
    )