from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy import stats

from parte1_simpy import (
    EstadisticasReplica,
    RegistroPedido,
    SimuladorPizzeria,
    TipoCliente,
)

ALPHA = 0.05
REPLICAS_ANALISIS = 100
SEED_BASE = 10000
TIPOS_DIA = ("semana", "fin")
OBJETIVO_ERROR_RELATIVO = 0.10
DEBUG_SIMPY = (
    os.getenv("SIMPY_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
)


@dataclass
class ReplicaDetalle:
    estadisticas: EstadisticasReplica
    historial: List[RegistroPedido]


def correr_replica(semilla: int) -> ReplicaDetalle:
    simulador = SimuladorPizzeria()
    estadisticas = simulador.simular(
        semilla=semilla,
        generar_log=False,
        debug=DEBUG_SIMPY,
    )
    historial = simulador.obtener_historial_pedidos()
    return ReplicaDetalle(estadisticas=estadisticas, historial=historial)


def simular_replicas_detalladas(replicas: int, semilla_base: int) -> List[ReplicaDetalle]:
    resultados: List[ReplicaDetalle] = []
    for indice in range(replicas):
        semilla = semilla_base + indice
        if DEBUG_SIMPY:
            print(
                "[DEBUG Réplicas] Iniciando réplica {actual}/{total} "
                "(semilla={semilla})".format(
                    actual=indice + 1,
                    total=replicas,
                    semilla=semilla,
                )
            )
        resultados.append(correr_replica(semilla))
    if DEBUG_SIMPY:
        print(
            "[DEBUG Réplicas] Réplicas completadas: {total}".format(
                total=len(resultados)
            )
        )
    return resultados


def intervalo_confianza(valores: Iterable[float], alpha: float = ALPHA) -> Tuple[float, float, float, float, int]:
    datos = [float(v) for v in valores if v is not None]
    n = len(datos)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    media = float(np.mean(datos))
    if n == 1:
        return media, media, media, 0.0, 1
    s = float(np.std(datos, ddof=1))
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    margen = float(t * s / math.sqrt(n))
    return media, media - margen, media + margen, margen, n


def calcular_proporciones_llamadas_perdidas(replicas: List[ReplicaDetalle]) -> Dict[TipoCliente, List[float]]:
    resultados = {tipo: [] for tipo in TipoCliente}
    for replica in replicas:
        est = replica.estadisticas
        for tipo in TipoCliente:
            perdidas = est.llamadas_perdidas_por_tipo[tipo]
            total_tipo = est.pedidos_por_tipo[tipo] + perdidas
            if total_tipo > 0:
                resultados[tipo].append(perdidas / total_tipo)
    return resultados


def _filtrar_historial(
    historial: List[RegistroPedido],
    tipo_cliente: TipoCliente,
    tipo_dia: str,
) -> List[RegistroPedido]:
    return [
        registro
        for registro in historial
        if registro.tipo_cliente is tipo_cliente and registro.tipo_dia == tipo_dia
    ]


def calcular_proporciones_tardios(
    replicas: List[ReplicaDetalle],
) -> Dict[Tuple[TipoCliente, str], List[float]]:
    resultados: Dict[Tuple[TipoCliente, str], List[float]] = {}
    for tipo in TipoCliente:
        for dia in TIPOS_DIA:
            resultados[(tipo, dia)] = []
    for replica in replicas:
        historial = replica.historial
        for tipo in TipoCliente:
            for dia in TIPOS_DIA:
                pedidos = _filtrar_historial(historial, tipo, dia)
                if pedidos:
                    tardios = sum(1 for reg in pedidos if reg.tardio)
                    resultados[(tipo, dia)].append(tardios / len(pedidos))
    return resultados


def calcular_cuantiles_duracion(
    replicas: List[ReplicaDetalle],
    quantil: float,
) -> Dict[Tuple[TipoCliente, str], List[float]]:
    resultados: Dict[Tuple[TipoCliente, str], List[float]] = {}
    for tipo in TipoCliente:
        for dia in TIPOS_DIA:
            resultados[(tipo, dia)] = []
    for replica in replicas:
        historial = replica.historial
        for tipo in TipoCliente:
            for dia in TIPOS_DIA:
                duraciones = [
                    reg.duracion
                    for reg in historial
                    if reg.tipo_cliente is tipo and reg.tipo_dia == dia
                ]
                if duraciones:
                    resultados[(tipo, dia)].append(float(np.quantile(duraciones, quantil)))
    return resultados


def imprimir_resumen_metricas(
    titulo: str,
    valores: Dict,
    formato: str = "{:.4f}",
) -> None:
    print(titulo)
    for clave, lista in valores.items():
        media, inferior, superior, margen, n = intervalo_confianza(lista)
        if isinstance(clave, tuple):
            etiqueta = f"{clave[0].value}-{clave[1]}"
        else:
            etiqueta = getattr(clave, "value", str(clave))
        if n == 0:
            print(f"  {etiqueta}: sin datos suficientes.")
            continue
        print(
            f"  {etiqueta}: n={n}, est={formato.format(media)}, "
            f"IC95=[{formato.format(inferior)}, {formato.format(superior)}]"
        )
    print()


def obtener_utilidades(replicas: List[ReplicaDetalle]) -> List[float]:
    return [rep.estadisticas.utilidad() for rep in replicas]


def asegurar_error_relativo_utilidad(
    replicas: List[ReplicaDetalle],
    semilla_base: int,
    alpha: float = ALPHA,
    objetivo: float = OBJETIVO_ERROR_RELATIVO,
) -> Tuple[List[ReplicaDetalle], int, float, float, float, float]:
    utilidades = obtener_utilidades(replicas)
    if len(utilidades) < 2:
        replicas.extend(simular_replicas_detalladas(2, semilla_base + len(replicas)))
        utilidades = obtener_utilidades(replicas)

    iteraciones = 0
    while True:
        iteraciones += 1
        media, inferior, superior, margen, n = intervalo_confianza(utilidades, alpha)
        if n <= 1 or media == 0:
            objetivo_relativo = float("inf")
        else:
            objetivo_relativo = margen / abs(media)

        if n > 1 and media != 0:
            s = float(np.std(utilidades, ddof=1))
            z = stats.norm.ppf(1 - alpha / 2)
            n_star = math.ceil((z * s / (objetivo * abs(media))) ** 2)
        else:
            n_star = n + 1

        if DEBUG_SIMPY:
            objetivo_texto = (
                f"{objetivo_relativo:.4f}"
                if math.isfinite(objetivo_relativo)
                else "inf"
            )
            print(
                "[DEBUG Utilidad] iter {iteracion}: n={n}, media={media:.2f}, "
                "margen={margen:.2f}, objetivo_rel={objetivo}, "
                "n*={n_star}".format(
                    iteracion=iteraciones,
                    n=n,
                    media=media,
                    margen=margen,
                    objetivo=objetivo_texto,
                    n_star=n_star,
                )
            )

        if n >= n_star and objetivo_relativo <= objetivo:
            return replicas, n, media, inferior, superior, objetivo_relativo

        nuevas = max(n_star - n, 1)
        inicio = semilla_base + len(replicas)
        if DEBUG_SIMPY:
            print(
                "[DEBUG Utilidad] Agregando {nuevas} réplicas adicionales "
                "(semilla inicial={inicio})".format(
                    nuevas=nuevas,
                    inicio=inicio,
                )
            )
        replicas.extend(simular_replicas_detalladas(nuevas, inicio))
        utilidades = obtener_utilidades(replicas)


def analisis_costos_utilidad(replicas: List[ReplicaDetalle]) -> Dict[str, float]:
    ingresos = [rep.estadisticas.ingresos for rep in replicas]
    costos_totales = [rep.estadisticas.costo_total() for rep in replicas]
    horas_extra = [
        rep.estadisticas.costo_extra_empleados + rep.estadisticas.costo_extra_repartidores
        for rep in replicas
    ]
    prob_perdida = np.mean([1.0 if rep.estadisticas.utilidad() < 0 else 0.0 for rep in replicas])
    utilidades = obtener_utilidades(replicas)
    p10, p90 = np.quantile(utilidades, [0.1, 0.9])

    return {
        "Ingreso promedio": float(np.mean(ingresos)),
        "Costo total promedio": float(np.mean(costos_totales)),
        "Costo promedio horas extra": float(np.mean(horas_extra)),
        "Prob utilidad negativa": float(prob_perdida),
        "Percentil 10 utilidad": float(p10),
        "Percentil 90 utilidad": float(p90),
    }


def imprimir_metricas_utilidad(analisis: Dict[str, float]) -> None:
    print("=== Métricas complementarias de utilidad ===")
    for nombre, valor in analisis.items():
        if "Prob" in nombre:
            print(f"- {nombre}: {valor:.3f}")
        else:
            print(f"- {nombre}: {valor:,.2f}")
    print()


def generar_conclusion(
    utilidades: List[float],
    tardios: Dict[Tuple[TipoCliente, str], List[float]],
    perdidas: Dict[TipoCliente, List[float]],
) -> None:
    media_utilidad, *_ = intervalo_confianza(utilidades)
    promedio_tardios = {
        clave: intervalo_confianza(valores)[0] if valores else float("nan")
        for clave, valores in tardios.items()
    }
    promedio_perdidas = {
        tipo: intervalo_confianza(valores)[0] if valores else float("nan")
        for tipo, valores in perdidas.items()
    }

    print("=== Conclusión preliminar ===")
    if not math.isnan(media_utilidad):
        print(f"- La utilidad semanal promedio estimada es {media_utilidad:,.0f} pesos.")
    for tipo in TipoCliente:
        valor = promedio_perdidas.get(tipo, float("nan"))
        if not math.isnan(valor):
            print(
                f"- Proporción esperada de llamadas perdidas para {tipo.value.lower()}: "
                f"{valor:.3%}."
            )
    for clave, valor in promedio_tardios.items():
        if math.isnan(valor):
            continue
        tipo_cliente, tipo_dia = clave
        print(
            f"- Proporción tardíos {tipo_cliente.value.lower()} en días {tipo_dia}: "
            f"{valor:.3%}."
        )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Análisis de output para la pizzería (Entrega 2 - Parte 3)."
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=REPLICAS_ANALISIS,
        help="Número de réplicas iniciales (por defecto 100).",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=SEED_BASE,
        help="Semilla base para reproducibilidad (por defecto 10000).",
    )
    parser.add_argument(
        "--error-rel",
        type=float,
        default=OBJETIVO_ERROR_RELATIVO,
        help="Error relativo objetivo para utilidad (por defecto 0.10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    replicas = simular_replicas_detalladas(args.replicas, args.semilla)

    perdidas = calcular_proporciones_llamadas_perdidas(replicas)
    imprimir_resumen_metricas(
        "=== Parte 3.a.i) Proporción de llamadas perdidas (por tipo de cliente) ===",
        perdidas,
    )

    tardios = calcular_proporciones_tardios(replicas)
    imprimir_resumen_metricas(
        "=== Parte 3.a.ii) Proporción de pedidos tardíos (por cliente y tipo de día) ===",
        tardios,
    )

    cuantiles_25 = calcular_cuantiles_duracion(replicas, 0.25)
    cuantiles_50 = calcular_cuantiles_duracion(replicas, 0.5)
    cuantiles_75 = calcular_cuantiles_duracion(replicas, 0.75)

    imprimir_resumen_metricas(
        "=== Parte 3.a.iii) Percentil 25 del tiempo de procesamiento (min) ===",
        cuantiles_25,
        formato="{:.2f}",
    )
    imprimir_resumen_metricas(
        "=== Parte 3.a.iii) Mediana del tiempo de procesamiento (min) ===",
        cuantiles_50,
        formato="{:.2f}",
    )
    imprimir_resumen_metricas(
        "=== Parte 3.a.iii) Percentil 75 del tiempo de procesamiento (min) ===",
        cuantiles_75,
        formato="{:.2f}",
    )

    replicas, n_util, media, inferior, superior, error_rel = asegurar_error_relativo_utilidad(
        replicas,
        args.semilla,
        alpha=ALPHA,
        objetivo=args.error_rel,
    )

    print("=== Parte 3.b.i) Réplicas necesarias para utilidad ===")
    print(f"- Réplicas utilizadas: {n_util}")
    print(f"- Utilidad media: {media:,.2f}")
    print(f"- IC95 utilidad: [{inferior:,.2f}, {superior:,.2f}]")
    print(f"- Error relativo alcanzado: {error_rel:.3f}")
    print()

    analisis_utilidad = analisis_costos_utilidad(replicas)
    imprimir_metricas_utilidad(analisis_utilidad)

    utilidades = obtener_utilidades(replicas)
    generar_conclusion(utilidades, tardios, perdidas)


if __name__ == "__main__":
    main()
