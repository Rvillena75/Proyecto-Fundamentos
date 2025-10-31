from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

Tipos = {
    "weekday": {"weekday", "dia_semana", "dias_semana", "l-v", "lv"},
    "weekend": {"weekend", "fds", "fin_de_semana", "s-d", "sd"},
}


def cargartasas(ruta_tasas: Path) -> Tuple[Dict[str, List[float]], Dict[str, float]]:

    with ruta_tasas.open("r", encoding="utf-8") as archivo:
        datos = json.load(archivo)

    tasa_horas: Dict[str, List[float]] = {}
    tasa_dia: Dict[str, float] = {}
    for canonico, alias in Tipos.items():
        seccion = None
        llave_encontrada = None
        for llave in alias:
            if llave in datos:
                seccion = datos[llave]
                llave_encontrada = llave
                break
        if seccion is None:
            alias_str = ", ".join(sorted(alias))
            raise KeyError(
                f"El archivo {ruta_tasas} no contiene ninguna sección entre: {alias_str}"
            )

        horas = seccion.get("hourly_rates") or seccion.get("tasa_horas")
        if horas is None:
            raise KeyError(
                f"La sección '{llave_encontrada}' del archivo {ruta_tasas} no contiene 'hourly_rates'"
            )
        if len(horas) != 24:
            raise ValueError(f"Las tasas horarias para {canonico} deben tener 24 valores")
        tasa_horas[canonico] = horas
        tasa_dia[canonico] = (
            seccion.get("daily_rate")
            or seccion.get("tasa_diaria")
            or float(sum(horas))
        )

    return tasa_horas, tasa_dia


def poisson_aleatorio(tasa: float, aleatorio: random.Random) -> int:

    if tasa <= 0:
        return 0
    limite = math.exp(-tasa)
    k = 0
    prod = 1.0
    while prod > limite:
        k += 1
        prod *= aleatorio.random()
    return k - 1


def simular_dia(
    tipo: str, tasa_horas: Dict[str, List[float]], aleatorio: random.Random
) -> Tuple[List[float], List[int]]:

    if tipo not in tasa_horas:
        raise KeyError(f"El tipo de dia {tipo!r} no tiene tasas definidas")

    llegadas: List[float] = []
    llamadas_hora: List[int] = []

    for hora, tasa in enumerate(tasa_horas[tipo]):
        llamadas_generadas = poisson_aleatorio(tasa, aleatorio)
        llamadas_hora.append(llamadas_generadas)
        if llamadas_generadas == 0:
            continue
        minutos_base = hora * 60
        for _ in range(llamadas_generadas):
            desfase = aleatorio.random() * 60.0
            llegadas.append(minutos_base + desfase)

    llegadas.sort()
    return llegadas, llamadas_hora


def simular_dias(
    tipo: str,
    tasa_horas: Dict[str, List[float]],
    repeticiones: int,
    semilla: int | None = None,
) -> List[List[int]]:

    if repeticiones <= 0:
        raise ValueError("El numero de repeticiones debe ser positivo")

    aleatorio = random.Random(semilla)
    conteos_por_dia: List[List[int]] = []
    for _ in range(repeticiones):
        _, conteo = simular_dia(tipo, tasa_horas, aleatorio)
        conteos_por_dia.append(conteo)
    return conteos_por_dia


def promedio_llamadas_hora(conteos_simulados: Iterable[List[int]]) -> List[float]:

    acumulado = None
    dia = 0
    for contador in conteos_simulados:
        if acumulado is None:
            acumulado = [0] * len(contador)
        for indice, valor in enumerate(contador):
            acumulado[indice] += valor
        dia += 1

    if acumulado is None or dia == 0:
        return []
    return [valor / dia for valor in acumulado]


def comparar_tasas(
    tasa_horas: Dict[str, List[float]],
    tasa_dia: Dict[str, float] | None = None,
    repeticiones: int = 200,
    semilla: int | None = 777,
) -> Dict[str, Dict[str, List[float]]]:

    resumen: Dict[str, Dict[str, List[float]]] = {}

    for tipo in Tipos:
        conteos = simular_dias(tipo, tasa_horas, repeticiones, semilla=semilla)
        promedio_conteos = promedio_llamadas_hora(conteos)
        resumen[tipo] = {
            "tasa_estimada": tasa_horas[tipo],
            "tasa_simulada": promedio_conteos,
        }
        if tasa_dia and tipo in tasa_dia:
            resumen[tipo]["tasa_diaria"] = tasa_dia[tipo]

    return resumen


def generar_reporte(resumen: Dict[str, Dict[str, List[float]]]) -> str:

    lineas: List[str] = []
    weekday_daily = resumen.get("weekday", {}).get("tasa_diaria")
    weekend_daily = resumen.get("weekend", {}).get("tasa_diaria")
    if weekday_daily is not None and weekend_daily is not None:
        lineas.append(
            f"λ diaria: weekday={weekday_daily:.4f} | weekend={weekend_daily:.4f}"
        )

    encabezado = (
        "Hora  | Estimada (weekday) | Simulada (weekday) | "
        "Estimada (weekend) | Simulada (weekend)"
    )
    lineas.append(encabezado)
    lineas.append("-" * len(encabezado))

    for hora in range(24):
        dia_semana_est = resumen["weekday"]["tasa_estimada"][hora]
        dia_semana_sim = resumen["weekday"]["tasa_simulada"][hora]
        fds_est = resumen["weekend"]["tasa_estimada"][hora]
        fds_sim = resumen["weekend"]["tasa_simulada"][hora]
        lineas.append(
            f"{hora:02d}:00 | {dia_semana_est:17.4f} | {dia_semana_sim:17.4f} | "
            f"{fds_est:17.4f} | {fds_sim:17.4f}"
        )

    lineas.append("")
    lineas.append("Comparación (Sim - Est)")
    for tipo in Tipos:
        datos = resumen.get(tipo)
        if not datos:
            continue
        estimada = datos.get("tasa_estimada", [])
        simulada = datos.get("tasa_simulada", [])
        if not estimada or not simulada:
            continue
        diferencias = [sim - est for est, sim in zip(estimada, simulada)]
        mae = sum(abs(d) for d in diferencias) / len(diferencias)
        rmse = math.sqrt(sum(d * d for d in diferencias) / len(diferencias))
        total_estimado = sum(estimada)
        total_simulado = sum(simulada)
        diferencia_diaria = total_simulado - total_estimado
        lineas.append(
            f"{tipo}: diario sim={total_simulado:.4f}, diario est={total_estimado:.4f}, "
            f"diferencia diaria={diferencia_diaria:+.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}"
        )

    return "\n".join(lineas)


if __name__ == "__main__":
    ruta_tasas = Path("DatosInput/tasas_estimadas_p2.json")

    tasas_horas, tasas_diarias = cargartasas(ruta_tasas)
    resumen = comparar_tasas(
        tasas_horas,
        tasas_diarias,
        repeticiones=200,
        semilla=777,
    )
    print(generar_reporte(resumen))
