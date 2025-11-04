from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from parte2_validacion import (
    COLUMNAS,
    cargar_datos_observados,
    intervalo_diferencia_medias,
    mann_whitney,
    preparar_muestras,
    simular_metricas,
)
from parte3_analisis_output import (
    TipoCliente,
    analisis_costos_utilidad,
    calcular_cuantiles_duracion,
    calcular_proporciones_llamadas_perdidas,
    calcular_proporciones_tardios,
    intervalo_confianza,
    obtener_utilidades,
    simular_replicas_detalladas,
)

ALPHA_DEFECTO = 0.05
CSV_POR_DEFECTO = Path("validar_pizzeria.csv")


def resumen_validacion(
    ruta_csv: Path,
    replicas: int,
    semilla_base: int,
    alpha: float,
) -> List[Dict[str, object]]:
    observados = cargar_datos_observados(ruta_csv)
    simulados = simular_metricas(replicas=replicas, semilla_base=semilla_base)

    resumen: List[Dict[str, object]] = []
    for muestra in preparar_muestras(observados, simulados):
        u_stat, p_val = mann_whitney(muestra.simulados, muestra.observados)
        diff, lim_inf, lim_sup = intervalo_diferencia_medias(
            muestra.simulados,
            muestra.observados,
            alpha,
        )
        resumen.append(
            {
                "nombre": muestra.nombre,
                "n_obs": len(muestra.observados),
                "n_sim": len(muestra.simulados),
                "u": u_stat,
                "p": p_val,
                "diff": diff,
                "ic": (lim_inf, lim_sup),
                "cubre_cero": lim_inf <= 0 <= lim_sup,
            }
        )
    return resumen


def _resumen_intervalos(
    datos: Dict,
    alpha: float,
    formato_valor: str,
) -> Dict[str, Tuple[float, float, float, int]]:
    salida: Dict[str, Tuple[float, float, float, int]] = {}
    for clave, valores in datos.items():
        media, inf, sup, margen, n = intervalo_confianza(valores, alpha)
        salida[str(clave)] = (media, inf, sup, n)
    return salida


def resumen_output(
    replicas: int,
    semilla_base: int,
    alpha: float,
) -> Dict[str, object]:
    replicas_detalle = simular_replicas_detalladas(replicas, semilla_base)

    proporciones_perdidas = calcular_proporciones_llamadas_perdidas(replicas_detalle)
    tardios = calcular_proporciones_tardios(replicas_detalle)
    cuantiles_25 = calcular_cuantiles_duracion(replicas_detalle, 0.25)
    cuantiles_50 = calcular_cuantiles_duracion(replicas_detalle, 0.5)
    cuantiles_75 = calcular_cuantiles_duracion(replicas_detalle, 0.75)

    utilidades = obtener_utilidades(replicas_detalle)
    media_u, inf_u, sup_u, margen, n_util = intervalo_confianza(utilidades, alpha)

    analisis_util = analisis_costos_utilidad(replicas_detalle)

    return {
        "replicas": len(replicas_detalle),
        "perdidas": _resumen_intervalos(proporciones_perdidas, alpha, "{:.4f}"),
        "tardios": _resumen_intervalos(tardios, alpha, "{:.4f}"),
        "cuantil_25": _resumen_intervalos(cuantiles_25, alpha, "{:.2f}"),
        "cuantil_50": _resumen_intervalos(cuantiles_50, alpha, "{:.2f}"),
        "cuantil_75": _resumen_intervalos(cuantiles_75, alpha, "{:.2f}"),
        "utilidad": {
            "media": media_u,
            "ic": (inf_u, sup_u),
            "n": n_util,
        },
        "utilidad_extra": analisis_util,
    }


def imprimir_validacion(resumen: Iterable[Dict[str, object]], alpha: float) -> None:
    print(f"=== Validación (α = {alpha:.2f}) ===")
    for item in resumen:
        inferior, superior = item["ic"]
        print(
            f"- {item['nombre']}: U={item['u']:.1f}, p={item['p']:.4f}, "
            f"Δμ={item['diff']:.4f}, IC=[{inferior:.4f}, {superior:.4f}], "
            f"Cubre 0?: {'Sí' if item['cubre_cero'] else 'No'}"
        )
    print()


def _ordenar_claves(diccionario: Dict[str, Tuple[float, float, float, int]]) -> List[str]:
    def _clave(texto: str) -> Tuple[int, str]:
        if "-" in texto:
            tipo, dia = texto.split("-", 1)
            prioridad = 0 if tipo.upper() == TipoCliente.PREMIUM.value else 1
            return (prioridad, dia)
        return (0, texto)

    return sorted(diccionario.keys(), key=_clave)


def imprimir_metricas_output(resumen: Dict[str, object], alpha: float) -> None:
    print(f"=== Análisis de Output (α = {alpha:.2f}) ===")
    print(f"Réplicas simuladas: {resumen['replicas']}")

    def _mostrar_titulo(titulo: str, datos: Dict[str, Tuple[float, float, float, int]], fmt: str) -> None:
        print(f"\n{titulo}")
        for etiqueta in _ordenar_claves(datos):
            media, inferior, superior, n = datos[etiqueta]
            if n == 0:
                continue
            print(
                f"  {etiqueta}: est={fmt.format(media)}, "
                f"IC=[{fmt.format(inferior)}, {fmt.format(superior)}], n={n}"
            )

    _mostrar_titulo("Proporción de llamadas perdidas:", resumen["perdidas"], "{:.4f}")
    _mostrar_titulo("Proporción de pedidos tardíos:", resumen["tardios"], "{:.4f}")
    _mostrar_titulo("Tiempo de procesamiento - P25 (min):", resumen["cuantil_25"], "{:.2f}")
    _mostrar_titulo("Tiempo de procesamiento - Mediana (min):", resumen["cuantil_50"], "{:.2f}")
    _mostrar_titulo("Tiempo de procesamiento - P75 (min):", resumen["cuantil_75"], "{:.2f}")

    util = resumen["utilidad"]
    print(
        f"\nUtilidad semanal: est={util['media']:,.2f}, "
        f"IC95=[{util['ic'][0]:,.2f}, {util['ic'][1]:,.2f}] (n={util['n']})"
    )

    extra = resumen["utilidad_extra"]
    print("\nMétricas adicionales de utilidad:")
    for clave, valor in extra.items():
        if "Prob" in clave:
            print(f"  {clave}: {valor:.3f}")
        else:
            print(f"  {clave}: {valor:,.2f}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumen consolidado de resultados para la Entrega 2."
    )
    parser.add_argument(
        "--ruta-csv",
        type=Path,
        default=CSV_POR_DEFECTO,
        help="Ruta al CSV con datos observados para la validación.",
    )
    parser.add_argument(
        "--validacion-replicas",
        type=int,
        default=100,
        help="Número de réplicas para la validación (por defecto 100).",
    )
    parser.add_argument(
        "--analisis-replicas",
        type=int,
        default=50,
        help="Número de réplicas para el análisis de output (por defecto 50).",
    )
    parser.add_argument(
        "--semilla-base",
        type=int,
        default=4242,
        help="Semilla base compartida para las simulaciones.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA_DEFECTO,
        help="Nivel de significancia para intervalos y pruebas (por defecto 0.05).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    resumen_val = resumen_validacion(
        ruta_csv=args.ruta_csv,
        replicas=args.validacion_replicas,
        semilla_base=args.semilla_base,
        alpha=args.alpha,
    )
    imprimir_validacion(resumen_val, args.alpha)

    resumen_out = resumen_output(
        replicas=args.analisis_replicas,
        semilla_base=args.semilla_base,
        alpha=args.alpha,
    )
    imprimir_metricas_output(resumen_out, args.alpha)


if __name__ == "__main__":
    main()
