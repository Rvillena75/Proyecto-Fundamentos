from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import simpy

MINUTOS_POR_HORA = 60
MINUTOS_POR_DIA = 24 * MINUTOS_POR_HORA

NUM_EMPLEADOS = 5
NUM_REPARTIDORES = 6
CAPACIDAD_LINEAS = 3
CAPACIDAD_PREPARACION = 3
CAPACIDAD_PACKING = 3
CAPACIDAD_HORNO = 10
SLA_MIN = 60.0
MAX_EXTRA_MINUTOS: float | None = None
PASO_EXTENDIDO = 30
MAX_ESPERA_LINEA: float | None = None

# Prioridades en recursos de empleados: valores numéricos más bajos tienen mayor prioridad.
# Mantenemos prioridad por tipo de cliente como base (0=premium, 1=normal) y
# aplicamos un ajuste por tarea para preferir embalaje sobre preparación sin
# romper la preferencia de clientes premium.
AJUSTE_PRIORIDAD_PREPARACION = 0.0
AJUSTE_PRIORIDAD_EMBALAJE = -0.1


class TipoCliente(Enum):
    NORMAL = "NORMAL"
    PREMIUM = "PREMIUM"


class TipoPizza(Enum):
    QUESO = "QUESO"
    PEPPERONI = "PEPPERONI"
    TODAS_LAS_CARNES = "TODAS_LAS_CARNES"


class Ingrediente(Enum):
    SALSA = "Salsa"
    QUESO = "Queso mozzarella"
    PEPPERONI = "Pepperoni"
    MIX_CARNES = "Mix de carnes"


PRECIOS_POR_PIZZA: Dict[TipoPizza, int] = {
    TipoPizza.QUESO: 7000,
    TipoPizza.PEPPERONI: 9000,
    TipoPizza.TODAS_LAS_CARNES: 12000,
}

PROB_TIPO_CLIENTE = {
    TipoCliente.NORMAL: 17 / 20,
    TipoCliente.PREMIUM: 3 / 20,
}

PROB_PIZZAS: Dict[TipoCliente, List[Tuple[int, float]]] = {
    TipoCliente.NORMAL: [(1, 0.6), (2, 0.2), (3, 0.15), (4, 0.05)],
    TipoCliente.PREMIUM: [(1, 0.3), (2, 0.4), (3, 0.2), (4, 0.1)],
}

PROB_TIPO_PIZZA: Dict[TipoCliente, List[Tuple[TipoPizza, float]]] = {
    TipoCliente.NORMAL: [
        (TipoPizza.QUESO, 0.3),
        (TipoPizza.PEPPERONI, 0.6),
        (TipoPizza.TODAS_LAS_CARNES, 0.1),
    ],
    TipoCliente.PREMIUM: [
        (TipoPizza.QUESO, 0.1),
        (TipoPizza.PEPPERONI, 0.4),
        (TipoPizza.TODAS_LAS_CARNES, 0.5),
    ],
}

CAPACIDAD_STOCK = {
    Ingrediente.SALSA: 15000.0,  # ml
    Ingrediente.QUESO: 1000.0,
    Ingrediente.PEPPERONI: 800.0,
    Ingrediente.MIX_CARNES: 600.0,
}

UMBRAL_STOCK = {
    Ingrediente.SALSA: 3000.0,
    Ingrediente.QUESO: 200.0,
    Ingrediente.PEPPERONI: 300.0,
    Ingrediente.MIX_CARNES: 100.0,
}

INTERVALOS_REVISION = {
    Ingrediente.SALSA: 30.0,
    Ingrediente.QUESO: 45.0,
    Ingrediente.PEPPERONI: 45.0,
    Ingrediente.MIX_CARNES: 45.0,
}

PRECIO_COSTO_FACTOR = 0.3
REGALO_PREMIUM_FACTOR = 0.2
OPORTUNIDAD_LLAMADA_PERDIDA = 10000.0
SUELDO_EMPLEADO_HORA = 4000.0
SUELDO_REPARTIDOR_HORA = 3000.0
BONO_HE = 1.4
COSTO_FIJO_SEMANAL = 50000.0 + 60000.0 + 40000.0 + 30000.0

LAMBDA_POR_HORA = {
    "semana": {
        10: 2,
        11: 6,
        12: 12,
        13: 20,
        14: 12,
        15: 14,
        16: 12,
        17: 10,
        18: 9,
        19: 8,
        20: 6,
        21: 4,
    },
    "fin": {
        10: 2,
        11: 8,
        12: 18,
        13: 25,
        14: 25,
        15: 24,
        16: 18,
        17: 12,
        18: 11,
        19: 10,
        20: 9,
        21: 8,
        22: 6,
        23: 4,
    },
}

DIAS_SEMANA = [
    "Lunes",
    "Martes",
    "Miércoles",
    "Jueves",
    "Viernes",
    "Sábado",
    "Domingo",
]


@dataclass
class Pedido:
    id: int
    tipo_cliente: TipoCliente
    pizzas: List["Pizza"]
    tiempo_llamada_fin: float
    tiempo_entrega: Optional[float] = None
    pizzas_pendientes: int = 0


@dataclass
class Pizza:
    pedido_id: int
    numero: int
    tipo: TipoPizza


@dataclass
class RegistroPedido:
    tipo_cliente: TipoCliente
    tipo_dia: str
    tardio: bool
    duracion: float


@dataclass
class ConfiguracionLog:
    habilitado: bool = False
    ruta: Optional[Path] = None
    inicio: float = 0.0
    fin: float = 0.0

    def en_ventana(self, tiempo: float) -> bool:
        return self.habilitado and self.inicio <= tiempo <= self.fin


def _inicializar_diccionario_tipos(valor_inicial: float = 0.0) -> Dict[TipoCliente, float]:
    return {TipoCliente.NORMAL: valor_inicial, TipoCliente.PREMIUM: valor_inicial}


@dataclass
class EstadisticasReplica:
    llamadas_totales: int = 0
    llamadas_perdidas: int = 0
    llamadas_perdidas_por_tipo: Dict[TipoCliente, int] = field(
        default_factory=lambda: _inicializar_diccionario_tipos(0)
    )
    pedidos_por_tipo: Dict[TipoCliente, int] = field(
        default_factory=lambda: _inicializar_diccionario_tipos(0)
    )
    pedidos_tardios_por_tipo: Dict[TipoCliente, int] = field(
        default_factory=lambda: _inicializar_diccionario_tipos(0)
    )
    pedidos_procesados_por_tipo: Dict[TipoCliente, int] = field(
        default_factory=lambda: _inicializar_diccionario_tipos(0)
    )
    tiempo_total_procesamiento_por_tipo: Dict[TipoCliente, float] = field(
        default_factory=lambda: _inicializar_diccionario_tipos(0.0)
    )
    ingresos: float = 0.0
    costo_llamadas_perdidas: float = 0.0
    costo_ingredientes: float = 0.0
    costo_regalos: float = 0.0
    costo_base_empleados: float = 0.0
    costo_extra_empleados: float = 0.0
    costo_base_repartidores: float = 0.0
    costo_extra_repartidores: float = 0.0
    costo_fijo: float = COSTO_FIJO_SEMANAL

    def costo_total(self) -> float:
        return (
            self.costo_llamadas_perdidas
            + self.costo_ingredientes
            + self.costo_regalos
            + self.costo_base_empleados
            + self.costo_extra_empleados
            + self.costo_base_repartidores
            + self.costo_extra_repartidores
            + self.costo_fijo
        )

    def utilidad(self) -> float:
        return self.ingresos - self.costo_total()

    def proporcion_llamadas_perdidas(self) -> float:
        if self.llamadas_totales == 0:
            return 0.0
        return self.llamadas_perdidas / self.llamadas_totales

    def proporcion_tardios(self, tipo: TipoCliente) -> float:
        total = self.pedidos_procesados_por_tipo[tipo]
        if total == 0:
            return 0.0
        return self.pedidos_tardios_por_tipo[tipo] / total

    def tiempo_promedio_procesamiento(self, tipo: TipoCliente) -> float:
        total = self.pedidos_procesados_por_tipo[tipo]
        if total == 0:
            return 0.0
        return self.tiempo_total_procesamiento_por_tipo[tipo] / total


class SimuladorPizzeria:
    def __init__(self, dias_simulacion: int = 7):
        if dias_simulacion <= 0:
            raise ValueError("La simulación debe considerar al menos un día")
        self.dias_simulacion = dias_simulacion
        self.duracion_maxima = dias_simulacion * MINUTOS_POR_DIA

        self.env: simpy.Environment | None = None
        self.rng: np.random.Generator | None = None
        self.estadisticas: EstadisticasReplica | None = None
        self.log_config = ConfiguracionLog()
        self._archivo_log = None
        self.debug = (
            os.getenv("SIMPY_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
        )

        self.lineas: simpy.Resource | None = None
        self.empleados: simpy.PriorityResource | None = None
        self.zona_preparacion: simpy.PriorityResource | None = None
        self.zona_embalaje: simpy.PriorityResource | None = None
        self.horno: simpy.PriorityResource | None = None
        self.repartidores: simpy.PriorityResource | None = None

        self.stock_actual: Dict[Ingrediente, float] = {}
        self.reponiendo: Dict[Ingrediente, bool] = {}
        self.control_reposiciones = True

        self.ultimo_evento_empleado: List[float] = []
        self.ultimo_evento_repartidor: List[float] = []
        self.contador_pedidos = 0
        self.historial_pedidos: List[RegistroPedido] = []
        self._empleados_activos = 0
        self._ultimo_tiempo_empleados_activos = 0.0
        self._extra_empleados: List[float] = []
        self._repartidores_activos = 0
        self._ultimo_tiempo_repartidores_activos = 0.0
        self._extra_repartidores: List[float] = []

    def simular(
        self,
        semilla: int,
        generar_log: bool = False,
        ruta_log: Optional[Path | str] = None,
        ventana_log: Optional[Tuple[float, float]] = None,
        debug: Optional[bool] = None,
    ) -> EstadisticasReplica:
        self.env = simpy.Environment()
        self.rng = np.random.default_rng(seed=semilla)
        self.estadisticas = EstadisticasReplica()
        self.historial_pedidos = []
        if debug is not None:
            self.debug = debug

        self._abrir_log(generar_log, ruta_log, ventana_log)
        self._crear_recursos()
        self._reset_stock()
        self._reiniciar_monitoreo_recursos()
        self._programar_procesos()

        base_horizonte = self.duracion_maxima + 12 * MINUTOS_POR_HORA
        self.env.run(until=base_horizonte)

        extra = 0
        iteraciones_extra = 0
        while True:
            iteraciones_extra += 1
            en_cola = (
                len(self.lineas.queue)
                + len(self.empleados.queue)
                + len(self.zona_preparacion.queue)
                + len(self.zona_embalaje.queue)
                + len(self.horno.queue)
                + len(self.repartidores.queue)
            )
            activos = (
                self.lineas.count
                + self.empleados.count
                + self.zona_preparacion.count
                + self.zona_embalaje.count
                + self.horno.count
                + self.repartidores.count
            )
            procesados = sum(self.estadisticas.pedidos_procesados_por_tipo.values())
            if self.debug and iteraciones_extra % 10 == 0:
                breakdown = {
                    "lineas_q": len(self.lineas.queue),
                    "empleados_q": len(self.empleados.queue),
                    "prep_q": len(self.zona_preparacion.queue),
                    "pack_q": len(self.zona_embalaje.queue),
                    "horno_q": len(self.horno.queue),
                    "repartidores_q": len(self.repartidores.queue),
                }
                activos_detalle = {
                    "lineas": self.lineas.count,
                    "empleados": self.empleados.count,
                    "prep": self.zona_preparacion.count,
                    "pack": self.zona_embalaje.count,
                    "horno": self.horno.count,
                    "repartidores": self.repartidores.count,
                }
                self._debug(
                    "Extensión #{iteraciones} en post-procesamiento: "
                    "t={tiempo:.2f}, extra={extra}, en_cola={en_cola}, activos={activos}, "
                    "procesados={procesados}/{total}, colas={colas}, activos_detalle={activos_d}".format(
                        iteraciones=iteraciones_extra,
                        tiempo=self.env.now,
                        extra=extra,
                        en_cola=en_cola,
                        activos=activos,
                        procesados=procesados,
                        total=self.contador_pedidos,
                        colas=breakdown,
                        activos_d=activos_detalle,
                    )
                )
            if en_cola == 0 and activos == 0 and procesados >= self.contador_pedidos:
                break
            if MAX_EXTRA_MINUTOS is not None and extra >= MAX_EXTRA_MINUTOS:
                break
            incremento = PASO_EXTENDIDO
            extra += incremento
            self.env.run(until=self.env.now + incremento)

        self._actualizar_extra_empleados(self.env.now)
        self._actualizar_extra_repartidores(self.env.now)
        self._cerrar_log()
        self._calcular_costos_personal()
        return self.estadisticas

    # ------------------------------------------------------------------ #
    # Configuración inicial                                             #
    # ------------------------------------------------------------------ #

    def _abrir_log(
        self,
        generar_log: bool,
        ruta_log: Optional[Path | str],
        ventana_log: Optional[Tuple[float, float]],
    ) -> None:
        if not generar_log:
            self.log_config = ConfiguracionLog(habilitado=False)
            return

        ruta = Path(ruta_log or "log_pizzeria.txt")
        inicio, fin = ventana_log if ventana_log else self._ventana_log_por_defecto()
        self._archivo_log = ruta.open("w", encoding="utf-8")
        self.log_config = ConfiguracionLog(True, ruta, inicio, fin)

    def _cerrar_log(self) -> None:
        if self._archivo_log:
            self._archivo_log.close()
            self._archivo_log = None

    def _crear_recursos(self) -> None:
        assert self.env is not None
        self.lineas = simpy.Resource(self.env, capacity=CAPACIDAD_LINEAS)
        self.empleados = simpy.PriorityResource(self.env, capacity=NUM_EMPLEADOS)
        self.zona_preparacion = simpy.PriorityResource(
            self.env, capacity=CAPACIDAD_PREPARACION
        )
        self.zona_embalaje = simpy.PriorityResource(
            self.env, capacity=CAPACIDAD_PACKING
        )
        self.horno = simpy.PriorityResource(self.env, capacity=CAPACIDAD_HORNO)
        self.repartidores = simpy.PriorityResource(
            self.env, capacity=NUM_REPARTIDORES
        )

    def _reset_stock(self) -> None:
        self.stock_actual = {ing: CAPACIDAD_STOCK[ing] for ing in Ingrediente}
        self.reponiendo = {ing: False for ing in Ingrediente}
        longitud = self.dias_simulacion + 1
        self.ultimo_evento_empleado = [self._inicio_turno_absoluto(d) for d in range(longitud)]
        self.ultimo_evento_repartidor = [
            self._inicio_turno_absoluto(d) for d in range(longitud)
        ]
        self.contador_pedidos = 0

    def _reiniciar_monitoreo_recursos(self) -> None:
        self._empleados_activos = 0
        self._ultimo_tiempo_empleados_activos = 0.0
        self._extra_empleados = [0.0 for _ in range(self.dias_simulacion)]
        self._repartidores_activos = 0
        self._ultimo_tiempo_repartidores_activos = 0.0
        self._extra_repartidores = [0.0 for _ in range(self.dias_simulacion)]

    def _programar_procesos(self) -> None:
        assert self.env is not None
        self.env.process(self._generador_llamadas())
        for ingrediente in Ingrediente:
            self.env.process(self._control_periodico_stock(ingrediente))

    # ------------------------------------------------------------------ #
    # Distribuciones aleatorias                                         #
    # ------------------------------------------------------------------ #

    def _lambda_actual(self, momento: float) -> float:
        hora = int((momento % MINUTOS_POR_DIA) // MINUTOS_POR_HORA)
        tipo_dia = "fin" if self._es_fin_de_semana_por_tiempo(momento) else "semana"
        return LAMBDA_POR_HORA.get(tipo_dia, {}).get(hora, 0)

    def _sample_llamada(self) -> float:
        assert self.rng is not None
        return float(self.rng.gamma(shape=4.0, scale=0.5))

    def _sample_aplicar_salsa(self) -> float:
        assert self.rng is not None
        return float(self.rng.beta(a=5.0, b=2.2))

    def _sample_aplicar_queso(self) -> float:
        assert self.rng is not None
        return float(self.rng.triangular(left=0.9, mode=1.0, right=1.2))

    def _sample_aplicar_pepperoni(self) -> float:
        assert self.rng is not None
        return float(self.rng.lognormal(mean=0.5, sigma=0.25))

    def _sample_aplicar_mix(self) -> float:
        assert self.rng is not None
        return float(self.rng.uniform(low=1.0, high=1.8))

    def _sample_coccion(self) -> float:
        assert self.rng is not None
        return float(self.rng.lognormal(mean=2.5, sigma=0.2))

    def _sample_embalaje(self) -> float:
        assert self.rng is not None
        return float(self.rng.triangular(left=1.1, mode=2.0, right=2.3))

    def _sample_despacho(self, tiempo_actual: float) -> float:
        assert self.rng is not None
        return float(self.rng.gamma(shape=7.5, scale=0.9))

    def _sample_salsa_usada(self) -> float:
        assert self.rng is not None
        return float(self.rng.exponential(scale=250.0))

    def _sample_queso_usado(self) -> float:
        assert self.rng is not None
        return float(self.rng.negative_binomial(n=25, p=0.52))

    def _sample_pepperoni_usado(self) -> float:
        assert self.rng is not None
        return float(self.rng.poisson(lam=20.0))

    def _sample_mix_usado(self) -> float:
        assert self.rng is not None
        return float(self.rng.binomial(n=16, p=0.42))

    def _sample_reposicion_salsa(self) -> float:
        assert self.rng is not None
        return float(self.rng.weibull(a=1.2) * 10.0)

    def _sample_reposicion_queso(self) -> float:
        assert self.rng is not None
        return float(self.rng.lognormal(mean=1.58, sigma=0.25))

    def _sample_reposicion_pepperoni(self) -> float:
        assert self.rng is not None
        return float(self.rng.weibull(a=1.3) * 3.9)

    def _sample_reposicion_mix(self) -> float:
        assert self.rng is not None
        return float(self.rng.exponential(scale=5.0))

    # ------------------------------------------------------------------ #
    # Procesos principales                                              #
    # ------------------------------------------------------------------ #

    def _generador_llamadas(self):
        assert self.env is not None and self.rng is not None and self.lineas is not None
        tiempo = 10 * MINUTOS_POR_HORA  # lunes 10:00
        iteraciones = 0
        while tiempo < self.duracion_maxima:
            iteraciones += 1
            if self.debug and iteraciones % 500 == 0:
                self._debug(
                    "Generador de llamadas iteración {iteracion}: "
                    "tiempo_referencia={tiempo:.2f}, env.now={env_now:.2f}".format(
                        iteracion=iteraciones,
                        tiempo=tiempo,
                        env_now=self.env.now,
                    )
                )
            if not self._esta_en_horario_llamadas(tiempo):
                siguiente = self._siguiente_apertura(tiempo)
                if siguiente is None:
                    break
                yield self.env.timeout(siguiente - self.env.now)
                tiempo = self.env.now
                continue

            tasa = self._lambda_actual(tiempo)
            if tasa <= 0:
                siguiente = self._siguiente_bloque(tiempo)
                if siguiente is None:
                    break
                yield self.env.timeout(siguiente - self.env.now)
                tiempo = self.env.now
                continue

            espera = self.rng.exponential(scale=MINUTOS_POR_HORA / tasa)
            tiempo = tiempo + espera
            if tiempo >= self.duracion_maxima:
                break

            if self.env.now < tiempo:
                yield self.env.timeout(tiempo - self.env.now)

            self.env.process(self._gestionar_llamada())

    def _gestionar_llamada(self):
        assert (
            self.env is not None
            and self.rng is not None
            and self.estadisticas is not None
            and self.lineas is not None
        )

        tipo_cliente = (
            TipoCliente.PREMIUM
            if self.rng.random() < PROB_TIPO_CLIENTE[TipoCliente.PREMIUM]
            else TipoCliente.NORMAL
        )
        prioridad_pedido = 0 if tipo_cliente is TipoCliente.PREMIUM else 1

        self.estadisticas.llamadas_totales += 1

        llamada_completada = False
        linea_req = None
        linea_obtenida = False
        try:
            if MAX_ESPERA_LINEA is None:
                if self.lineas.count >= self.lineas.capacity:
                    self.estadisticas.llamadas_perdidas += 1
                    self.estadisticas.llamadas_perdidas_por_tipo[tipo_cliente] += 1
                    self.estadisticas.costo_llamadas_perdidas += OPORTUNIDAD_LLAMADA_PERDIDA
                    self._log_evento("Cliente recibe tono de ocupado.", self.env.now)
                    return
                linea_req = self.lineas.request()
                yield linea_req
                linea_obtenida = True
            else:
                linea_req = self.lineas.request()
                resultado = yield linea_req | self.env.timeout(MAX_ESPERA_LINEA)
                if linea_req not in resultado:
                    linea_req.cancel()
                    self.estadisticas.llamadas_perdidas += 1
                    self.estadisticas.llamadas_perdidas_por_tipo[tipo_cliente] += 1
                    self.estadisticas.costo_llamadas_perdidas += OPORTUNIDAD_LLAMADA_PERDIDA
                    self._log_evento("Cliente abandona la espera de línea", self.env.now)
                    return
                linea_obtenida = True

            self._log_evento(
                f"Pedido (ID:{self.contador_pedidos + 1}) tomado.",
                self.env.now,
            )

            duracion_llamada = self._sample_llamada()
            yield self.env.timeout(duracion_llamada)
            llamada_completada = True
        finally:
            if linea_obtenida and linea_req is not None:
                self.lineas.release(linea_req)

        if not llamada_completada:
            return

        pedido = self._crear_pedido(tipo_cliente, self.env.now)
        self._log_evento(
            self._mensaje_pedido(pedido, "Nuevo pedido"),
            self.env.now,
        )
        self.estadisticas.pedidos_por_tipo[tipo_cliente] += 1
        self.env.process(self._procesar_pedido(pedido, prioridad_pedido))

    def _crear_pedido(self, tipo_cliente: TipoCliente, tiempo_llamada_fin: float) -> Pedido:
        assert self.rng is not None
        self.contador_pedidos += 1

        cantidades, probabilidades = zip(*PROB_PIZZAS[tipo_cliente])
        num_pizzas = int(self.rng.choice(cantidades, p=probabilidades))

        tipos, pesos = zip(*PROB_TIPO_PIZZA[tipo_cliente])
        pizzas = []
        for indice in range(1, num_pizzas + 1):
            tipo_elegido = self.rng.choice(tipos, p=pesos)
            tipo_pizza = TipoPizza(tipo_elegido.value)
            pizzas.append(Pizza(self.contador_pedidos, indice, tipo_pizza))

        pedido = Pedido(
            id=self.contador_pedidos,
            tipo_cliente=tipo_cliente,
            pizzas=pizzas,
            tiempo_llamada_fin=tiempo_llamada_fin,
            tiempo_entrega=None,
            pizzas_pendientes=len(pizzas),
        )
        return pedido

    def _procesar_pedido(self, pedido: Pedido, prioridad: int):
        assert (
            self.env is not None
            and self.estadisticas is not None
        )

        evento_todas_listas = self.env.event()

        for pizza in pedido.pizzas:
            self.env.process(
                self._flujo_pizza(pedido, pizza, evento_todas_listas, prioridad)
            )

        yield evento_todas_listas

        self._log_evento(
            f"Todas las pizzas del pedido {pedido.tipo_cliente.value} (ID:{pedido.id}) preparadas.",
            self.env.now,
        )

        yield from self._gestion_despacho(pedido)
        self._registrar_pedido_entregado(pedido)

    def _flujo_pizza(
        self,
        pedido: Pedido,
        pizza: Pizza,
        evento_todas_listas: simpy.events.Event,
        prioridad: int,
    ):
        assert (
            self.env is not None
            and self.empleados is not None
            and self.zona_preparacion is not None
            and self.horno is not None
            and self.zona_embalaje is not None
            and self.estadisticas is not None
        )

        # Adquirir primero empleado y luego estación (evita interbloqueos en SimPy).
        priority_empleado = prioridad + AJUSTE_PRIORIDAD_PREPARACION
        with self.empleados.request(priority=priority_empleado) as req_emp:
            yield req_emp
            self._empleado_cambio(+1, self.env.now)
            try:
                with self.zona_preparacion.request(priority=prioridad) as req_pre:
                    yield req_pre
                    self._log_evento(
                        f"Preparando pizza (ID: {pedido.id}, Num: {pizza.numero}) {pizza.tipo.value}.",
                        self.env.now,
                    )
                    yield from self._aplicar_ingredientes(pedido, pizza)
            finally:
                self._empleado_cambio(-1, self.env.now)
                self._registrar_fin_empleado(self.env.now)

        self._log_evento(
            f"Pizza preparada (ID:{pedido.id}, Num: {pizza.numero}) {pizza.tipo.value}.",
            self.env.now,
        )

        with self.horno.request(priority=prioridad) as req_horno:
            yield req_horno
            self._log_evento(
                f"Pizza lista para hornear (ID:{pedido.id}, Num:{pizza.numero}) {pizza.tipo.value}",
                self.env.now,
            )
            tiempo_coccion = self._sample_coccion()
            yield self.env.timeout(tiempo_coccion)
            self._log_evento(
                f"Pizza cocinada (ID:{pedido.id}, Num:{pizza.numero}) {pizza.tipo.value}",
                self.env.now,
            )

        priority_empleado = prioridad + AJUSTE_PRIORIDAD_EMBALAJE
        with self.empleados.request(priority=priority_empleado) as req_emp_emb:
            yield req_emp_emb
            self._empleado_cambio(+1, self.env.now)
            try:
                with self.zona_embalaje.request(priority=prioridad) as req_pack:
                    yield req_pack
                    self._log_evento(
                        f"Pizza lista para embalar (ID:{pedido.id}, Num:{pizza.numero})",
                        self.env.now,
                    )
                    tiempo_embalaje = self._sample_embalaje()
                    yield self.env.timeout(tiempo_embalaje)
            finally:
                self._empleado_cambio(-1, self.env.now)
                self._registrar_fin_empleado(self.env.now)

        self.estadisticas.costo_ingredientes += self._costo_pizza(pizza)
        self._log_evento(
            f"Pizza embalada (ID:{pedido.id}, Num:{pizza.numero})",
            self.env.now,
        )

        pedido.pizzas_pendientes -= 1
        if pedido.pizzas_pendientes <= 0 and not evento_todas_listas.triggered:
            evento_todas_listas.succeed()

    def _aplicar_ingredientes(self, pedido: Pedido, pizza: Pizza):
        assert self.env is not None and self.estadisticas is not None

        yield from self._consumir_y_aplicar(
            Ingrediente.SALSA,
            self._sample_salsa_usada(),
            self._sample_aplicar_salsa(),
            pedido,
        )
        yield from self._consumir_y_aplicar(
            Ingrediente.QUESO,
            self._sample_queso_usado(),
            self._sample_aplicar_queso(),
            pedido,
        )

        if pizza.tipo in (TipoPizza.PEPPERONI, TipoPizza.TODAS_LAS_CARNES):
            yield from self._consumir_y_aplicar(
                Ingrediente.PEPPERONI,
                self._sample_pepperoni_usado(),
                self._sample_aplicar_pepperoni(),
                pedido,
            )
        if pizza.tipo is TipoPizza.TODAS_LAS_CARNES:
            yield from self._consumir_y_aplicar(
                Ingrediente.MIX_CARNES,
                self._sample_mix_usado(),
                self._sample_aplicar_mix(),
                pedido,
            )

    def _consumir_y_aplicar(
        self,
        ingrediente: Ingrediente,
        cantidad: float,
        tiempo_aplicacion: float,
        pedido: Pedido,
    ):
        assert self.env is not None
        prioridad = 0 if pedido.tipo_cliente is TipoCliente.PREMIUM else 1
        restante = max(float(cantidad), 0.0)
        if restante == 0.0:
            yield self.env.timeout(tiempo_aplicacion)
            return

        capacidad = CAPACIDAD_STOCK[ingrediente]
        # Maneja consumos que pueden requerir más que una carga completa de stock.
        while restante > 0.0:
            requerido = min(restante, capacidad)
            yield from self._asegurar_stock(
                ingrediente,
                requerido,
                prioridad,
                en_preparacion=True,
            )
            disponible = min(requerido, self.stock_actual[ingrediente])
            self.stock_actual[ingrediente] -= disponible
            restante = max(restante - disponible, 0.0)
        yield self.env.timeout(tiempo_aplicacion)

    def _gestion_despacho(self, pedido: Pedido):
        assert self.env is not None and self.repartidores is not None

        prioridad = 0 if pedido.tipo_cliente is TipoCliente.PREMIUM else 1
        with self.repartidores.request(priority=prioridad) as req_rep:
            yield req_rep
            self._repartidor_cambio(+1, self.env.now)
            try:
                self._log_evento(
                    f"Repartidor asignado al pedido {pedido.tipo_cliente.value} (ID:{pedido.id}).",
                    self.env.now,
                )
                tiempo_ida = self._sample_despacho(self.env.now)
                yield self.env.timeout(tiempo_ida)
                pedido.tiempo_entrega = self.env.now
                self._log_evento(
                    f"Pedido entregado {pedido.tipo_cliente.value} (ID:{pedido.id}).",
                    self.env.now,
                )
                tiempo_vuelta = self._sample_despacho(self.env.now)
                yield self.env.timeout(tiempo_vuelta)
                self._registrar_fin_repartidor(self.env.now)
            finally:
                self._repartidor_cambio(-1, self.env.now)

    def _registrar_pedido_entregado(self, pedido: Pedido):
        assert self.estadisticas is not None and pedido.tiempo_entrega is not None
        tipo = pedido.tipo_cliente
        self.estadisticas.pedidos_procesados_por_tipo[tipo] += 1

        duracion = pedido.tiempo_entrega - pedido.tiempo_llamada_fin
        self.estadisticas.tiempo_total_procesamiento_por_tipo[tipo] += duracion

        tardio = duracion > SLA_MIN
        precio_total = sum(PRECIOS_POR_PIZZA[p.tipo] for p in pedido.pizzas)
        # Si el pedido llega tarde, no se cobra al cliente (ingreso $0)
        if not tardio:
            self.estadisticas.ingresos += precio_total

        registro = RegistroPedido(
            tipo_cliente=pedido.tipo_cliente,
            tipo_dia=self._tipo_dia_por_tiempo(pedido.tiempo_llamada_fin),
            tardio=tardio,
            duracion=duracion,
        )
        self.historial_pedidos.append(registro)

        if tardio:
            self.estadisticas.pedidos_tardios_por_tipo[tipo] += 1
            if tipo is TipoCliente.PREMIUM:
                regalo = REGALO_PREMIUM_FACTOR * precio_total
                self.estadisticas.costo_regalos += regalo

        self._log_evento(
            f"Pedido procesado {tipo.value} (ID:{pedido.id}) en {duracion:.1f} minutos.",
            pedido.tiempo_entrega,
        )

    # ------------------------------------------------------------------ #
    # Gestión de inventario                                             #
    # ------------------------------------------------------------------ #

    def _asegurar_stock(
        self,
        ingrediente: Ingrediente,
        cantidad: float,
        prioridad: int,
        en_preparacion: bool = False,
    ):
        assert self.env is not None and self.empleados is not None

        intentos = 0
        while self.stock_actual[ingrediente] < cantidad:
            intentos += 1
            if self.debug and intentos % 5 == 0:
                tiempo_actual = self.env.now if self.env is not None else float("nan")
                self._debug(
                    "Reposición necesaria para {ingrediente} - intento {intento}, "
                    "stock={stock:.2f}, requerido={requerido:.2f}, t={tiempo:.2f}".format(
                        ingrediente=ingrediente.value,
                        intento=intentos,
                        stock=self.stock_actual[ingrediente],
                        requerido=cantidad,
                        tiempo=tiempo_actual,
                    )
                )
            yield from self._reponer_ingrediente(
                ingrediente, prioridad, en_preparacion=en_preparacion
            )

    def _control_periodico_stock(self, ingrediente: Ingrediente):
        assert self.env is not None
        intervalo = INTERVALOS_REVISION[ingrediente]
        iteraciones = 0
        while True:
            iteraciones += 1
            # Esperar 'intervalo' minutos de operación (ventanas donde hay empleados trabajando)
            restante = intervalo
            while restante > 0:
                if self.env.now >= self.duracion_maxima:
                    return
                dia = int(self.env.now // MINUTOS_POR_DIA)
                inicio = self._inicio_turno_absoluto(dia)
                fin = self._fin_turno_absoluto(dia)
                # Si estamos antes del inicio de jornada, saltar al inicio (no cuenta como operación)
                if self.env.now < inicio:
                    yield self.env.timeout(min(inicio - self.env.now, self.duracion_maxima - self.env.now))
                    continue
                # Si estamos después del fin de jornada, saltar al inicio del día siguiente
                if self.env.now >= fin:
                    prox_inicio = self._inicio_turno_absoluto(dia + 1)
                    yield self.env.timeout(min(prox_inicio - self.env.now, self.duracion_maxima - self.env.now))
                    continue
                # Estamos dentro de jornada: consumir el menor entre lo que falta y lo que queda de jornada
                disponible = min(restante, fin - self.env.now, self.duracion_maxima - self.env.now)
                if disponible <= 0:
                    return
                yield self.env.timeout(disponible)
                restante -= disponible

            if self.env.now >= self.duracion_maxima:
                return
            if self.stock_actual[ingrediente] <= UMBRAL_STOCK[ingrediente]:
                if self.reponiendo[ingrediente]:
                    continue
                if (
                    self.empleados is not None
                    and self.empleados.count >= self.empleados.capacity
                ):
                    continue
                yield from self._reponer_ingrediente(
                    ingrediente,
                    prioridad=2,
                    en_preparacion=False,
                    permitir_espera=False,
                )

    def _reponer_ingrediente(
        self,
        ingrediente: Ingrediente,
        prioridad: int,
        en_preparacion: bool,
        permitir_espera: bool = True,
    ):
        assert self.env is not None and self.empleados is not None

        # Espera pasiva si ya existe una reposición en curso.
        espera_iter = 0
        while self.reponiendo[ingrediente]:
            espera_iter += 1
            if self.debug and espera_iter % 50 == 0:
                tiempo_actual = self.env.now if self.env is not None else float("nan")
                self._debug(
                    "Esperando reposición activa de {ingrediente}: "
                    "iter {iteracion}, t={tiempo:.2f}".format(
                        ingrediente=ingrediente.value,
                        iteracion=espera_iter,
                        tiempo=tiempo_actual,
                    )
                )
            yield self.env.timeout(0.1)

        if en_preparacion:
            self.reponiendo[ingrediente] = True
            try:
                yield from self._ejecutar_reposicion(ingrediente, en_preparacion=True)
            finally:
                self.reponiendo[ingrediente] = False
            return

        req = None
        while True:
            req = self.empleados.request(priority=prioridad)
            if permitir_espera:
                yield req
            else:
                resultado = yield req | self.env.timeout(0)
                if req not in resultado:
                    req.cancel()
                    return
            self._empleado_cambio(+1, self.env.now)
            if self.reponiendo[ingrediente]:
                # Otro proceso comenzó la reposición mientras esperábamos.
                self._empleado_cambio(-1, self.env.now)
                self.empleados.release(req)
                req = None
                espera_iter = 0
                while self.reponiendo[ingrediente]:
                    espera_iter += 1
                    if self.debug and espera_iter % 50 == 0:
                        tiempo_actual = self.env.now if self.env is not None else float("nan")
                        self._debug(
                            "Reposición en paralelo para {ingrediente}; "
                            "espera iter {iteracion}, t={tiempo:.2f}".format(
                                ingrediente=ingrediente.value,
                                iteracion=espera_iter,
                                tiempo=tiempo_actual,
                            )
                        )
                    yield self.env.timeout(0.1)
                self._registrar_fin_empleado(self.env.now)
                continue

            self.reponiendo[ingrediente] = True
            try:
                yield from self._ejecutar_reposicion(ingrediente, en_preparacion=False)
            finally:
                self._empleado_cambio(-1, self.env.now)
                self.empleados.release(req)
                self._registrar_fin_empleado(self.env.now)
                self.reponiendo[ingrediente] = False
            break

    def _ejecutar_reposicion(self, ingrediente: Ingrediente, en_preparacion: bool):
        tiempo_reposicion = self._tiempo_reposicion(ingrediente)
        if self.debug:
            self._debug(
                "Reposición {ingrediente} inicia: t={tiempo:.2f}, "
                "duración={duracion:.2f}, en_preparacion={en_preparacion}".format(
                    ingrediente=ingrediente.value,
                    tiempo=self.env.now if self.env is not None else float("nan"),
                    duracion=tiempo_reposicion,
                    en_preparacion=en_preparacion,
                )
            )
        self._log_evento(
            f"Comienza reposición de {ingrediente.value.lower()}.",
            self.env.now,
        )
        yield self.env.timeout(tiempo_reposicion)
        self.stock_actual[ingrediente] = CAPACIDAD_STOCK[ingrediente]
        if self.debug:
            self._debug(
                "Reposición {ingrediente} completa: t={tiempo:.2f}".format(
                    ingrediente=ingrediente.value,
                    tiempo=self.env.now if self.env is not None else float("nan"),
                )
            )
        self._log_evento(
            f"Reposición de {ingrediente.value.lower()} completada.",
            self.env.now,
        )

    def _tiempo_reposicion(self, ingrediente: Ingrediente) -> float:
        if ingrediente is Ingrediente.SALSA:
            return self._sample_reposicion_salsa()
        if ingrediente is Ingrediente.QUESO:
            return self._sample_reposicion_queso()
        if ingrediente is Ingrediente.PEPPERONI:
            return self._sample_reposicion_pepperoni()
        return self._sample_reposicion_mix()

    def _acumular_intervalo_extra(
        self,
        inicio: float,
        fin: float,
        cantidad: int,
        acumulador: List[float],
    ) -> None:
        if cantidad <= 0 or fin <= inicio:
            return
        while inicio < fin:
            dia = int(inicio // MINUTOS_POR_DIA)
            cierre = self._fin_turno_absoluto(dia)
            limite = min(fin, (dia + 1) * MINUTOS_POR_DIA)
            if dia >= len(acumulador):
                acumulador.extend([0.0] * (dia - len(acumulador) + 1))
            extra_inicio = max(inicio, cierre)
            if limite > extra_inicio:
                acumulador[dia] += cantidad * (limite - extra_inicio)
            inicio = limite

    def _actualizar_extra_empleados(self, tiempo: float) -> None:
        self._acumular_intervalo_extra(
            self._ultimo_tiempo_empleados_activos,
            tiempo,
            self._empleados_activos,
            self._extra_empleados,
        )
        self._ultimo_tiempo_empleados_activos = tiempo

    def _actualizar_extra_repartidores(self, tiempo: float) -> None:
        self._acumular_intervalo_extra(
            self._ultimo_tiempo_repartidores_activos,
            tiempo,
            self._repartidores_activos,
            self._extra_repartidores,
        )
        self._ultimo_tiempo_repartidores_activos = tiempo

    def _empleado_cambio(self, delta: int, tiempo: float) -> None:
        self._actualizar_extra_empleados(tiempo)
        self._empleados_activos += delta
        if self._empleados_activos < 0:
            raise RuntimeError("Conteo de empleados activo negativo")

    def _repartidor_cambio(self, delta: int, tiempo: float) -> None:
        self._actualizar_extra_repartidores(tiempo)
        self._repartidores_activos += delta
        if self._repartidores_activos < 0:
            raise RuntimeError("Conteo de repartidores activo negativo")

    # ------------------------------------------------------------------ #
    # Funciones de apoyo                                                #
    # ------------------------------------------------------------------ #

    def _debug(self, mensaje: str) -> None:
        if self.debug:
            print(f"[DEBUG Simulador] {mensaje}")

    def _log_evento(self, mensaje: str, tiempo: float) -> None:
        if not self.log_config.en_ventana(tiempo) or self._archivo_log is None:
            return
        etiqueta = self._formatear_tiempo(tiempo)
        self._archivo_log.write(f"[{etiqueta}] {mensaje}\n")

    def _formatear_tiempo(self, tiempo: float) -> str:
        dia_indice = int(tiempo // MINUTOS_POR_DIA)
        hora_total = tiempo % MINUTOS_POR_DIA
        hora = int(hora_total // MINUTOS_POR_HORA)
        minuto = int(hora_total % MINUTOS_POR_HORA)
        if dia_indice < len(DIAS_SEMANA):
            dia = DIAS_SEMANA[dia_indice]
        else:
            dia = f"Día{dia_indice}"
        return f"{dia}-{hora:02d}:{minuto:02d}"

    def _mensaje_pedido(self, pedido: Pedido, prefijo: str) -> str:
        tipos = ", ".join(p.tipo.value for p in pedido.pizzas)
        return (
            f"{prefijo} {pedido.tipo_cliente.value} (ID:{pedido.id}) recibido. "
            f"Pizzas: {len(pedido.pizzas)}. Tipos: [{tipos}]."
        )

    def _costo_pizza(self, pizza: Pizza) -> float:
        return PRECIOS_POR_PIZZA[pizza.tipo] * PRECIO_COSTO_FACTOR

    def _inicio_turno_absoluto(self, dia: int) -> float:
        return dia * MINUTOS_POR_DIA + 10 * MINUTOS_POR_HORA

    def _fin_turno_absoluto(self, dia: int) -> float:
        if self._es_fin_de_semana_por_indice(dia):
            return dia * MINUTOS_POR_DIA + 25 * MINUTOS_POR_HORA
        return dia * MINUTOS_POR_DIA + 23 * MINUTOS_POR_HORA

    def _tipo_dia_por_tiempo(self, tiempo: float) -> str:
        return "fin" if self._es_fin_de_semana_por_tiempo(tiempo) else "semana"

    def _calcular_costos_personal(self) -> None:
        assert self.estadisticas is not None
        for dia in range(self.dias_simulacion):
            inicio = self._inicio_turno_absoluto(dia)
            fin = self._fin_turno_absoluto(dia)
            duracion = fin - inicio

            base_empleados = NUM_EMPLEADOS * (duracion / MINUTOS_POR_HORA) * SUELDO_EMPLEADO_HORA
            base_repartidores = NUM_REPARTIDORES * (duracion / MINUTOS_POR_HORA) * SUELDO_REPARTIDOR_HORA
            self.estadisticas.costo_base_empleados += base_empleados
            self.estadisticas.costo_base_repartidores += base_repartidores

            extra_emp = self._extra_empleados[dia] if dia < len(self._extra_empleados) else 0.0
            if extra_emp > 0.0:
                self.estadisticas.costo_extra_empleados += (
                    (extra_emp / MINUTOS_POR_HORA)
                    * SUELDO_EMPLEADO_HORA
                    * BONO_HE
                )

            extra_rep = (
                self._extra_repartidores[dia] if dia < len(self._extra_repartidores) else 0.0
            )
            if extra_rep > 0.0:
                self.estadisticas.costo_extra_repartidores += (
                    (extra_rep / MINUTOS_POR_HORA)
                    * SUELDO_REPARTIDOR_HORA
                    * BONO_HE
                )

    def _registrar_fin_empleado(self, tiempo: float) -> None:
        dia = int(tiempo // MINUTOS_POR_DIA)
        if dia >= len(self.ultimo_evento_empleado):
            self.ultimo_evento_empleado.extend(
                [self._inicio_turno_absoluto(dia)] * (dia - len(self.ultimo_evento_empleado) + 1)
            )
        self.ultimo_evento_empleado[dia] = max(self.ultimo_evento_empleado[dia], tiempo)

    def _registrar_fin_repartidor(self, tiempo: float) -> None:
        dia = int(tiempo // MINUTOS_POR_DIA)
        if dia >= len(self.ultimo_evento_repartidor):
            self.ultimo_evento_repartidor.extend(
                [self._inicio_turno_absoluto(dia)] * (dia - len(self.ultimo_evento_repartidor) + 1)
            )
        self.ultimo_evento_repartidor[dia] = max(
            self.ultimo_evento_repartidor[dia], tiempo
        )

    def _ventana_log_por_defecto(self) -> Tuple[float, float]:
        domingo = 6 * MINUTOS_POR_DIA + 10 * MINUTOS_POR_HORA
        lunes_fin = 7 * MINUTOS_POR_DIA + 23 * MINUTOS_POR_HORA
        return domingo, lunes_fin

    def _esta_en_horario_llamadas(self, tiempo: float) -> bool:
        minuto_dia = tiempo % MINUTOS_POR_DIA
        apertura = 10 * MINUTOS_POR_HORA
        if self._es_fin_de_semana_por_tiempo(tiempo):
            cierre = 24 * MINUTOS_POR_HORA
        else:
            cierre = 22 * MINUTOS_POR_HORA
        return apertura <= minuto_dia < cierre

    def _siguiente_apertura(self, tiempo: float) -> Optional[float]:
        dia = int(tiempo // MINUTOS_POR_DIA)
        if dia >= self.dias_simulacion:
            return None
        siguiente_dia = dia if tiempo % MINUTOS_POR_DIA < 10 * MINUTOS_POR_HORA else dia + 1
        if siguiente_dia >= self.dias_simulacion:
            return None
        return self._inicio_turno_absoluto(siguiente_dia)

    def _siguiente_bloque(self, tiempo: float) -> Optional[float]:
        if tiempo >= self.duracion_maxima:
            return None
        hora_actual = int((tiempo % MINUTOS_POR_DIA) // MINUTOS_POR_HORA)
        siguiente_hora = hora_actual + 1
        return math.floor(tiempo / MINUTOS_POR_DIA) * MINUTOS_POR_DIA + siguiente_hora * MINUTOS_POR_HORA

    def _es_fin_de_semana_por_tiempo(self, tiempo: float) -> bool:
        dia = int(tiempo // MINUTOS_POR_DIA)
        return self._es_fin_de_semana_por_indice(dia)

    @staticmethod
    def _es_fin_de_semana_por_indice(dia: int) -> bool:
        return dia % 7 in (5, 6)

    def obtener_historial_pedidos(self) -> List[RegistroPedido]:
        return list(self.historial_pedidos)


def simular_replicas(
    repeticiones: int,
    semilla_base: int = 2133,
    generar_log: bool = False,
    ruta_log: Optional[Path | str] = None,
) -> List[EstadisticasReplica]:
    resultados: List[EstadisticasReplica] = []
    for indice in range(repeticiones):
        simulador = SimuladorPizzeria()
        activar_log = generar_log and indice == 0
        resultado = simulador.simular(
            semilla=semilla_base + indice,
            generar_log=activar_log,
            ruta_log=ruta_log,
        )
        resultados.append(resultado)
    return resultados


if __name__ == "__main__":
    simulador = SimuladorPizzeria()
    estadisticas = simulador.simular(semilla=777, generar_log=False)

    print("=== Resumen de la réplica ===")
    print(f"Llamadas recibidas: {estadisticas.llamadas_totales}")
    print(
        f"Proporción perdidas: {estadisticas.proporcion_llamadas_perdidas():.3f} "
        f"(perdidas={estadisticas.llamadas_perdidas})"
    )
    for tipo in TipoCliente:
        print(
            f"{tipo.value}: pedidos={estadisticas.pedidos_procesados_por_tipo[tipo]}, "
            f"tardíos={estadisticas.pedidos_tardios_por_tipo[tipo]}, "
            f"pr_tardíos={estadisticas.proporcion_tardios(tipo):.3f}, "
            f"t_proc_promedio={estadisticas.tiempo_promedio_procesamiento(tipo):.2f} min"
        )
    print(f"Ingresos: ${estadisticas.ingresos:,.0f}")
    print(f"Costo total: ${estadisticas.costo_total():,.0f}")
    print(f"Utilidad: ${estadisticas.utilidad():,.0f}")
