#Parte 2: Análisis de proceso de llegada

#Ítem A:  

#Se pide verificar mediante test de hipótesis que los tiempos de llegada para todos los días
#de un mismo tipo provienen de la misma distribución.

#Lo que haremos será discretizar el tiempo en horas, construir tabla de hora por día, evitar los nulos, y reportar valores obtenidos. 

#Importamos lo necesario 
import csv #Para leer de manera correcta
from collections import defaultdict #para creación de dicc
from scipy.stats import chi2_contingency #para el uso de chi - cuadrado


#Comenzamos definiendo las bases a utilizar para resolver
RUTA = "DatosInput/llamadas_recibidas.csv" #Usamos datos dados y subidos
DIAS_SEMANA = ["LUNES", "MARTES", "MIERCOLES", "JUEVES", "VIERNES"] #Grupo 1
DIAS_FIN_SEMANA = ["SABADO", "DOMINGO"] #Grupo 2
ALPHA = 0.05

# Creamos diccionario por hora por dia para llevar conteo 
conteo = defaultdict(lambda: defaultdict(int))

#Leemos y extraemos hora 
#Analizamos cuántas llamadas hubo para cada hora y cada día

with open(RUTA, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f) #Para leer csv
    for row in reader:
        dia = row["DIA"].strip()
        #Extraemos hora
        hora = int(row["TIEMPO"].split(":")[0])
        conteo[hora][dia] += 1

#Creamos función que usa chi - cuadrado
#Llevamos tabla armada de hora por día según grupo y así tenemois los datos de la manera más ordenada posibl

def chi2_por_grupo(dias_grupo, etiqueta):
    #Vamos recolectando horas con alguna llamada en el grupo (usamos horas útiles)
    horas = sorted(h for h in conteo if sum(conteo[h][d] for d in dias_grupo) > 0)
    if not horas:
        print(f"{etiqueta}: no hay datos.")
        return

    #Según cada hora recolectamos info de manera ordenada
    vistas = []
    for h in horas:
        fila = [conteo[h][d] for d in dias_grupo]
        vistas.append(fila)

    # Aplicamos chicuadrado habiendo definido los parámetros necesarios
    chi2, p, dof, _ = chi2_contingency(vistas)

    #De esta forma podemos imprimir lo necesario de manera ordenada
    #Nos permite verificar lo pedido

    print(f"=== {etiqueta} ===") #Dividido por grupo
    print("Horas usadas:", horas)
    print("Días:", dias_grupo)
    #Por último verificación de hipótesis e impresión de parámetros asociados
    print(f"chi2={chi2:.4f}, gl={dof}, p={p:.6f} -> Rechaza H0 @0.05?: {p < ALPHA}") 
    print()

print("Item A: ")
# DÍAS DE SEMANA (L–V)
chi2_por_grupo(DIAS_SEMANA, "DÍAS DE SEMANA (L–V)")

# FINES DE SEMANA (S–D)
chi2_por_grupo(DIAS_FIN_SEMANA, "FINES DE SEMANA (S–D)")

#Ítem B:
#Ya definimos la base en el ítem anterior, seguimos mismo hilo y poarámetros definidos
#Se pide verificar con test de hip´otesis que los tiempos de llegada para días de diferente
 #tipo provienen de diferentes distribuciones.

#Lo que haremos será definir el tipo de días, por cada uno llevar conteo de horas, eliminar no llamadas, por último obtener valores. 

# Para un tipo filtramos las llamadas por hora
horas_b = sorted(h for h in conteo if sum(conteo[h][d] for d in DIAS_SEMANA + DIAS_FIN_SEMANA) > 0)

#Ordenamos de manera que hora x tipo quede dividido 
tabla_orden = []
for h in horas_b:
    lv = sum(conteo[h][d] for d in DIAS_SEMANA)
    sd = sum(conteo[h][d] for d in DIAS_FIN_SEMANA)
    if lv + sd > 0:
        tabla_orden.append([lv, sd])

#Aplicamos chi cuadrado
chi2_b, p_b, dof_b, _ = chi2_contingency(tabla_orden)

print("Item B: ")
#Imprimimos lo hecho de forma que se compruebe lo que se pide verificar
print("=== Comparación ENTRE TIPOS (L–V vs S–D) ===")
print("Horas usadas:", horas_b)
#Resultados de test: 
print(f"chi2={chi2_b:.4f}, gl={dof_b}, p={p_b:.6e} -> Rechaza H0 @0.05?: {p_b < ALPHA}")

#Ítem C:

#Se pide que para cada tipo de día, verificar mediante test de hipótesis que la cantidad de
# llamadas recibidas en un día distribuye Poisson y estimar la tasa correspondiente

#Lo que hacemos será contar llamadas por día, estimar lamda, aplicar chi cuadrado y finalmente reportar e imprimir resultados
#Hacemos de manera separada por tipo de día

#Comenzamos con importación correspondiente
from collections import Counter #Para llevar conteo
from scipy.stats import poisson, chi2 #Para uso de Poisson y chi - cuadrado

#Debemos convertir horas a segundos para analizar casos de tiempo retrocediendo (día anterior)
def convertir_a_segundos(texto_hora):
    horas, minutos, segundos = map(int, texto_hora.split(":"))
    return horas*3600 + minutos*60 + segundos

# Separamos según tipo de día
# Llevamos conteo de llamadas por día 

conteos_semana, conteos_finsemana = [], [] #Conteos de llamadas
with open(RUTA, newline="", encoding="utf-8") as archivo: #Se lee por fila
    lector = csv.DictReader(archivo)
    dia_anterior, segundos_anteriores, llamadas, tipo_dia = None, -1, 0, None
    for fila in lector: #Vamos por fila extrayendo nombre y día 
        #Va detectando caso de que haya un nuevo día 
        dia = fila["DIA"].strip()
        segundos = convertir_a_segundos(fila["TIEMPO"].strip())
        if dia != dia_anterior or segundos < segundos_anteriores:
            if dia_anterior is not None:
                if tipo_dia == "L-V": conteos_semana.append(llamadas)
                else: conteos_finsemana.append(llamadas)
            tipo_dia = "L-V" if dia in DIAS_SEMANA else "S-D"
            llamadas = 0
        llamadas += 1
        dia_anterior, segundos_anteriores = dia, segundos
    if dia_anterior is not None:
        if tipo_dia == "L-V": conteos_semana.append(llamadas)
        else: conteos_finsemana.append(llamadas)
    #En caso de que se detecte nuevo día se cierra conteo y se guarda el último día

#Ya con lo anterior tenemos conteos de llamadas por tipo y división respectiva necesaria para trabajar
#Procedemos a estimar lamda y aplicar uso de chi - cuadrado para test de hipótesis

def prueba_poisson(conteos):
    numero_dias = len(conteos)
    tasa = sum(conteos)/numero_dias #Estimamos lamda como maximo verosimilitud
    frecuencias = Counter(conteos) #Se lleva conteo de cuantos dias tienen cada numero de llamadas 
    rango = range(min(frecuencias), max(frecuencias)+1)
    observados = [frecuencias.get(k,0) for k in rango]
    esperados = [numero_dias*poisson.pmf(k,tasa) for k in rango] #Sin lamda no hay esperados obviamente 
    grupos_obs, grupos_esp, acum_obs, acum_esp = [], [], 0.0, 0.0

    #Se van sumando hasta que esperado acumulado es mayor o = a 5
    #Se busca que todos tengan esperados razonables 
    for o,e in zip(observados,esperados):
        acum_obs += o; acum_esp += e
        if acum_esp >= 5:
            grupos_obs.append(acum_obs); grupos_esp.append(acum_esp)
            acum_obs = acum_esp = 0.0
    if acum_esp > 0:
        if grupos_obs: grupos_obs[-1]+=acum_obs; grupos_esp[-1]+=acum_esp
        else: grupos_obs,grupos_esp=[acum_obs],[acum_esp]
    chi_cuadrado = sum((o-e)**2/e for o,e in zip(grupos_obs,grupos_esp) if e>0)
    grados_libertad = max(len(grupos_obs)-2,1) #Se resta por restricción de suma y por estimación de lamda 
    valor_p = chi2.sf(chi_cuadrado, grados_libertad) #de esto depende la decisión y análisis de resultados 
    return tasa, chi_cuadrado, grados_libertad, valor_p, numero_dias

print("Item C: ")
# Imprimimos de manera ordenada que nos permita verifivcar resultados y hacer análisis 
tasa_semana, chi_semana, gl_semana, p_semana, n_semana = prueba_poisson(conteos_semana)
print("\n=== DÍAS DE SEMANA (L-V) ===")
print(f"Días={n_semana}, λ̂={tasa_semana:.4f}, chi²={chi_semana:.4f}, gl={gl_semana}, p={p_semana:.6f} -> Rechaza H0?: {p_semana<ALPHA}")

tasa_finsemana, chi_finsemana, gl_finsemana, p_finsemana, n_finsemana = prueba_poisson(conteos_finsemana)
print("\n=== FINES DE SEMANA (S-D) ===")
print(f"Días={n_finsemana}, λ̂={tasa_finsemana:.4f}, chi²={chi_finsemana:.4f}, gl={gl_finsemana}, p={p_finsemana:.6f} -> Rechaza H0?: {p_finsemana<ALPHA}")

#Ítem D: 

#Se pide verificar mediante test de hipótesis que el proceso de llegada para cada tipo de
 #día no es un proceso Poisson homogéneo.

#Comenzamos creando función que vaya comprobando homogeneidad
def prueba_homogeneidad_por_hora(dias_grupo, etiqueta):
    #Usamos horas validas, usamos dicc de conteo de items pasados 
    #Se vcan sumando al conteo las llamadas del día por tipo
    horas_usadas = sorted(h for h in conteo if sum(conteo[h][d] for d in dias_grupo) > 0)
    if not horas_usadas:
        print(f"{etiqueta}: sin datos.")
        return

    # Vamos sumando sobre días del grupo los observados por día
    observados = [sum(conteo[h][d] for d in dias_grupo) for h in horas_usadas]
    total = sum(observados)

    #Ahora lo hacemos con los esperados 
    esperados = [total / len(horas_usadas)] * len(horas_usadas)

    # Aplicamos chi - cuadrado y sacamos p para llevar a cabo test de hipótesis
    # Recordamos que si p < grado de significancia, se rechaza H0
    chi_cuadrado = sum((o - e) ** 2 / e for o, e in zip(observados, esperados) if e > 0)
    grados_libertad = max(len(horas_usadas) - 1, 1)
    valor_p = chi2.sf(chi_cuadrado, grados_libertad)

    # Imprimios de manera ordenada, recordamos que se divide por tipo de día / grupo 
    print(f"\n=== {etiqueta} ===")
    print("Horas usadas:", horas_usadas)
    print("Observados por hora:", observados)
    print(f"chi²={chi_cuadrado:.4f}, gl={grados_libertad}, p={valor_p:.6e} -> Rechaza H0 @0.05?: {valor_p < ALPHA}")
    print()

print("Item D: ")
# Ejecutamos por tipo de manera separada 
prueba_homogeneidad_por_hora(DIAS_SEMANA, "DÍAS DE SEMANA (L–V)")
prueba_homogeneidad_por_hora(DIAS_FIN_SEMANA, "FINES DE SEMANA (S–D)")

#Ítem E: 

#Se pide Verificar mediante test de hipótesis que el proceso de llegada por hora para un
# mismo tipo de día si es un proceso Poisson homogéneo, y estimar tasa correspondiente,
# se mide como el número de llamadas por hora.

# Comenzamos acumulando y ordenando por cada día y tipo de este un conteo por hora como dicc

dias = []
with open(RUTA, newline="", encoding="utf-8") as archivo:
    lector = csv.DictReader(archivo)
    dia_anterior, segundos_anteriores = None, -1
    tipo_actual = None
    conteos_por_hora = defaultdict(int)

# Función va leyendo y separando por día de manera respectiva 
    for fila in lector:
        dia = fila["DIA"].strip()
        tiempo = fila["TIEMPO"].strip()
        segundos = convertir_a_segundos(tiempo)
        hora = int(tiempo.split(":")[0])

        # Va detectando nuevo día detectando tipo y guardando dia anterior, reseteando conteo 
        if (dia != dia_anterior) or (segundos < segundos_anteriores):
            if dia_anterior is not None:
                dias.append({"tipo": tipo_actual, "conteos": dict(conteos_por_hora)})
            tipo_actual = "L-V" if dia in DIAS_SEMANA else "S-D"
            conteos_por_hora = defaultdict(int)

 #Trabajamos con intervalo definido de horas de dia 
        if 10 <= hora <= 23:
            conteos_por_hora[hora] += 1

        dia_anterior, segundos_anteriores = dia, segundos #Para seguir con iteración que viene 

    # Guardar el último día que queda abierto 
    if dia_anterior is not None:
        dias.append({"tipo": tipo_actual, "conteos": dict(conteos_por_hora)})

#  Muestra de conteos de misma hora en diferentes días
def prueba_poisson_por_hora(conteos_por_dia):
    cantidad_dias = len(conteos_por_dia)
    if cantidad_dias <= 1:
        return None  # muestra insuficiente
    tasa_estimada = sum(conteos_por_dia) / cantidad_dias  # Estimamos lambda como MLE de poisson
    #Se hace histograma y calculamos esperados 
    frecuencias = Counter(conteos_por_dia)
    valores = range(min(frecuencias), max(frecuencias) + 1)
    O = [frecuencias.get(v, 0) for v in valores]
    E = [cantidad_dias * poisson.pmf(v, tasa_estimada) for v in valores]

    # Para hacer valido test de ajuste se agrupa en categorias que cumplan con E > o = a 5
    observados_agrupados, esperados_agrupados = [], []
    acumulado_observado = acumulado_esperado = 0.0
    for o, e in zip(O, E):
        acumulado_observado += o
        acumulado_esperado += e
        if acumulado_esperado >= 5:
            observados_agrupados.append(acumulado_observado)
            esperados_agrupados.append(acumulado_esperado)
            acumulado_observado = acumulado_esperado = 0.0
    if acumulado_esperado > 0:
        if observados_agrupados:
            observados_agrupados[-1] += acumulado_observado
            esperados_agrupados[-1] += acumulado_esperado
        else:
            observados_agrupados, esperados_agrupados = [acumulado_observado], [acumulado_esperado]

# Se hace el calculo de los parametros pedidos de la manera que se explicó en informe a base del enunciado 
    chi_cuadrado = sum((o - e)**2 / e for o, e in zip(observados_agrupados, esperados_agrupados) if e > 0)
    grados_libertad = max(len(observados_agrupados) - 2, 1)  # -1 por suma fija; -1 por λ estimado
    valor_p = chi2.sf(chi_cuadrado, grados_libertad)
    return tasa_estimada, chi_cuadrado, grados_libertad, valor_p, cantidad_dias

# Se saca muestra de conteos , se saltan hotras sin datos 
def ejecutar_item_e_para_tipo(nombre_tipo, alpha):
    for hora in range(10, 24):
        conteos = [d["conteos"].get(hora, 0) for d in dias if d["tipo"] == nombre_tipo]
        if not conteos or sum(conteos) == 0:
            continue  
        # Si muestra es suficiente se imprime lo que pide el enunciado 
        resultado = prueba_poisson_por_hora(conteos)
        if resultado is None:
            continue
        tasa_h, chi_h, gl_h, p_h, numero_dias = resultado
        print(f"{nombre_tipo} - Hora {hora:02d}: Días={numero_dias}, lambda_h={tasa_h:.3f}, chi2={chi_h:.3f}, gl={gl_h}, p={p_h:.3e}, Rechaza_H0={p_h < alpha}")

print("Item E: ")

#Ejecutamos por separado para cada tipo de día. 
ejecutar_item_e_para_tipo("L-V", ALPHA)
ejecutar_item_e_para_tipo("S-D", ALPHA)


#Fín, Muchas gracias!