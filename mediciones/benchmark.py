"""Benchmark de EngineSearch-Core (E2: medición inicial controlada).

Qué hace, en este orden, para cada escala de cada familia:
  1. Genera el corpus con datos/generador_corpus.py (semilla fija) y lo
     escribe en una carpeta temporal.
  2. COMPRUEBA QUE LAS SALIDAS SON IGUALES antes de medir velocidad: AVL,
     hash y bloom_hash devuelven exactamente lo mismo en todas las
     consultas; la búsqueda lineal coincide en una muestra; Counting Sort
     coincide con el oráculo sorted. Si algo difiere, el programa se
     detiene con un error: no tiene sentido comparar tiempos de resultados
     distintos.
  3. Mide por separado (cada caso con 1 corrida de calentamiento y luego
     `repeticiones` corridas cronometradas con time.perf_counter_ns):
       construcción: carga del CSV, índice, AVL, hash, Bloom
       localización de claves (sin copiar los r identificadores):
           AVL, hash y bloom_hash, con consultas presentes, ausentes y
           frecuentes (las palabras más repetidas; listas largas)
       materialización: copiar los r identificadores de un posteo
       búsqueda lineal (en una muestra pequeña: es Θ(T) por consulta)
       ranking: preparación (in-order del AVL), Counting Sort, el oráculo
           sorted y el corte top_k
  4. Mide la memoria aparte con tracemalloc (una corrida distinta: el
     rastreo vuelve todo más lento y no se mezcla con los tiempos).
     tracemalloc solo registra asignaciones de Python, no toda la memoria
     del proceso.

No se imprime ni se dibuja nada dentro de los lazos cronometrados.
Se informa la mediana y el rango intercuartílico (IQR) de las corridas.
Tiempos de construcción y ranking en milisegundos; consultas en
nanosegundos POR CONSULTA (tiempo del lazo entre el número de consultas).
Una medición describe esta máquina y esta corrida: no es una cota
asintótica.

Uso (desde la raíz del proyecto):
    py mediciones/benchmark.py --familias A --docs 500,2000,5000 ^
        --semilla 2026 --repeticiones 7 --salida mediciones/resultados_E2.csv
"""

import argparse
import csv
import gc
import os
import platform
import random
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
for ruta in (str(RAIZ), str(RAIZ / "datos")):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import generador_corpus  # noqa: E402
from src.avl import ArbolAVL  # noqa: E402
from src.bloom import bloom_construir, generar_ausentes  # noqa: E402
from src.carga import cargar_documentos  # noqa: E402
from src.indice import buscar_lineal, construir_indice  # noqa: E402
from src.motor import MotorBusqueda  # noqa: E402
from src.ranking import (  # noqa: E402
    ordenar_por_frecuencia, pares_alfabeticos, ranking_referencia,
)
from src.tabla_hash import TablaHash  # noqa: E402

MIN_REPETICIONES = 7
COLUMNAS = [
    "familia", "D", "P", "V", "J", "M", "alfa", "Fmax", "semilla",
    "bloom_n", "bloom_m", "bloom_k", "etapa", "estructura", "conjunto",
    "unidad", "r_promedio", "repeticiones", "mediana", "q1", "q3", "iqr",
]


# --- Estadística y cronómetro -----------------------------------------
def resumir(muestras):
    """(mediana, q1, q3) de una lista de números."""
    mediana = statistics.median(muestras)
    if len(muestras) < 2:
        return mediana, mediana, mediana
    q1, _, q3 = statistics.quantiles(muestras, n=4, method="inclusive")
    return mediana, q1, q3


def cronometrar(funcion, repeticiones):
    """Duraciones en ns: 1 corrida de calentamiento y luego `repeticiones`."""
    funcion()                                  # calentamiento (no cuenta)
    duraciones = []
    for _ in range(repeticiones):
        gc.collect()
        gc.disable()
        try:
            inicio = time.perf_counter_ns()
            funcion()
            fin = time.perf_counter_ns()
        finally:
            gc.enable()
        duraciones.append(fin - inicio)
    return duraciones


# --- Construcción de cada estructura ----------------------------------
def construir_avl(indice):
    arbol = ArbolAVL()
    for termino, (_, ids) in indice.items():
        arbol.insertar(termino, ids)
    return arbol


def construir_hash(indice):
    tabla = TablaHash()
    for termino, (_, ids) in indice.items():
        tabla.hash_insertar(termino, ids)
    return tabla


# --- Lazos de consulta (solo localizar, sin copiar) --------------------
def _lazo_avl(arbol, consultas):
    localizar = arbol.localizar

    def lazo():
        for token in consultas:
            localizar(token)
    return lazo


def _lazo_hash(tabla, consultas):
    localizar = tabla.hash_localizar

    def lazo():
        for token in consultas:
            localizar(token)
    return lazo


def _lazo_bloom_hash(bloom, tabla, consultas):
    """Mismo flujo del motor: Bloom primero; la hash solo si dice 'quizá'."""
    podria = bloom.bloom_podria_estar
    localizar = tabla.hash_localizar

    def lazo():
        for token in consultas:
            if podria(token):
                localizar(token)
    return lazo


def _lazo_copiar(referencias):
    def lazo():
        for ref in referencias:
            list(ref)
    return lazo


def _lazo_lineal(documentos, consultas):
    def lazo():
        for token in consultas:
            buscar_lineal(documentos, token)
    return lazo


# --- Conjuntos de consultas -------------------------------------------
def elegir_presentes(vocabulario, cantidad, semilla):
    """`cantidad` términos distintos del vocabulario, elegidos con semilla."""
    azar = random.Random(semilla)
    if cantidad >= len(vocabulario):
        return list(vocabulario)
    elegidos = []
    vistos = set()
    while len(elegidos) < cantidad:
        i = int(azar.random() * len(vocabulario))
        if i not in vistos:
            vistos.add(i)
            elegidos.append(vocabulario[i])
    return elegidos


def armar_consultas(indice, cantidad, semilla):
    """{'presentes': [...], 'ausentes': [...], 'frecuentes': [...]}.

    Las consultas ya están normalizadas (letras minúsculas), así que los
    lazos cronometrados no miden normalización.
    """
    vocabulario = list(indice)
    frecuentes = sorted(indice, key=lambda t: (-indice[t][0], t))[:10]
    return {
        "presentes": elegir_presentes(vocabulario, cantidad, semilla + 1),
        "ausentes": generar_ausentes(vocabulario, cantidad, semilla + 2),
        "frecuentes": frecuentes,
    }


# --- Igualdad de salidas (antes de medir velocidad) --------------------
def comprobar_igualdad(ruta, consultas, muestra_lineal=2):
    """Lanza AssertionError si dos métodos difieren. Devuelve cuántas
    comparaciones hizo."""
    motor = MotorBusqueda()
    motor.reiniciar_corpus(ruta)
    comparaciones = 0
    for conjunto, tokens in consultas.items():
        for token in tokens:
            esperado = motor.buscar(token, "avl")
            for modo in ("hash", "bloom_hash"):
                obtenido = motor.buscar(token, modo)
                comparaciones += 1
                if obtenido != esperado:
                    raise AssertionError(
                        f"{modo} difiere de avl en {token!r} ({conjunto})")
            via_bloom = []
            if motor.bloom.bloom_podria_estar(token):
                via_bloom = list(motor.tabla.hash_localizar(token) or [])
            if via_bloom != esperado:
                raise AssertionError(f"El flujo Bloom+hash difiere en "
                                     f"{token!r}")
    muestra = (consultas["presentes"][:muestra_lineal]
               + consultas["ausentes"][:muestra_lineal]
               + consultas["frecuentes"][:1])
    for token in muestra:
        comparaciones += 1
        if motor.buscar(token, "lineal") != motor.buscar(token, "avl"):
            raise AssertionError(f"La búsqueda lineal difiere en {token!r}")
    if not motor.verificar_ranking():
        raise AssertionError("Counting Sort no coincide con el oráculo.")
    return comparaciones


# --- Memoria (corrida aparte) -----------------------------------------
def medir_memoria(documentos, indice):
    """{estructura: (actual_KiB, pico_KiB)} con tracemalloc."""
    resultados = {}
    casos = (
        ("indice", lambda: construir_indice(documentos)),
        ("avl", lambda: construir_avl(indice)),
        ("hash", lambda: construir_hash(indice)),
        ("bloom", lambda: bloom_construir(indice, 0.01)),
    )
    for nombre, construir in casos:
        gc.collect()
        tracemalloc.start()
        try:
            objeto = construir()
            actual, pico = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        resultados[nombre] = (round(actual / 1024, 1), round(pico / 1024, 1))
        del objeto
    return resultados


# --- Una escala completa ----------------------------------------------
def medir_escala(familia, docs, semilla, repeticiones, consultas,
                 directorio):
    """Mide una escala y devuelve (filas_csv, resumen)."""
    filas_corpus, meta = generador_corpus.generar_corpus(
        familia, docs, semilla)
    ruta = os.path.join(directorio, f"{familia}_{docs}.csv")
    sha = generador_corpus.escribir_csv(ruta, filas_corpus)
    documentos = cargar_documentos(ruta)
    indice = construir_indice(documentos)
    arbol = construir_avl(indice)
    tabla = construir_hash(indice)
    bloom = bloom_construir(indice, 0.01)
    grupos = armar_consultas(indice, consultas, semilla)

    comparaciones = comprobar_igualdad(ruta, grupos)

    diag = tabla.hash_diagnostico()
    pares = pares_alfabeticos(arbol, indice)
    parametros_bloom = bloom.parametros()
    base = {
        "familia": familia, "D": len(documentos),
        "P": sum(f for f, _ in indice.values()), "V": len(indice),
        "J": sum(len(ids) for _, ids in indice.values()),
        "M": diag["M"], "alfa": round(diag["alfa"], 4),
        "Fmax": max(f for f, _ in indice.values()), "semilla": semilla,
        "bloom_n": parametros_bloom["n"], "bloom_m": parametros_bloom["m"],
        "bloom_k": parametros_bloom["k"], "repeticiones": repeticiones,
    }
    filas = []

    def registrar(etapa, estructura, conjunto, unidad, duraciones_ns,
                  divisor=1.0, factor=1.0, r_promedio=""):
        """Convierte ns a la unidad pedida: valor = ns / divisor * factor."""
        valores = [d / divisor * factor for d in duraciones_ns]
        mediana, q1, q3 = resumir(valores)
        fila = dict(base)
        fila.update({
            "etapa": etapa, "estructura": estructura, "conjunto": conjunto,
            "unidad": unidad, "r_promedio": r_promedio,
            "mediana": round(mediana, 3), "q1": round(q1, 3),
            "q3": round(q3, 3), "iqr": round(q3 - q1, 3),
        })
        filas.append(fila)

    ms = 1e-6                                   # ns -> ms
    # Construcción (cada corrida rehace todo desde cero).
    registrar("construccion", "carga_csv", "-", "ms",
              cronometrar(lambda: cargar_documentos(ruta), repeticiones),
              factor=ms)
    registrar("construccion", "indice", "-", "ms",
              cronometrar(lambda: construir_indice(documentos),
                          repeticiones), factor=ms)
    registrar("construccion", "avl", "-", "ms",
              cronometrar(lambda: construir_avl(indice), repeticiones),
              factor=ms)
    registrar("construccion", "hash", "-", "ms",
              cronometrar(lambda: construir_hash(indice), repeticiones),
              factor=ms)
    registrar("construccion", "bloom", "-", "ms",
              cronometrar(lambda: bloom_construir(indice, 0.01),
                          repeticiones), factor=ms)

    # Localización de claves: ns por consulta.
    for conjunto, tokens in grupos.items():
        q = len(tokens)
        r_medio = round(sum(len(indice[t][1]) for t in tokens
                            if t in indice) / q, 2)
        lazos = (
            ("avl", _lazo_avl(arbol, tokens)),
            ("hash", _lazo_hash(tabla, tokens)),
            ("bloom_hash", _lazo_bloom_hash(bloom, tabla, tokens)),
        )
        for estructura, lazo in lazos:
            registrar("localizacion", estructura, conjunto, "ns/consulta",
                      cronometrar(lazo, repeticiones), divisor=q,
                      r_promedio=r_medio)
        if conjunto != "ausentes":
            referencias = [tabla.hash_localizar(t) for t in tokens]
            registrar("materializacion", "copiar_posteo", conjunto,
                      "ns/consulta",
                      cronometrar(_lazo_copiar(referencias), repeticiones),
                      divisor=q, r_promedio=r_medio)

    # Búsqueda lineal: muestra pequeña, porque cuesta Θ(T) por consulta.
    for conjunto in ("presentes", "ausentes"):
        muestra = grupos[conjunto][:2]
        registrar("lineal", "lineal", conjunto, "ns/consulta",
                  cronometrar(_lazo_lineal(documentos, muestra),
                              repeticiones), divisor=len(muestra))

    # Ranking: preparación, Counting Sort, oráculo y corte.
    registrar("ranking", "preparacion_inorder_avl", "-", "ms",
              cronometrar(lambda: pares_alfabeticos(arbol, indice),
                          repeticiones), factor=ms)
    registrar("ranking", "counting_sort", "-", "ms",
              cronometrar(lambda: ordenar_por_frecuencia(pares),
                          repeticiones), factor=ms)
    lista_completa = ordenar_por_frecuencia(pares)
    registrar("ranking", "corte_top10", "-", "ms",
              cronometrar(lambda: lista_completa[:10], repeticiones),
              factor=ms)
    registrar("ranking", "oraculo_sorted", "-", "ms",
              cronometrar(lambda: ranking_referencia(pares, len(pares)),
                          repeticiones), factor=ms)

    # Memoria: corrida separada.
    memoria = medir_memoria(documentos, indice)
    for nombre, (actual, pico) in memoria.items():
        for tipo, valor in (("actual", actual), ("pico", pico)):
            fila = dict(base)
            fila.update({
                "etapa": "memoria_tracemalloc", "estructura": nombre,
                "conjunto": tipo, "unidad": "KiB", "r_promedio": "",
                "mediana": valor, "q1": valor, "q3": valor, "iqr": 0,
            })
            filas.append(fila)

    resumen = dict(base)
    resumen.update({"sha256": sha, "comparaciones_de_igualdad":
                    comparaciones, "memoria": memoria, "meta": meta})
    return filas, resumen


# --- Presentación ------------------------------------------------------
def entorno():
    return {
        "python": platform.python_version(),
        "implementacion": platform.python_implementation(),
        "sistema": platform.platform(),
        "maquina": platform.machine(),
        "cpus": os.cpu_count(),
    }


def imprimir_resumen(filas, resumen):
    r = resumen
    print(f"\n=== Familia {r['familia']}  D={r['D']}  P={r['P']}  "
          f"V={r['V']}  J={r['J']}  Fmax={r['Fmax']}  M={r['M']}  "
          f"alfa={r['alfa']} ===")
    print(f"corpus sha256={r['sha256'][:16]}...  semilla={r['semilla']}  "
          f"comparaciones de igualdad OK={r['comparaciones_de_igualdad']}")
    for fila in filas:
        if fila["etapa"] == "memoria_tracemalloc":
            continue
        rango = f"IQR {fila['iqr']}"
        extra = (f"  r~{fila['r_promedio']}" if fila["r_promedio"] != ""
                 else "")
        print(f"  {fila['etapa']:<15} {fila['estructura']:<24} "
              f"{fila['conjunto']:<10} {fila['mediana']:>14.3f} "
              f"{fila['unidad']:<11} ({rango}){extra}")
    memoria = ", ".join(f"{n}: {a} KiB (pico {p})"
                        for n, (a, p) in r["memoria"].items())
    print(f"  memoria tracemalloc -> {memoria}")


def escribir_resultados(ruta, filas):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS,
                                  lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--familias", default="A")
    ap.add_argument("--docs", default="500,2000,5000")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--repeticiones", type=int, default=MIN_REPETICIONES)
    ap.add_argument("--consultas", type=int, default=200)
    ap.add_argument("--salida", default="mediciones/resultados_E2.csv")
    args = ap.parse_args(argv)
    try:
        familias = [f.strip().upper() for f in args.familias.split(",")]
        escalas = [int(x) for x in args.docs.split(",")]
    except ValueError:
        print("[ERROR] Revise --familias y --docs.", file=sys.stderr)
        return 1
    if args.repeticiones < MIN_REPETICIONES:
        print(f"[ERROR] Se piden al menos {MIN_REPETICIONES} repeticiones.",
              file=sys.stderr)
        return 1
    if len(escalas) < 2:
        print("[ERROR] Use al menos dos escalas en --docs.", file=sys.stderr)
        return 1
    print("Entorno:", entorno())
    todas = []
    with tempfile.TemporaryDirectory() as directorio:
        for familia in familias:
            for docs in escalas:
                print(f"\nMidiendo familia {familia}, D={docs} ...",
                      flush=True)
                try:
                    filas, resumen = medir_escala(
                        familia, docs, args.semilla, args.repeticiones,
                        args.consultas, directorio)
                except (AssertionError, ValueError) as exc:
                    print(f"[ERROR] {exc}", file=sys.stderr)
                    return 1
                todas.extend(filas)
                imprimir_resumen(filas, resumen)
    escribir_resultados(args.salida, todas)
    print(f"\nResultados guardados en {args.salida} "
          f"({len(todas)} filas).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
