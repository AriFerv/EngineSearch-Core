"""Benchmark de EngineSearch-Core para E3 (experimentos que completan E2).

E2 midió (mediciones/benchmark.py) construcción, localización de claves,
materialización de posteos, búsqueda lineal, ranking y memoria en las
familias A y B. Este programa agrega lo que pide E3, siempre con corpus
fabricados con semilla (datos/generador_corpus.py) y comprobando que las
salidas sean iguales ANTES de medir velocidad:

  1. sugerencias        sugerir() con y sin poda por longitud, con consultas
                        cortas, medianas y largas (errores de una letra en
                        palabras del corpus) y con palabras ausentes.
  2. colisiones         escenario desfavorable: tabla hash con 8 cubos y sin
                        rehash (cadenas largas) contra la tabla normal.
  3. ranking sintético  Counting Sort contra sorted() al variar Fmax (con V
                        fijo) y al variar V (con Fmax fijo).
  4. frecuencias        corpus con frecuencias muy desiguales (Zipf con
     desiguales         exponente 2.0 contra 1.0 y 0.5).
  5. perfiles de Q      T(Q) = B + Q·t para AVL, hash y Bloom+hash, con dos
                        perfiles de Q consultas, más una comprobación con
                        Q = 1000 consultas realmente ejecutadas.

Cada caso se corre una vez de calentamiento y luego `repeticiones` (>= 7)
veces con time.perf_counter_ns; se informa mediana y rango intercuartílico
(IQR). Las unidades van en cada fila y el entorno (Python, sistema, CPUs) en
cada fila del CSV. No se imprime nada dentro de los lazos cronometrados.
Una medición describe esta máquina y esta corrida; no es una cota
asintótica. Los valores de T(Q) para Q grande son estimaciones calculadas con
B y t medidos, no mediciones.

Uso (desde la raíz del proyecto):
    py mediciones/benchmark_e3.py --familias A,B --docs 500,2000,5000 ^
        --semilla 2026 --repeticiones 7 --salida mediciones/resultados_E3.csv
"""

import argparse
import csv
import os
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parent.parent
for ruta in (str(RAIZ), str(RAIZ / "datos"), str(RAIZ / "mediciones")):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import benchmark as b  # noqa: E402
import generador_corpus  # noqa: E402
from src.bloom import bloom_construir, generar_ausentes  # noqa: E402
from src.carga import cargar_documentos  # noqa: E402
from src.indice import construir_indice  # noqa: E402
from src.levenshtein import sugerir_en  # noqa: E402
from src.motor import MotorBusqueda  # noqa: E402
from src.ranking import (  # noqa: E402
    ordenar_por_frecuencia, pares_alfabeticos, ranking_referencia,
)
from src.tabla_hash import TablaHash  # noqa: E402

MIN_REPETICIONES = b.MIN_REPETICIONES
MIN_ESCALAS = 3
PERFILES_Q = (1_000, 1_000_000)
Q_REAL = 1_000
MS = 1e-6                                       # ns -> ms
ENTORNO = b.entorno()
COLUMNAS = [
    "escenario", "familia", "D", "P", "V", "J", "M", "alfa", "Fmax",
    "semilla", "etapa", "estructura", "conjunto", "unidad", "r_promedio",
    "repeticiones", "mediana", "q1", "q3", "iqr", "python", "sistema",
    "cpus",
]


# --- Filas del CSV ------------------------------------------------------
def fila(base, escenario, etapa, estructura, conjunto, unidad, valores,
         repeticiones, r_promedio=""):
    """Una fila con mediana y cuartiles de `valores` (ya en `unidad`)."""
    mediana, q1, q3 = b.resumir(valores)
    datos = {c: "-" for c in COLUMNAS}
    datos.update(base)
    datos.update({
        "escenario": escenario, "etapa": etapa, "estructura": estructura,
        "conjunto": conjunto, "unidad": unidad, "r_promedio": r_promedio,
        "repeticiones": repeticiones, "mediana": round(mediana, 3),
        "q1": round(q1, 3), "q3": round(q3, 3), "iqr": round(q3 - q1, 3),
        "python": ENTORNO["python"], "sistema": ENTORNO["sistema"],
        "cpus": ENTORNO["cpus"],
    })
    return datos


def sumar(*listas):
    """Suma corrida por corrida (todas las listas miden lo mismo n veces)."""
    return [sum(x) for x in zip(*listas)]


# --- Corpus -------------------------------------------------------------
def preparar(familia, docs, semilla, directorio, zipf_s=None):
    """Genera el corpus, lo carga y construye todas las estructuras."""
    opciones = {}
    if familia == "A" and zipf_s is not None:
        opciones["zipf_s"] = zipf_s
    filas_csv, meta = generador_corpus.generar_corpus(
        familia, docs, semilla, **opciones)
    sufijo = "" if zipf_s is None else f"_s{zipf_s}"
    ruta = os.path.join(directorio, f"{familia}_{docs}{sufijo}.csv")
    sha = generador_corpus.escribir_csv(ruta, filas_csv)
    documentos = cargar_documentos(ruta)
    indice = construir_indice(documentos)
    tabla = b.construir_hash(indice)
    diag = tabla.hash_diagnostico()
    base = {
        "familia": familia, "D": len(documentos),
        "P": sum(f for f, _ in indice.values()), "V": len(indice),
        "J": sum(len(ids) for _, ids in indice.values()),
        "M": diag["M"], "alfa": round(diag["alfa"], 4),
        "Fmax": max(f for f, _ in indice.values()), "semilla": semilla,
    }
    return SimpleNamespace(
        familia=familia, docs=docs, ruta=ruta, sha=sha, meta=meta,
        documentos=documentos, indice=indice, arbol=b.construir_avl(indice),
        tabla=tabla, bloom=bloom_construir(indice, 0.01), base=base)


# --- 1. Sugerencias -----------------------------------------------------
def _con_un_error(palabra, azar):
    """Palabra con exactamente una edición (sustituir, borrar o insertar)."""
    letras = "abcdefghijklmnopqrstuvwxyz"
    i = int(azar.random() * len(palabra))
    tipo = int(azar.random() * 3)
    nueva = letras[int(azar.random() * len(letras))]
    if tipo == 0 or len(palabra) == 1:
        if nueva == palabra[i]:
            nueva = letras[(letras.index(nueva) + 1) % len(letras)]
        return palabra[:i] + nueva + palabra[i + 1:]
    if tipo == 1:
        return palabra[:i] + palabra[i + 1:]
    return palabra[:i] + nueva + palabra[i:]


def consultas_de_sugerencia(indice, semilla, cantidad):
    """{grupo: [consultas]}: errores de una letra en palabras del corpus,
    separados por largo, y palabras ausentes. Ya normalizadas."""
    vocabulario = list(indice)
    azar = random.Random(semilla + 4)
    lotes = (
        ("typos_cortas", [t for t in vocabulario if len(t) <= 4]),
        ("typos_medianas", [t for t in vocabulario if 5 <= len(t) <= 7]),
        ("typos_largas", [t for t in vocabulario if len(t) >= 8]),
    )
    grupos = {}
    for nombre, lote in lotes:
        if lote:
            elegidos = b.elegir_presentes(lote, cantidad, semilla + 3)
            grupos[nombre] = [_con_un_error(t, azar) for t in elegidos]
    grupos["ausentes"] = generar_ausentes(vocabulario, cantidad, semilla + 2)
    return grupos


def comprobar_sugerencias(p, grupos):
    """La poda no cambia el resultado y el motor da lo mismo que sugerir_en.
    Lanza AssertionError si algo difiere. Devuelve las comparaciones."""
    vocabulario = list(p.indice)
    motor = MotorBusqueda()
    motor.reiniciar_corpus(p.ruta)
    comparaciones = 0
    for conjunto, consultas in grupos.items():
        for consulta in consultas:
            con = sugerir_en(vocabulario, consulta, 2, podar=True)
            sin = sugerir_en(vocabulario, consulta, 2, podar=False)
            comparaciones += 1
            if con != sin:
                raise AssertionError(
                    f"La poda cambia el resultado en {consulta!r}")
            if motor.sugerir(consulta) != con:
                raise AssertionError(
                    f"El motor difiere de sugerir_en en {consulta!r}")
    return comparaciones


def escenario_sugerencias(p, repeticiones, cantidad, semilla):
    grupos = consultas_de_sugerencia(p.indice, semilla, cantidad)
    comparaciones = comprobar_sugerencias(p, grupos)
    vocabulario = list(p.indice)
    filas = []

    def lazo(consultas, podar):
        def correr():
            for consulta in consultas:
                sugerir_en(vocabulario, consulta, 2, podar)
        return correr

    for conjunto, consultas in grupos.items():
        n = len(consultas)
        largo = sum(len(c) for c in consultas) / n
        evaluados = sum(
            sum(1 for t in vocabulario if abs(len(t) - len(c)) <= 2)
            for c in consultas) / n
        valores = [d / n * MS for d in
                   b.cronometrar(lazo(consultas, True), repeticiones)]
        filas.append(fila(p.base, "sugerencias", "sugerencia",
                          "sugerir_con_poda", conjunto, "ms/consulta",
                          valores, repeticiones,
                          r_promedio=round(largo, 1)))
        filas.append(fila(p.base, "sugerencias", "sugerencia",
                          "terminos_comparados_con_poda", conjunto,
                          "terminos", [evaluados], 1,
                          r_promedio=round(largo, 1)))
    referencia = "typos_medianas" if "typos_medianas" in grupos \
        else next(iter(grupos))
    n = len(grupos[referencia])
    valores = [d / n * MS for d in
               b.cronometrar(lazo(grupos[referencia], False), repeticiones)]
    filas.append(fila(p.base, "sugerencias", "sugerencia",
                      "sugerir_sin_poda", referencia, "ms/consulta",
                      valores, repeticiones))
    return filas, comparaciones


# --- 2. Escenario desfavorable de colisiones ------------------------------
def escenario_colisiones(p, repeticiones, consultas, semilla):
    """Tabla con 8 cubos y sin rehash: cada cubo guarda unas V/8 claves."""
    mala = TablaHash(capacidad=8, factor_max=10 ** 9)
    for termino, (_, ids) in p.indice.items():
        mala.hash_insertar(termino, ids)
    grupos = b.armar_consultas(p.indice, consultas, semilla)
    comparaciones = 0
    for tokens in grupos.values():
        for token in tokens:
            comparaciones += 1
            if mala.hash_buscar(token) != p.tabla.hash_buscar(token):
                raise AssertionError(
                    f"La tabla con cadenas largas difiere en {token!r}")
    filas = []
    for nombre, tabla in (("hash_normal", p.tabla),
                          ("hash_cadenas_largas", mala)):
        diag = tabla.hash_diagnostico()
        base = dict(p.base, M=diag["M"], alfa=round(diag["alfa"], 4))
        filas.append(fila(base, "colisiones_desfavorables", "diagnostico",
                          nombre, "cadena_maxima", "claves",
                          [diag["cadena_maxima"]], 1))
        for conjunto in ("presentes", "ausentes"):
            tokens = grupos[conjunto]
            valores = [d / len(tokens) for d in b.cronometrar(
                b._lazo_hash(tabla, tokens), repeticiones)]
            filas.append(fila(base, "colisiones_desfavorables",
                              "localizacion", nombre, conjunto,
                              "ns/consulta", valores, repeticiones))
    return filas, comparaciones


# --- 3. Counting Sort contra sorted al variar Fmax y V --------------------
def pares_sinteticos(v, fmax, semilla):
    """[(término, frecuencia)] en orden A-Z, con V términos y Fmax exacto.

    Los nombres llevan ceros a la izquierda, así que ya están ordenados.
    Casi todas las frecuencias son chicas (1 a 10) y un término vale Fmax.
    """
    azar = random.Random(semilla)
    pares = []
    for i in range(v):
        frecuencia = 1 + int(azar.random() * min(10, fmax))
        pares.append((f"t{i:07d}", frecuencia))
    pares[0] = (pares[0][0], fmax)
    return pares


def escenario_ranking_sintetico(v_valores, fmax_valores, v_fijo, fmax_fijo,
                                repeticiones, semilla):
    casos = [(v_fijo, f) for f in fmax_valores]
    casos += [(v, fmax_fijo) for v in v_valores]
    filas = []
    for v, fmax in casos:
        pares = pares_sinteticos(v, fmax, semilla)
        if ordenar_por_frecuencia(pares) != ranking_referencia(pares, v):
            raise AssertionError(
                f"Counting Sort difiere de sorted con V={v}, Fmax={fmax}")
        base = {"familia": "sintetico", "P": sum(f for _, f in pares),
                "V": v, "Fmax": fmax, "semilla": semilla}
        for nombre, funcion in (
                ("counting_sort", lambda: ordenar_por_frecuencia(pares)),
                ("oraculo_sorted", lambda: ranking_referencia(pares, v))):
            valores = [d * MS for d in b.cronometrar(funcion, repeticiones)]
            filas.append(fila(base, "ranking_sintetico", "ranking", nombre,
                              f"V={v}; Fmax={fmax}", "ms", valores,
                              repeticiones))
    return filas


# --- 4. Frecuencias muy desiguales ---------------------------------------
def escenario_frecuencias_desiguales(p, s, repeticiones, consultas, semilla):
    nombre = f"frecuencias_desiguales (Zipf s={s})"
    grupos = b.armar_consultas(p.indice, consultas, semilla)
    comparaciones = b.comprobar_igualdad(p.ruta, grupos)
    filas = []
    for conjunto in ("presentes", "frecuentes"):
        tokens = grupos[conjunto]
        q = len(tokens)
        r_medio = round(sum(len(p.indice[t][1]) for t in tokens) / q, 2)
        for estructura, lazo in (("avl", b._lazo_avl(p.arbol, tokens)),
                                 ("hash", b._lazo_hash(p.tabla, tokens))):
            valores = [d / q for d in b.cronometrar(lazo, repeticiones)]
            filas.append(fila(p.base, nombre, "localizacion", estructura,
                              conjunto, "ns/consulta", valores, repeticiones,
                              r_promedio=r_medio))
        referencias = [p.tabla.hash_localizar(t) for t in tokens]
        valores = [d / q for d in b.cronometrar(
            b._lazo_copiar(referencias), repeticiones)]
        filas.append(fila(p.base, nombre, "materializacion",
                          "copiar_posteo", conjunto, "ns/consulta", valores,
                          repeticiones, r_promedio=r_medio))
    pares = pares_alfabeticos(p.arbol, p.indice)
    for estructura, funcion in (
            ("counting_sort", lambda: ordenar_por_frecuencia(pares)),
            ("oraculo_sorted",
             lambda: ranking_referencia(pares, len(pares)))):
        valores = [d * MS for d in b.cronometrar(funcion, repeticiones)]
        filas.append(fila(p.base, nombre, "ranking", estructura, "-", "ms",
                          valores, repeticiones))
    return filas, comparaciones


# --- 5. Perfiles de Q consultas: T(Q) = B + Q·t --------------------------
def _lazo_mezcla(estructura, p, consultas):
    """Consultas reales: localizar y, si existe, copiar los r IDs."""
    if estructura == "avl":
        localizar = p.arbol.localizar
        podria = None
    elif estructura == "hash":
        localizar = p.tabla.hash_localizar
        podria = None
    else:
        localizar = p.tabla.hash_localizar
        podria = p.bloom.bloom_podria_estar

    def lazo():
        for token in consultas:
            if podria is not None and not podria(token):
                continue
            ref = localizar(token)
            if ref:
                list(ref)
    return lazo


def escenario_perfiles_q(p, repeticiones, consultas, semilla):
    """B y t medidos; T(Q) = B + Q·t para dos perfiles; Q=1000 real."""
    grupos = b.armar_consultas(p.indice, consultas, semilla)
    comparaciones = b.comprobar_igualdad(p.ruta, grupos)
    presentes, ausentes = grupos["presentes"], grupos["ausentes"]
    referencias = [p.tabla.hash_localizar(t) for t in presentes]
    mezcla = [presentes[i // 2 % len(presentes)] if i % 2 == 0
              else ausentes[i // 2 % len(ausentes)]
              for i in range(Q_REAL)]

    construccion = {
        "indice": b.cronometrar(
            lambda: construir_indice(p.documentos), repeticiones),
        "avl": b.cronometrar(lambda: b.construir_avl(p.indice),
                             repeticiones),
        "hash": b.cronometrar(lambda: b.construir_hash(p.indice),
                              repeticiones),
        "bloom": b.cronometrar(lambda: bloom_construir(p.indice, 0.01),
                               repeticiones),
    }
    copiar = [d / len(presentes) for d in b.cronometrar(
        b._lazo_copiar(referencias), repeticiones)]
    lazos = {
        "avl": (b._lazo_avl(p.arbol, presentes),
                b._lazo_avl(p.arbol, ausentes)),
        "hash": (b._lazo_hash(p.tabla, presentes),
                 b._lazo_hash(p.tabla, ausentes)),
        "bloom_hash": (b._lazo_bloom_hash(p.bloom, p.tabla, presentes),
                       b._lazo_bloom_hash(p.bloom, p.tabla, ausentes)),
    }
    armado = {
        "avl": sumar(construccion["indice"], construccion["avl"]),
        "hash": sumar(construccion["indice"], construccion["hash"]),
        "bloom_hash": sumar(construccion["indice"], construccion["hash"],
                            construccion["bloom"]),
    }
    filas = []
    nombre = "perfiles_Q (50 % presentes, 50 % ausentes)"
    for estructura, (lazo_p, lazo_a) in lazos.items():
        loc_p = [d / len(presentes)
                 for d in b.cronometrar(lazo_p, repeticiones)]
        loc_a = [d / len(ausentes)
                 for d in b.cronometrar(lazo_a, repeticiones)]
        t = [0.5 * (lp + c) + 0.5 * la
             for lp, c, la in zip(loc_p, copiar, loc_a)]
        B = [x * MS for x in armado[estructura]]
        real = [d * MS for d in b.cronometrar(
            _lazo_mezcla(estructura, p, mezcla), repeticiones)]
        filas.append(fila(p.base, nombre, "perfil_Q", estructura,
                          "B = construir índice y estructura", "ms", B,
                          repeticiones))
        filas.append(fila(p.base, nombre, "perfil_Q", estructura,
                          "t = costo medio por consulta", "ns/consulta", t,
                          repeticiones))
        filas.append(fila(p.base, nombre, "perfil_Q", estructura,
                          f"Q·t estimado, Q={Q_REAL}", "ms",
                          [Q_REAL * x * MS for x in t], repeticiones))
        filas.append(fila(p.base, nombre, "perfil_Q", estructura,
                          f"Q·t medido de verdad, Q={Q_REAL}", "ms", real,
                          repeticiones))
        for q in PERFILES_Q:
            filas.append(fila(
                p.base, nombre, "perfil_Q", estructura,
                f"T = B + Q·t estimado, Q={q}", "ms",
                [bb + q * x * MS for bb, x in zip(B, t)], repeticiones))
    return filas, comparaciones


# --- Presentación y salida ----------------------------------------------
def imprimir(filas):
    for f in filas:
        print(f"  {f['escenario'][:34]:<34} {f['etapa']:<15} "
              f"{f['estructura'][:26]:<26} {f['conjunto'][:34]:<34} "
              f"{f['mediana']:>14.3f} {f['unidad']:<11} (IQR {f['iqr']})",
              flush=True)


def escribir_resultados(ruta, filas):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS,
                                  lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def _lista_de_enteros(texto):
    return [int(x) for x in texto.split(",")]


def ejecutar(familias, escalas, semilla, repeticiones, consultas,
             sugerencias, v_valores, fmax_valores, zipf_valores,
             docs_desiguales):
    """Corre todos los escenarios y devuelve todas las filas."""
    todas = []
    with tempfile.TemporaryDirectory() as directorio:
        for familia in familias:
            for docs in escalas:
                print(f"\n=== Familia {familia}, D={docs} ===", flush=True)
                p = preparar(familia, docs, semilla, directorio)
                print(f"  D={p.base['D']} P={p.base['P']} V={p.base['V']} "
                      f"J={p.base['J']} Fmax={p.base['Fmax']} "
                      f"M={p.base['M']} alfa={p.base['alfa']}", flush=True)
                for funcion, args in (
                        (escenario_sugerencias,
                         (repeticiones, sugerencias, semilla)),
                        (escenario_colisiones,
                         (repeticiones, consultas, semilla)),
                        (escenario_perfiles_q,
                         (repeticiones, consultas, semilla))):
                    filas, comparaciones = funcion(p, *args)
                    print(f" [{funcion.__name__}] comparaciones de igualdad "
                          f"OK = {comparaciones}", flush=True)
                    imprimir(filas)
                    todas.extend(filas)
        print("\n=== Counting Sort contra sorted (corpus sintético) ===",
              flush=True)
        filas = escenario_ranking_sintetico(
            v_valores, fmax_valores, v_valores[0], fmax_valores[0],
            repeticiones, semilla)
        imprimir(filas)
        todas.extend(filas)
        print("\n=== Frecuencias muy desiguales (familia A) ===", flush=True)
        for s in zipf_valores:
            p = preparar("A", docs_desiguales, semilla, directorio,
                         zipf_s=s)
            print(f"\n  Zipf s={s}: D={p.base['D']} P={p.base['P']} "
                  f"V={p.base['V']} Fmax={p.base['Fmax']}", flush=True)
            filas, comparaciones = escenario_frecuencias_desiguales(
                p, s, repeticiones, consultas, semilla)
            imprimir(filas)
            todas.extend(filas)
    return todas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--familias", default="A,B")
    ap.add_argument("--docs", default="500,2000,5000")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--repeticiones", type=int, default=MIN_REPETICIONES)
    ap.add_argument("--consultas", type=int, default=200)
    ap.add_argument("--sugerencias", type=int, default=5)
    ap.add_argument("--v-barrido", default="1000,4000,16000,64000")
    ap.add_argument("--fmax-barrido",
                    default="10,100,1000,10000,100000,1000000")
    ap.add_argument("--zipf", default="0.5,1.0,2.0")
    ap.add_argument("--docs-desiguales", type=int, default=2000)
    ap.add_argument("--salida", default="mediciones/resultados_E3.csv")
    args = ap.parse_args(argv)
    try:
        familias = [f.strip().upper() for f in args.familias.split(",")]
        escalas = _lista_de_enteros(args.docs)
        v_valores = _lista_de_enteros(args.v_barrido)
        fmax_valores = _lista_de_enteros(args.fmax_barrido)
        zipf_valores = [float(x) for x in args.zipf.split(",")]
    except ValueError:
        print("[ERROR] Revise los números de las opciones.",
              file=sys.stderr)
        return 1
    if any(f not in ("A", "B") for f in familias):
        print("[ERROR] --familias solo acepta A y B.", file=sys.stderr)
        return 1
    if args.repeticiones < MIN_REPETICIONES:
        print(f"[ERROR] Se piden al menos {MIN_REPETICIONES} repeticiones.",
              file=sys.stderr)
        return 1
    if len(escalas) < MIN_ESCALAS:
        print(f"[ERROR] Use al menos {MIN_ESCALAS} escalas en --docs.",
              file=sys.stderr)
        return 1
    print("Entorno:", ENTORNO)
    try:
        todas = ejecutar(
            familias, escalas, args.semilla, args.repeticiones,
            args.consultas, args.sugerencias, v_valores, fmax_valores,
            zipf_valores, args.docs_desiguales)
    except (AssertionError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    escribir_resultados(args.salida, todas)
    print(f"\nResultados guardados en {args.salida} ({len(todas)} filas).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
