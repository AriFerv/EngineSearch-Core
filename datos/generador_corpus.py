"""Generador de corpus sintéticos con semilla (E2 y E3, T22).

Nadie entrega un corpus grande: este script lo fabrica, siempre igual para
la misma semilla, con el formato del proyecto (doc_id,title,body).

Dos familias controladas (Parte B, sección 12):
  A  El vocabulario V se mantiene constante y crecen los documentos D y las
     apariciones P. Las palabras siguen una distribución tipo Zipf, así
     que unas pocas son muy frecuentes (Fmax grande) y sus listas de
     posteo crecen con D. Acentúa el costo de recorrer y copiar posteos.
  B  El vocabulario crece con D (V = factor_v * D) y las palabras se
     reparten de forma pareja, así que cada lista de posteo es pequeña.
     Deja a la vista el costo de LOCALIZAR el término.

Reproducibilidad: solo se usa random.Random(semilla).random(), cuyo
resultado no cambia entre versiones de Python, y no hay fechas ni datos del
entorno. Misma semilla y mismos parámetros => CSV idéntico byte a byte.
En la familia A los corpus de distintas escalas comparten vocabulario y los
primeros documentos (el de 1000 documentos es el comienzo del de 5000).

Uso (desde la raíz del proyecto):
    py datos/generador_corpus.py --familia A --docs 1000 --semilla 2026 ^
        --salida datos/generados/A_1000.csv
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from bisect import bisect_right
from itertools import accumulate

ENCABEZADOS = ["doc_id", "title", "body"]
CONSONANTES = "bcdfghjklmnpqrstvz"
VOCALES = "aeiou"
FAMILIAS = ("A", "B")

V_FAMILIA_A = 1000          # vocabulario fijo de la familia A
FACTOR_V_FAMILIA_B = 4      # V = 4 * D en la familia B
TOKENS_CUERPO = 30          # palabras por cuerpo
TOKENS_TITULO = 3           # palabras por título
PALABRAS_POR_ORACION = 10   # un punto cada 10 palabras (ejercita el token)


def _silaba(azar):
    return (CONSONANTES[int(azar.random() * len(CONSONANTES))]
            + VOCALES[int(azar.random() * len(VOCALES))])


def _palabra(azar):
    """Palabra pronunciable de 2 a 4 sílabas, a veces con consonante final."""
    silabas = 2 + int(azar.random() * 3)
    texto = "".join(_silaba(azar) for _ in range(silabas))
    if azar.random() < 0.3:
        texto += CONSONANTES[int(azar.random() * len(CONSONANTES))]
    return texto


def generar_vocabulario(azar, cantidad):
    """`cantidad` palabras distintas, en el orden en que salen del azar."""
    vistas = set()
    vocabulario = []
    while len(vocabulario) < cantidad:
        palabra = _palabra(azar)
        if palabra not in vistas:
            vistas.add(palabra)
            vocabulario.append(palabra)
    return vocabulario


def _muestreador(azar, vocabulario, familia, zipf_s):
    """Función sin argumentos que devuelve una palabra al azar."""
    v = len(vocabulario)
    if familia == "B":
        return lambda: vocabulario[int(azar.random() * v)]
    acumulado = list(accumulate(1.0 / (i + 1) ** zipf_s for i in range(v)))
    total = acumulado[-1]
    return lambda: vocabulario[min(
        bisect_right(acumulado, azar.random() * total), v - 1)]


def _con_puntos(palabras):
    """Une las palabras con espacios y un punto cada PALABRAS_POR_ORACION."""
    trozos = []
    for i, palabra in enumerate(palabras, start=1):
        cierra = i % PALABRAS_POR_ORACION == 0 or i == len(palabras)
        fin = "." if cierra else ""
        trozos.append(palabra + fin)
    return " ".join(trozos)


def generar_corpus(familia, docs, semilla, vocabulario=None,
                   factor_v=FACTOR_V_FAMILIA_B, zipf_s=1.0):
    """Devuelve (filas, meta): filas = [(doc_id, title, body)].

    familia "A": V fijo (`vocabulario`, 1000 por defecto), Zipf(zipf_s).
    familia "B": V = factor_v * docs, reparto parejo.
    """
    if familia not in FAMILIAS:
        raise ValueError(f"Familia desconocida {familia!r}: use A o B.")
    for nombre, valor in (("docs", docs), ("semilla", semilla)):
        if not isinstance(valor, int) or isinstance(valor, bool):
            raise ValueError(f"{nombre} debe ser un entero: {valor!r}.")
    if docs < 1:
        raise ValueError("docs debe ser al menos 1.")
    if familia == "A":
        v_nominal = V_FAMILIA_A if vocabulario is None else vocabulario
    else:
        v_nominal = factor_v * docs
    if not isinstance(v_nominal, int) or v_nominal < 1:
        raise ValueError(f"El vocabulario debe ser un entero >= 1: "
                         f"{v_nominal!r}.")
    azar = random.Random(semilla)
    palabras = generar_vocabulario(azar, v_nominal)
    sacar = _muestreador(azar, palabras, familia, zipf_s)
    ancho = max(5, len(str(docs)))
    filas = []
    for numero in range(1, docs + 1):
        titulo = " ".join(sacar() for _ in range(TOKENS_TITULO))
        cuerpo = _con_puntos([sacar() for _ in range(TOKENS_CUERPO)])
        filas.append((f"D{numero:0{ancho}d}", titulo, cuerpo))
    meta = {
        "familia": familia, "docs": docs, "semilla": semilla,
        "vocabulario_nominal": v_nominal,
        "tokens_cuerpo": TOKENS_CUERPO, "tokens_titulo": TOKENS_TITULO,
        "zipf_s": zipf_s if familia == "A" else None,
        "factor_v": factor_v if familia == "B" else None,
    }
    return filas, meta


def escribir_csv(ruta, filas):
    """Escribe el CSV (UTF-8, saltos \\n) y devuelve su SHA-256."""
    with open(ruta, "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(ENCABEZADOS)
        escritor.writerows(filas)
    with open(ruta, "rb") as archivo:
        return hashlib.sha256(archivo.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--familia", required=True, choices=FAMILIAS)
    ap.add_argument("--docs", required=True, type=int)
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--vocabulario", type=int, default=None,
                    help="solo familia A (por defecto 1000)")
    ap.add_argument("--salida", required=True)
    args = ap.parse_args(argv)
    try:
        filas, meta = generar_corpus(args.familia, args.docs, args.semilla,
                                     vocabulario=args.vocabulario)
        resumen = escribir_csv(args.salida, filas)
    except (ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    meta["sha256"] = resumen
    meta["salida"] = args.salida
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
