"""Matriz de pruebas T01-T22 con resultados reales (E3, sección 6 del informe).

Para cada prueba T de la Parte B se ejecuta un ejemplo concreto contra el
programa, se compara lo OBTENIDO con lo ESPERADO y se informa el estado. Además
se corre toda la suite de unittest y se anota cuántas pruebas de cada clase T
pasaron. Nada se escribe a mano: si algo falla, la falla aparece en la columna
"falla".

T22 (reproducibilidad de las mediciones) se comprueba leyendo
mediciones/resultados_E3.csv; si ese archivo todavía no existe, queda
PENDIENTE, nunca OK.

Uso (desde la raíz del proyecto):
    py pruebas/matriz_pruebas.py
    py pruebas/matriz_pruebas.py --csv evidencias/matriz_T01_T22.csv
"""

import argparse
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

PRUEBAS = Path(__file__).resolve().parent
RAIZ = PRUEBAS.parent
for ruta in (str(RAIZ), str(PRUEBAS)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

from src.avl import ArbolAVL  # noqa: E402
from src.bloom import generar_ausentes  # noqa: E402
from src.levenshtein import levenshtein  # noqa: E402
from src.motor import MODOS, MotorBusqueda  # noqa: E402
from src.normalizacion import normalizar  # noqa: E402
from src.tabla_hash import TablaHash  # noqa: E402

REFERENCIA = RAIZ / "datos" / "documentos_referencia.csv"
INVALIDOS = RAIZ / "datos" / "invalidos"
RESULTADOS_E3 = RAIZ / "mediciones" / "resultados_E3.csv"
COLUMNAS = ["prueba", "nombre", "requisitos", "entrada", "esperado",
            "obtenido", "estado", "falla", "suite_unittest"]


def motor_de_referencia():
    motor = MotorBusqueda()
    motor.reiniciar_corpus(REFERENCIA)
    return motor


def en_los_cuatro_modos(motor, termino):
    return {modo: motor.buscar(termino, modo) for modo in MODOS}


def todos_iguales(resultado, esperado):
    return all(valor == esperado for valor in resultado.values())


def rechaza(funcion):
    """True si la función lanza ValueError con un mensaje no vacío."""
    try:
        funcion()
    except ValueError as exc:
        return bool(str(exc).strip())
    return False


# --- Un caso por prueba T -------------------------------------------------
def t01():
    m = motor_de_referencia()
    ids = m.ids_documentos()
    return ids, ids == ["D01", "D02", "D03", "D04", "D05", "D06"]


def t02():
    r = en_los_cuatro_modos(motor_de_referencia(), "busca")
    return r["avl"], todos_iguales(r, ["D01", "D02", "D03"])


def t03():
    m = motor_de_referencia()
    r = en_los_cuatro_modos(m, "palabras")
    f = m.frecuencia("palabras")
    return f"{r['avl']}, frecuencia {f}", (
        todos_iguales(r, ["D02", "D03", "D05", "D06"]) and f == 4)


def t04():
    m = motor_de_referencia()
    r = en_los_cuatro_modos(m, "python")
    f = m.frecuencia("python")
    return f"{r['avl']}, frecuencia {f}", todos_iguales(r, ["D01"]) and f == 2


def t05():
    m = motor_de_referencia()
    ok = all(todos_iguales(en_los_cuatro_modos(m, t), [])
             for t in ("inexistente", "zzz", "pythom"))
    return "[] en lineal, avl, hash y bloom_hash", ok


def t06():
    m = motor_de_referencia()
    mayus = en_los_cuatro_modos(m, "PYTHON")
    con = m.buscar("búsqueda", "avl")
    sin = m.buscar("busqueda", "avl")
    ok = (normalizar("PYTHON") == "python" and todos_iguales(mayus, ["D01"])
          and con == ["D02"] and sin == [])
    return (f"PYTHON -> {mayus['avl']}; «búsqueda» -> {con}; "
            f"«busqueda» -> {sin}"), ok


def t07():
    m = motor_de_referencia()
    antes = m.resumen()
    archivos = sorted(INVALIDOS.glob("*.csv"))
    rechazados = sum(1 for a in archivos
                     if rechaza(lambda a=a: m.reiniciar_corpus(a)))
    intacto = m.resumen() == antes and m.buscar("busca", "avl") == [
        "D01", "D02", "D03"]
    return (f"{rechazados} de {len(archivos)} archivos rechazados con "
            f"mensaje; corpus anterior intacto: {intacto}"), (
        rechazados == len(archivos) and len(archivos) >= 2 and intacto)


def t08():
    casos = {"LL": [30, 20, 10], "RR": [10, 20, 30],
             "LR": [30, 10, 20], "RL": [10, 30, 20]}
    partes, ok = [], True
    for nombre, claves in casos.items():
        arbol = ArbolAVL()
        for clave in claves:
            arbol.insertar(clave, ["D"])
        bien = (arbol.rotaciones == [nombre] and arbol.clave_raiz == 20
                and arbol.inorder() == [10, 20, 30] and arbol.verificar())
        ok = ok and bien
        partes.append(f"{nombre}: raíz {arbol.clave_raiz}, "
                      f"rotaciones {arbol.rotaciones}")
    return "; ".join(partes), ok


def t09():
    tabla = TablaHash(capacidad=1, factor_max=100)
    for termino, doc in (("avl", "D03"), ("hash", "D02"), ("bloom", "D05")):
        tabla.hash_insertar(termino, [doc])
    r = {t: tabla.hash_buscar(t) for t in ("avl", "hash", "bloom")}
    ausente = tabla.hash_buscar("ausente")
    ok = (r == {"avl": ["D03"], "hash": ["D02"], "bloom": ["D05"]}
          and ausente == [] and tabla.hash_diagnostico()["M"] == 1)
    return f"1 cubo: {r}; «ausente» -> {ausente}", ok


def t10():
    m = motor_de_referencia()
    vocabulario = m.vocabulario()
    bien = sum(1 for t in vocabulario if m.bloom.bloom_podria_estar(t))
    return (f"{bien} de {len(vocabulario)} términos guardados dan «quizá» "
            "(0 falsos negativos)"), bien == len(vocabulario)


def t11():
    m = motor_de_referencia()
    conteo = m.ranking_counting(8)
    return conteo, conteo == m.ranking_referencia(8)


def t12():
    r = (levenshtein("gato", "pato"), levenshtein("abc", "abc"),
         levenshtein("abc", "ab"))
    return f"gato/pato={r[0]}; abc/abc={r[1]}; abc/ab={r[2]}", r == (1, 0, 1)


def t13():
    r = motor_de_referencia().sugerir("pythom")
    return r, r == [("python", 1)]


def t14():
    m = motor_de_referencia()
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "otro.csv"
        ruta.write_text("doc_id,title,body\nX01,Gato negro,El gato duerme.\n",
                        encoding="utf-8")
        m.reiniciar_corpus(ruta)
    sin_residuos = all(todos_iguales(en_los_cuatro_modos(m, t), [])
                       for t in ("python", "busca", "palabras", "avl"))
    ok = (m.ids_documentos() == ["X01"] and sin_residuos
          and m.vocabulario() == ["duerme", "el", "gato", "negro"])
    return (f"IDs {m.ids_documentos()}, términos {m.vocabulario()}, "
            f"«python» -> {m.buscar('python', 'avl')}"), ok


def t15():
    m = motor_de_referencia()
    with tempfile.TemporaryDirectory() as carpeta:
        carpeta = Path(carpeta)
        (carpeta / "vacio.csv").write_bytes(b"")
        (carpeta / "encabezado.csv").write_text("doc_id,title,body\n",
                                                encoding="utf-8")
        (carpeta / "espacios.csv").write_text("  \n\n", encoding="utf-8")
        casos = [carpeta / "vacio.csv", carpeta / "encabezado.csv",
                 INVALIDOS / "sin_tokens.csv", carpeta / "espacios.csv"]
        rechazados = sum(1 for c in casos
                         if rechaza(lambda c=c: m.reiniciar_corpus(c)))
    sigue = m.buscar("python", "avl")
    return (f"{rechazados} de 4 rechazados con motivo; «python» sigue -> "
            f"{sigue}"), rechazados == 4 and sigue == ["D01"]


def t16():
    m = motor_de_referencia()
    malas = ("", "   ", "dos palabras", "!!!", None, 7)
    rechazadas = sum(1 for c in malas
                     if rechaza(lambda c=c: m.buscar(c, "avl")))
    sigue = m.buscar("python", "avl")
    return (f"{rechazadas} de {len(malas)} consultas inválidas rechazadas; "
            f"el motor sigue: «python» -> {sigue}"), (
        rechazadas == len(malas) and sigue == ["D01"])


def t17():
    tabla = TablaHash(capacidad=2)
    terminos = [f"termino{i}" for i in range(1, 7)]
    for i, t in enumerate(terminos, start=1):
        tabla.hash_insertar(t, [f"D0{i}"])
    d = tabla.hash_diagnostico()
    perdidos = [t for t in terminos if not tabla.hash_buscar(t)]
    ok = (d["M"] == 8 and d["V"] == 6 and tabla.rehashes == 2
          and abs(d["alfa"] - 0.75) < 1e-9 and not perdidos)
    return (f"M={d['M']}, V={d['V']}, alfa={d['alfa']:.2f}, "
            f"rehashes={tabla.rehashes}, perdidos={perdidos}"), ok


def t18():
    m = motor_de_referencia()
    vocabulario = m.vocabulario()
    ausentes = generar_ausentes(vocabulario, 20000, 2026)
    e = m.bloom.bloom_evaluar(ausentes, conocidos=vocabulario, semilla=2026)
    ok = ((e["n"], e["m"], e["k"]) == (35, 336, 7)
          and e["consultas"] == 20000 and e["semilla"] == 2026
          and bool(e["muestra_id"])
          and abs(e["tasa_empirica"] - e["tasa_teorica"]) < 0.003)
    return (f"n={e['n']}, m={e['m']}, k={e['k']}, "
            f"{e['falsos_positivos']} falsos positivos de {e['consultas']} "
            f"(tasa {e['tasa_empirica']}; teórica "
            f"{e['tasa_teorica']:.5f}); semilla {e['semilla']}, muestra "
            f"{e['muestra_id']}"), ok


def t19():
    m = motor_de_referencia()
    v = len(m.vocabulario())
    completo = m.ranking_counting(10 ** 6)
    rechaza_cero = rechaza(lambda: m.ranking_counting(0))
    ok = (m.verificar_ranking() and len(completo) == v
          and completo == m.ranking_referencia(v) and rechaza_cero)
    return (f"coincide con sorted en los {v} términos; top_k=10^6 devuelve "
            f"{len(completo)}; top_k=0 rechazado: {rechaza_cero}"), ok


def t20():
    m = motor_de_referencia()
    antes = {t: en_los_cuatro_modos(m, t) for t in ("python", "pythom")}
    lista = m.sugerir("a", 2)
    exacta = m.busqueda_con_sugerencia("python")
    ausente = m.busqueda_con_sugerencia("pythom")
    despues = {t: en_los_cuatro_modos(m, t) for t in ("python", "pythom")}
    esperado = [("la", 1), ("y", 1), ("avl", 2), ("de", 2), ("un", 2)]
    ok = (lista == esperado and m.sugerir("pythom", 0) == []
          and exacta == (["D01"], []) and ausente == ([], [("python", 1)])
          and antes == despues)
    return (f"sugerir('a')={lista}; 'python' -> {exacta}; 'pythom' -> "
            f"{ausente}; IDs sin cambio: {antes == despues}"), ok


def t21():
    m = motor_de_referencia()
    vocabulario = m.vocabulario()
    ausentes = generar_ausentes(vocabulario, 200, 2026)
    terminos = vocabulario + ausentes
    iguales = sum(1 for t in terminos
                  if m.buscar(t, "bloom_hash") == m.buscar(t, "hash"))
    return (f"{iguales} de {len(terminos)} consultas (presentes y ausentes) "
            "coinciden"), iguales == len(terminos)


def t22():
    if not RESULTADOS_E3.exists():
        raise FileNotFoundError(
            "PENDIENTE: falta mediciones/resultados_E3.csv (correr "
            "mediciones/benchmark_e3.py)")
    with open(RESULTADOS_E3, encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        columnas = lector.fieldnames
        filas = list(lector)
    familias = sorted({f["familia"] for f in filas
                       if f["familia"] in ("A", "B")})
    escalas = {fam: sorted({int(f["D"]) for f in filas
                            if f["familia"] == fam and f["D"].isdigit()})
               for fam in familias}
    tiempos = [f for f in filas
               if f["unidad"] in ("ms", "ns/consulta", "ms/consulta")]
    minimo = min(int(f["repeticiones"]) for f in tiempos)
    obligatorias = {"familia", "D", "P", "V", "J", "M", "alfa", "Fmax",
                    "semilla", "unidad", "repeticiones", "python", "sistema"}
    ok = (familias == ["A", "B"] and all(len(e) >= 3 for e in escalas.values())
          and minimo >= 7 and obligatorias <= set(columnas)
          and {f["semilla"] for f in filas} == {"2026"})
    return (f"{len(filas)} filas; familias {familias}; escalas D {escalas}; "
            f"mínimo de repeticiones {minimo}; semilla 2026; unidades y "
            "entorno registrados"), ok


CASOS = [
    ("T01", "Corpus de referencia", "RT03",
     "cargar(datos/documentos_referencia.csv)", "IDs D01 a D06, únicos", t01),
    ("T02", "Consulta «busca»", "RT03, RT04, RT07, RT11",
     "buscar('busca') en los 4 modos", "[D01, D02, D03] en todos", t02),
    ("T03", "Consulta «palabras»", "RT02, RT03",
     "buscar('palabras') y frecuencia", "[D02, D03, D05, D06]; frecuencia 4",
     t03),
    ("T04", "Consulta «python»", "RT03",
     "buscar('python') y frecuencia", "[D01]; frecuencia 2", t04),
    ("T05", "Palabra inexistente", "RT04, RT07, RT16",
     "buscar('inexistente'), 'zzz', 'pythom'", "[] en los 4 modos", t05),
    ("T06", "Mayúsculas y acentos", "RT01, RT02",
     "PYTHON; «búsqueda» contra «busqueda»",
     "mayúsculas se unifican; acentos se conservan", t06),
    ("T07", "CSV inválido", "RT05",
     "cargar cada archivo de datos/invalidos/",
     "todos rechazados con mensaje; corpus anterior intacto", t07),
    ("T08", "Rotaciones AVL", "RT06, RT08, RT09",
     "insertar 30,20,10 / 10,20,30 / 30,10,20 / 10,30,20",
     "rotaciones LL, RR, LR, RL; raíz 20; in-order [10, 20, 30]", t08),
    ("T09", "Colisiones forzadas", "RT10, RT11",
     "tabla de 1 cubo con avl, hash, bloom",
     "las 3 claves se recuperan; la ausente da []", t09),
    ("T10", "Bloom positivos reales", "RT15, RT16",
     "bloom_podria_estar de cada término del corpus",
     "todos «quizá» (cero falsos negativos)", t10),
    ("T11", "Ranking de empate", "RT18, RT19",
     "ranking_counting(8) contra sorted",
     "misma lista; empates en orden alfabético", t11),
    ("T12", "Distancias conocidas", "RT21",
     "levenshtein de gato/pato, abc/abc, abc/ab",
     "1, 0 y 1", t12),
    ("T13", "Consulta «pythom»", "RT22, RT23",
     "sugerir('pythom')", "[('python', 1)]", t13),
    ("T14", "Reinicio con otro corpus", "RT05",
     "cargar un corpus de un documento y buscar términos viejos",
     "sin términos ni IDs residuales", t14),
    ("T15", "Corpus vacío o sin tokens", "RT05",
     "archivo vacío, solo encabezado, sin tokens, solo espacios",
     "4 rechazos con motivo; estado anterior intacto", t15),
    ("T16", "Consulta inválida", "RT01, RT02",
     "'', espacios, dos palabras, '!!!', None, 7",
     "ValueError claro; el motor sigue funcionando", t16),
    ("T17", "Diagnóstico y rehash", "RT10, RT12, RT13",
     "tabla de 2 cubos con 6 claves", "M=8, alfa=0.75, 2 rehashes, sin "
     "pérdidas", t17),
    ("T18", "Parámetros y tasa Bloom", "RT14, RT17",
     "20,000 palabras ausentes, semilla 2026",
     "n=35, m=336, k=7; tasa empírica cerca de la teórica; semilla y muestra",
     t18),
    ("T19", "Ranking completo y límites", "RT18, RT19, RT20",
     "ranking_counting(10^6), verificar_ranking(), top_k=0",
     "igual a sorted en todo V; top_k>V devuelve todos; k<=0 se rechaza",
     t19),
    ("T20", "Sugerencias límite y empate", "RT22, RT23",
     "sugerir('a', 2), max_dist=0, búsqueda exacta antes y después",
     "solo distancia <= 2; orden (distancia, término); IDs sin cambio", t20),
    ("T21", "Bloom integrado con hash", "RT16",
     "bloom_hash contra hash en 35 presentes y 200 ausentes",
     "mismas listas en todos los casos", t21),
    ("T22", "Reproducibilidad de mediciones", "Parte C (benchmarking)",
     "leer mediciones/resultados_E3.csv",
     "familias A y B, >= 3 escalas, D,P,V,J, semilla, >= 7 repeticiones, "
     "unidades y entorno", t22),
]


def _aplanar(suite):
    for elemento in suite:
        if isinstance(elemento, unittest.TestSuite):
            yield from _aplanar(elemento)
        else:
            yield elemento


def resultados_de_la_suite():
    """{clase: (pruebas, con_falla)} corriendo toda la suite."""
    suite = unittest.defaultTestLoader.discover(str(PRUEBAS))
    contador = {}
    for prueba in _aplanar(suite):          # antes de correr: el suite se
        clase = type(prueba).__name__       # vacía a medida que ejecuta
        total, malas = contador.get(clase, (0, 0))
        contador[clase] = (total + 1, malas)
    resultado = unittest.TestResult()
    suite.run(resultado)
    for prueba, _ in resultado.failures + resultado.errors:
        prueba = getattr(prueba, "test_case", prueba)   # falla en subTest
        clase = type(prueba).__name__
        total, malas = contador[clase]
        contador[clase] = (total, malas + 1)
    return contador, resultado


def resumen_de_la_suite(contador, prueba_id):
    clases = [c for c in contador if c.startswith(prueba_id)]
    total = sum(contador[c][0] for c in clases)
    malas = sum(contador[c][1] for c in clases)
    if not clases:
        return "sin clase de unittest", False
    return f"{total - malas} de {total} pruebas OK", malas == 0


def construir_matriz():
    contador, resultado = resultados_de_la_suite()
    filas = []
    for pid, nombre, req, entrada, esperado, funcion in CASOS:
        falla = "-"
        try:
            obtenido, cumple = funcion()
            estado = "OK" if cumple else "FALLA"
            if not cumple:
                falla = "lo obtenido no coincide con lo esperado"
        except FileNotFoundError as exc:
            obtenido, estado, falla = "-", "PENDIENTE", str(exc)
        except Exception as exc:  # noqa: BLE001 - se informa en la matriz
            obtenido, estado = "-", "FALLA"
            falla = f"{type(exc).__name__}: {exc}"
        texto_suite, suite_ok = resumen_de_la_suite(contador, pid)
        if estado == "OK" and not suite_ok:
            estado, falla = "FALLA", f"suite unittest: {texto_suite}"
        filas.append({
            "prueba": pid, "nombre": nombre, "requisitos": req,
            "entrada": entrada, "esperado": esperado,
            "obtenido": str(obtenido), "estado": estado, "falla": falla,
            "suite_unittest": texto_suite,
        })
    return filas, resultado


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=None,
                    help="guarda la matriz en este archivo CSV")
    args = ap.parse_args(argv)
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    filas, resultado = construir_matriz()
    for f in filas:
        print(f"{f['prueba']}  {f['estado']:<9} {f['nombre']}")
        print(f"      entrada : {f['entrada']}")
        print(f"      esperado: {f['esperado']}")
        print(f"      obtenido: {f['obtenido']}")
        print(f"      unittest: {f['suite_unittest']}")
        if f["falla"] != "-":
            print(f"      falla   : {f['falla']}")
    ok = sum(1 for f in filas if f["estado"] == "OK")
    print(f"\n{ok} de {len(filas)} pruebas T en OK; suite unittest: "
          f"{resultado.testsRun} pruebas, {len(resultado.failures)} "
          f"fallas, {len(resultado.errors)} errores.")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS,
                                      lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(filas)
        print(f"Matriz guardada en {args.csv}")
    return 0 if ok == len(filas) else 1


if __name__ == "__main__":
    sys.exit(main())
