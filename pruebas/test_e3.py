"""Pruebas de aceptación de E3: T12, T13, T20 y T22.

Cada clase indica la prueba T y los requisitos RT que comprueba:
    T12 (RT21): distancias conocidas y propiedades de la distancia.
    T13 (RT22, RT23): la consulta «pythom» sugiere «python» a distancia 1.
    T20 (RT22, RT23): solo distancia <= max_dist, orden (distancia,
        término), empates y consulta exacta que no altera los IDs.
    T22: las mediciones son reproducibles y registran generador, semilla,
        familias A y B, D, P, V, J, repeticiones, unidades y entorno.
Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s pruebas -v
"""

import contextlib
import csv
import io
import random
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

PRUEBAS = Path(__file__).resolve().parent
RAIZ = PRUEBAS.parent
for ruta in (str(RAIZ), str(PRUEBAS), str(RAIZ / "datos"),
             str(RAIZ / "mediciones")):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import benchmark  # noqa: E402
import benchmark_e3  # noqa: E402
import generador_corpus  # noqa: E402
import interfaz_evaluacion as adaptador  # noqa: E402
from src import levenshtein as modulo_lev  # noqa: E402
from src.levenshtein import (  # noqa: E402
    construir_tabla, levenshtein, reconstruir, sugerir_en, validar_max_dist,
)
from src.motor import MODOS, MotorBusqueda  # noqa: E402
from src.tabla_hash import TablaHash  # noqa: E402

REFERENCIA = RAIZ / "datos" / "documentos_referencia.csv"
IDS_DUPLICADOS = RAIZ / "datos" / "invalidos" / "ids_duplicados.csv"


def oraculo(a, b):
    """Distancia de edición por recursión con memoria (otra forma de
    pensarla): sirve como juez independiente de la tabla."""
    @lru_cache(maxsize=None)
    def f(i, j):
        if i == 0:
            return j
        if j == 0:
            return i
        if a[i - 1] == b[j - 1]:
            return f(i - 1, j - 1)
        return 1 + min(f(i - 1, j), f(i, j - 1), f(i - 1, j - 1))
    return f(len(a), len(b))


def aplicar(a, operaciones):
    """Aplica la lista de operaciones a `a` y devuelve la palabra obtenida.
    Comprueba de paso que las operaciones leen exactamente `a`."""
    leidas, escritas = [], []
    for op in operaciones:
        if op[0] == "M":
            leidas.append(op[1])
            escritas.append(op[1])
        elif op[0] == "S":
            leidas.append(op[1])
            escritas.append(op[2])
        elif op[0] == "D":
            leidas.append(op[1])
        elif op[0] == "I":
            escritas.append(op[1])
        else:
            raise AssertionError(f"Operación desconocida: {op!r}")
    assert "".join(leidas) == a, (a, operaciones)
    return "".join(escritas)


def palabra_al_azar(azar, alfabeto, largo_max):
    return "".join(azar.choice(alfabeto)
                   for _ in range(azar.randint(0, largo_max)))


def sugerir_por_fuerza_bruta(vocabulario, consulta, max_dist):
    """Juez independiente: todo el vocabulario, sin poda, con el oráculo."""
    return sorted(
        ((t, oraculo(consulta, t)) for t in vocabulario
         if oraculo(consulta, t) <= max_dist),
        key=lambda par: (par[1], par[0]))


class T12DistanciasConocidas(unittest.TestCase):
    """T12 (RT21): gato/pato=1; abc/abc=0; abc/ab=1 y más."""

    CASOS = [
        ("gato", "pato", 1),
        ("abc", "abc", 0),
        ("abc", "ab", 1),
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("a", "b", 1),
        ("algoritmo", "algoritmo", 0),
        ("kitten", "sitting", 3),
        ("motor", "monitor", 2),
        ("consulta", "consuelo", 3),
        ("pythom", "python", 1),
    ]

    def test_distancias_conocidas(self):
        for a, b, esperado in self.CASOS:
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein(a, b), esperado)
                self.assertEqual(levenshtein(b, a), esperado)

    def test_tabla_gato_pato_completa(self):
        esperada = [
            [0, 1, 2, 3, 4],
            [1, 1, 2, 3, 4],
            [2, 2, 1, 2, 3],
            [3, 3, 2, 1, 2],
            [4, 4, 3, 2, 1],
        ]
        self.assertEqual(construir_tabla("gato", "pato"), esperada)

    def test_bordes_de_la_tabla(self):
        dp = construir_tabla("consulta", "consuelo")
        self.assertEqual(len(dp), 9)
        self.assertTrue(all(len(fila) == 9 for fila in dp))
        for i in range(9):
            self.assertEqual(dp[i][0], i)
            self.assertEqual(dp[0][i], i)
        self.assertEqual(dp[8][8], 3)

    def test_acentos_son_letras_distintas(self):
        # La distancia compara letras tal cual; no quita acentos.
        self.assertEqual(levenshtein("canción", "cancion"), 1)
        self.assertEqual(levenshtein("árbol", "arbol"), 1)

    def test_contra_oraculo_en_pares_al_azar(self):
        azar = random.Random(2026)
        for _ in range(1500):
            a = palabra_al_azar(azar, "abcáñ ", 9)
            b = palabra_al_azar(azar, "abcáñ ", 9)
            d = levenshtein(a, b)
            self.assertEqual(d, oraculo(a, b), (a, b))
            self.assertEqual(d, levenshtein(b, a), (a, b))
            self.assertGreaterEqual(d, abs(len(a) - len(b)), (a, b))
            self.assertLessEqual(d, max(len(a), len(b)), (a, b))
            self.assertEqual(d == 0, a == b, (a, b))

    def test_desigualdad_triangular(self):
        azar = random.Random(7)
        for _ in range(400):
            a, b, c = (palabra_al_azar(azar, "abc", 6) for _ in range(3))
            self.assertLessEqual(levenshtein(a, c),
                                 levenshtein(a, b) + levenshtein(b, c))

    def test_reconstruir_conocido(self):
        dp = construir_tabla("gato", "pato")
        self.assertEqual(reconstruir("gato", "pato", dp),
                         [("S", "g", "p"), ("M", "a"), ("M", "t"),
                          ("M", "o")])

    def test_reconstruir_transforma_y_cuesta_la_distancia(self):
        azar = random.Random(11)
        pares = [("consulta", "consuelo"), ("python", "piston"),
                 ("indice", "indicio"), ("", "abc"), ("abc", ""),
                 ("", ""), ("abc", "abc")]
        pares += [(palabra_al_azar(azar, "abcd", 8),
                   palabra_al_azar(azar, "abcd", 8)) for _ in range(500)]
        for a, b in pares:
            with self.subTest(a=a, b=b):
                dp = construir_tabla(a, b)
                operaciones = reconstruir(a, b, dp)
                self.assertEqual(aplicar(a, operaciones), b)
                costo = sum(1 for op in operaciones if op[0] != "M")
                self.assertEqual(costo, dp[len(a)][len(b)])

    def test_entradas_invalidas(self):
        for malo in (None, 7, b"abc", ["a"], 1.5):
            with self.subTest(malo=malo):
                with self.assertRaises(ValueError):
                    levenshtein(malo, "abc")
                with self.assertRaises(ValueError):
                    levenshtein("abc", malo)
                with self.assertRaises(ValueError):
                    construir_tabla(malo, "abc")


class BaseMotor(unittest.TestCase):
    def setUp(self):
        self.motor = MotorBusqueda()
        self.motor.reiniciar_corpus(REFERENCIA)


class T13ConsultaPythom(BaseMotor):
    """T13 (RT22, RT23): «pythom» sugiere «python» a distancia 1."""

    def test_motor_sugiere_python(self):
        self.assertEqual(self.motor.sugerir("pythom"), [("python", 1)])
        self.assertIn(("python", 1), self.motor.sugerir("pythom", 2))

    def test_misma_normalizacion_que_la_busqueda_exacta(self):
        for escrito in ("PYTHOM", "Pythom", "  pythom  ", "pythom!"):
            with self.subTest(escrito=escrito):
                self.assertEqual(self.motor.sugerir(escrito),
                                 [("python", 1)])

    def test_adaptador_de_evaluacion(self):
        adaptador.cargar(REFERENCIA)
        resultado = adaptador.sugerir("pythom")
        self.assertEqual(resultado, [("python", 1)])
        self.assertIsInstance(resultado, list)
        self.assertIsInstance(resultado[0], tuple)
        self.assertIsInstance(resultado[0][0], str)
        self.assertIsInstance(resultado[0][1], int)
        self.assertEqual(adaptador.sugerir("pythom", max_dist=1),
                         [("python", 1)])

    def test_busqueda_con_sugerencia_de_pythom(self):
        for modo in MODOS:
            with self.subTest(modo=modo):
                ids, sugerencias = self.motor.busqueda_con_sugerencia(
                    "pythom", modo=modo)
                self.assertEqual(ids, [])
                self.assertEqual(sugerencias, [("python", 1)])

    def test_otras_correcciones_del_corpus_de_referencia(self):
        casos = {"dato": ("datos", 1), "hasj": ("hash", 1),
                 "arbol": ("árbol", 1), "busqeda": ("búsqueda", 2)}
        for escrito, esperado in casos.items():
            with self.subTest(escrito=escrito):
                self.assertIn(esperado, self.motor.sugerir(escrito))

    def test_demo_e3_por_consola(self):
        salida = subprocess.run(
            [sys.executable, "-m", "src.main", "--demo-e3"], cwd=RAIZ,
            capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout
        self.assertIn("'pythom' -> IDs exactos [], sugerencias "
                      "[('python', 1)]", salida)
        self.assertIn("'python' -> IDs exactos ['D01'], sugerencias []",
                      salida)
        self.assertIn("Distancia = dp[4][4] = 1", salida)


class T20SugerenciasLimiteYEmpate(BaseMotor):
    """T20 (RT22, RT23): solo distancia <= 2, orden (distancia, término),
    y la consulta exacta no altera los IDs."""

    def test_solo_distancia_menor_o_igual_a_max_dist(self):
        vocabulario = self.motor.vocabulario()
        azar = random.Random(2026)
        consultas = ["pythom", "a", "de", "zzzzzz", "ordenas", "indic",
                     "hash", "edicion", "documento"]
        consultas += [palabra_al_azar(azar, "abcdeilmnoprst", 9) or "a"
                      for _ in range(40)]
        for consulta in consultas:
            for max_dist in (0, 1, 2, 3):
                with self.subTest(consulta=consulta, max_dist=max_dist):
                    lista = self.motor.sugerir(consulta, max_dist)
                    for termino, distancia in lista:
                        self.assertIn(termino, vocabulario)
                        self.assertLessEqual(distancia, max_dist)
                        self.assertEqual(distancia,
                                         oraculo(consulta, termino))
                    self.assertEqual(
                        lista,
                        sugerir_por_fuerza_bruta(vocabulario, consulta,
                                                 max_dist))

    def test_max_dist_cero_es_solo_la_palabra_exacta(self):
        self.assertEqual(self.motor.sugerir("pythom", 0), [])
        self.assertEqual(self.motor.sugerir("python", 0), [("python", 0)])

    def test_orden_por_distancia_y_luego_alfabetico(self):
        esperado = [("la", 1), ("y", 1), ("avl", 2), ("de", 2), ("un", 2)]
        self.assertEqual(self.motor.sugerir("a", 2), esperado)
        self.assertEqual(self.motor.sugerir("a", 1), [("la", 1), ("y", 1)])
        self.assertEqual(
            self.motor.sugerir("de", 2),
            [("de", 0), ("la", 2), ("un", 2), ("y", 2)])

    def test_empate_no_depende_del_orden_del_vocabulario(self):
        palabras = ["zeta", "beta", "meta", "seta", "eta", "etapa"]
        esperado = [("eta", 0), ("beta", 1), ("meta", 1), ("seta", 1),
                    ("zeta", 1), ("etapa", 2)]
        azar = random.Random(5)
        for _ in range(20):
            azar.shuffle(palabras)
            self.assertEqual(sugerir_en(palabras, "eta", 2), esperado)

    def test_acentos_no_se_ignoran(self):
        self.assertEqual(self.motor.sugerir("arbol", 1), [("árbol", 1)])
        self.assertEqual(self.motor.sugerir("indice", 1), [("índice", 1)])

    def test_poda_por_longitud_no_cambia_el_resultado(self):
        azar = random.Random(99)
        vocabulario = sorted({palabra_al_azar(azar, "abcd", 8) or "a"
                              for _ in range(300)})
        for _ in range(200):
            consulta = palabra_al_azar(azar, "abcd", 8) or "a"
            for max_dist in (0, 1, 2, 3):
                self.assertEqual(
                    sugerir_en(vocabulario, consulta, max_dist, podar=True),
                    sugerir_en(vocabulario, consulta, max_dist,
                               podar=False),
                    (consulta, max_dist))

    def test_la_poda_si_evita_calcular_tablas(self):
        vocabulario = self.motor.vocabulario()
        with mock.patch.object(modulo_lev, "levenshtein",
                               wraps=modulo_lev.levenshtein) as espia:
            sugerir_en(vocabulario, "a", 2, podar=False)
            sin_poda = espia.call_count
            espia.reset_mock()
            sugerir_en(vocabulario, "a", 2, podar=True)
            con_poda = espia.call_count
        self.assertEqual(sin_poda, len(vocabulario))
        self.assertLess(con_poda, sin_poda)
        # Con poda solo se calculan los términos de largo 1 a 3.
        esperados = sum(1 for t in vocabulario if len(t) <= 3)
        self.assertEqual(con_poda, esperados)

    def test_consulta_exacta_no_altera_los_ids(self):
        vocabulario = self.motor.vocabulario()
        ausentes = ["pythom", "zzzzzz", "dato", "hasj"]
        antes = {(t, m): self.motor.buscar(t, m)
                 for t in vocabulario + ausentes for m in MODOS}
        estado = self.motor._estado
        for termino in vocabulario + ausentes:
            self.motor.sugerir(termino)
            self.motor.busqueda_con_sugerencia(termino)
        self.assertIs(self.motor._estado, estado)
        despues = {(t, m): self.motor.buscar(t, m)
                   for t in vocabulario + ausentes for m in MODOS}
        self.assertEqual(antes, despues)

    def test_palabra_presente_no_recibe_sugerencias(self):
        for termino in self.motor.vocabulario():
            for modo in MODOS:
                with self.subTest(termino=termino, modo=modo):
                    ids, sugerencias = self.motor.busqueda_con_sugerencia(
                        termino, modo=modo)
                    self.assertEqual(ids, self.motor.buscar(termino, modo))
                    self.assertTrue(ids)
                    self.assertEqual(sugerencias, [])

    def test_palabra_ausente_conserva_lista_exacta_vacia(self):
        for consulta in ("pythom", "zzzzzz", "dato", "a"):
            for modo in MODOS:
                with self.subTest(consulta=consulta, modo=modo):
                    ids, sugerencias = self.motor.busqueda_con_sugerencia(
                        consulta, modo=modo)
                    self.assertEqual(ids, [])
                    self.assertEqual(ids, self.motor.buscar(consulta, modo))
                    self.assertEqual(sugerencias,
                                     self.motor.sugerir(consulta))

    def test_sin_sugerencias_cuando_nada_esta_cerca(self):
        self.assertEqual(self.motor.sugerir("zzzzzz"), [])
        self.assertEqual(self.motor.busqueda_con_sugerencia("zzzzzz"),
                         ([], []))

    def test_max_dist_invalido(self):
        for malo in (-1, 1.5, True, False, "2", None, [2]):
            with self.subTest(malo=malo):
                with self.assertRaises(ValueError) as ctx:
                    self.motor.sugerir("pythom", malo)
                self.assertTrue(str(ctx.exception).strip())
                with self.assertRaises(ValueError):
                    validar_max_dist(malo)
                with self.assertRaises(ValueError):
                    adaptador.cargar(REFERENCIA)
                    adaptador.sugerir("pythom", malo)

    def test_consulta_invalida_como_en_la_busqueda_exacta(self):
        for consulta in ("", "   ", "dos palabras", "!!!", "_", None, 7):
            with self.subTest(consulta=consulta):
                with self.assertRaises(ValueError) as ctx:
                    self.motor.sugerir(consulta)
                self.assertTrue(str(ctx.exception).strip())
                with self.assertRaises(ValueError):
                    self.motor.busqueda_con_sugerencia(consulta)
        with self.assertRaises(ValueError):
            self.motor.busqueda_con_sugerencia("pythom", modo="inexistente")
        self.assertEqual(self.motor.sugerir("pythom"), [("python", 1)])

    def test_sin_corpus_cargado(self):
        with self.assertRaises(ValueError):
            MotorBusqueda().sugerir("pythom")
        with self.assertRaises(ValueError):
            MotorBusqueda().busqueda_con_sugerencia("pythom")

    def test_carga_fallida_conserva_las_sugerencias_anteriores(self):
        with self.assertRaises(ValueError):
            self.motor.reiniciar_corpus(IDS_DUPLICADOS)
        self.assertEqual(self.motor.sugerir("pythom"), [("python", 1)])

    def test_nueva_carga_no_deja_terminos_residuales(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "otro.csv"
            ruta.write_text(
                "doc_id,title,body\nX1,Cebra,Zorro cebra zorros\n",
                encoding="utf-8")
            self.motor.reiniciar_corpus(ruta)
        self.assertEqual(self.motor.sugerir("pythom"), [])
        self.assertEqual(self.motor.sugerir("zebra"), [("cebra", 1)])
        self.assertEqual(self.motor.sugerir("zorra", 1),
                         [("zorro", 1)])


# Parámetros chicos para que T22 corra en pocos segundos.
ARGS_CHICOS = [
    "--familias", "A,B", "--docs", "12,24,36", "--semilla", "2026",
    "--repeticiones", "7", "--consultas", "10", "--sugerencias", "3",
    "--v-barrido", "30,60", "--fmax-barrido", "4,40", "--zipf", "1.0,2.0",
    "--docs-desiguales", "15",
]
UNIDADES_DE_TIEMPO = {"ms", "ns/consulta", "ms/consulta"}
UNIDADES_VALIDAS = UNIDADES_DE_TIEMPO | {"terminos", "claves"}


def correr_benchmark_e3(argumentos, salida):
    """Ejecuta benchmark_e3.main sin ensuciar la consola de las pruebas."""
    with contextlib.redirect_stdout(io.StringIO()):
        codigo = benchmark_e3.main(argumentos + ["--salida", str(salida)])
    return codigo


class T22ReproducibilidadDeMediciones(unittest.TestCase):
    """T22: generador, semilla, familias A/B, D, P, V, J, repeticiones y
    unidades quedan registrados; las mediciones son reproducibles."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.csv = Path(cls._tmp.name) / "resultados.csv"
        cls.codigo = correr_benchmark_e3(ARGS_CHICOS, cls.csv)
        with open(cls.csv, encoding="utf-8", newline="") as archivo:
            lector = csv.DictReader(archivo)
            cls.columnas = lector.fieldnames
            cls.filas = list(lector)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_termina_bien_y_escribe_el_csv(self):
        self.assertEqual(self.codigo, 0)
        self.assertGreater(len(self.filas), 100)
        self.assertEqual(self.columnas, benchmark_e3.COLUMNAS)

    def test_columnas_obligatorias(self):
        for columna in ("familia", "D", "P", "V", "J", "M", "alfa", "Fmax",
                        "semilla", "unidad", "repeticiones", "mediana",
                        "q1", "q3", "iqr", "python", "sistema", "cpus"):
            self.assertIn(columna, self.columnas)
        for columna in ("familia", "D", "P", "V", "J", "semilla", "unidad",
                        "repeticiones"):
            self.assertIn(columna, benchmark.COLUMNAS)

    def test_dos_familias_y_tres_escalas(self):
        base = [f for f in self.filas if f["escenario"] == "sugerencias"]
        self.assertEqual({f["familia"] for f in base}, {"A", "B"})
        for familia in "AB":
            escalas = {f["D"] for f in base if f["familia"] == familia}
            self.assertEqual(escalas, {"12", "24", "36"})

    def test_d_p_v_j_son_enteros_positivos_en_las_dos_familias(self):
        for fila in self.filas:
            if fila["familia"] not in ("A", "B"):
                continue
            for columna in ("D", "P", "V", "J", "Fmax", "M"):
                with self.subTest(columna=columna, fila=fila["etapa"]):
                    self.assertGreater(int(fila[columna]), 0)
            self.assertGreaterEqual(int(fila["J"]), int(fila["V"]))
            self.assertGreaterEqual(int(fila["P"]), int(fila["J"]))

    def test_semilla_unidades_y_repeticiones_en_cada_fila(self):
        for fila in self.filas:
            self.assertEqual(fila["semilla"], "2026")
            self.assertIn(fila["unidad"], UNIDADES_VALIDAS)
            if fila["unidad"] in UNIDADES_DE_TIEMPO:
                self.assertGreaterEqual(int(fila["repeticiones"]), 7)
                self.assertLessEqual(float(fila["q1"]),
                                     float(fila["mediana"]))
                self.assertLessEqual(float(fila["mediana"]),
                                     float(fila["q3"]))
                self.assertAlmostEqual(
                    float(fila["iqr"]),
                    float(fila["q3"]) - float(fila["q1"]), delta=0.002)

    def test_entorno_registrado_en_cada_fila(self):
        esperado = benchmark.entorno()
        for fila in self.filas:
            self.assertEqual(fila["python"], esperado["python"])
            self.assertEqual(fila["sistema"], esperado["sistema"])
            self.assertEqual(fila["cpus"], str(esperado["cpus"]))

    def test_estan_todos_los_escenarios_de_e3(self):
        escenarios = {f["escenario"] for f in self.filas}
        self.assertIn("sugerencias", escenarios)
        self.assertIn("colisiones_desfavorables", escenarios)
        self.assertIn("ranking_sintetico", escenarios)
        self.assertTrue(any(e.startswith("frecuencias_desiguales")
                            for e in escenarios))
        self.assertTrue(any(e.startswith("perfiles_Q")
                            for e in escenarios))

    def test_escenario_de_colisiones_tiene_cadenas_mas_largas(self):
        largas = {}
        for fila in self.filas:
            if fila["conjunto"] == "cadena_maxima":
                clave = (fila["familia"], fila["D"])
                largas.setdefault(clave, {})[fila["estructura"]] = \
                    float(fila["mediana"])
        self.assertEqual(len(largas), 6)
        for clave, par in largas.items():
            self.assertGreater(par["hash_cadenas_largas"],
                               par["hash_normal"], clave)

    def test_perfiles_q_dos_perfiles_y_modelo_b_mas_q_por_t(self):
        filas = [f for f in self.filas if f["etapa"] == "perfil_Q"
                 and f["familia"] == "B" and f["D"] == "36"]
        self.assertEqual({f["estructura"] for f in filas},
                         {"avl", "hash", "bloom_hash"})
        for estructura in ("avl", "hash", "bloom_hash"):
            por = {f["conjunto"]: float(f["mediana"]) for f in filas
                   if f["estructura"] == estructura}
            B = por["B = construir índice y estructura"]
            t = por["t = costo medio por consulta"]
            for q in benchmark_e3.PERFILES_Q:
                estimado = por[f"T = B + Q·t estimado, Q={q}"]
                self.assertAlmostEqual(estimado, B + q * t * 1e-6,
                                       delta=0.1 * estimado, msg=estructura)
            self.assertLess(por["T = B + Q·t estimado, Q=1000"],
                            por["T = B + Q·t estimado, Q=1000000"])
        self.assertEqual(len(benchmark_e3.PERFILES_Q), 2)

    def test_el_mismo_corpus_con_la_misma_semilla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            primero = benchmark_e3.preparar("A", 30, 2026, carpeta)
            segundo = benchmark_e3.preparar("A", 30, 2026, carpeta)
            otro = benchmark_e3.preparar("A", 30, 7, carpeta)
        self.assertEqual(primero.sha, segundo.sha)
        self.assertEqual(primero.base, segundo.base)
        self.assertNotEqual(primero.sha, otro.sha)
        self.assertEqual(primero.meta["semilla"], 2026)

    def test_segunda_corrida_da_las_mismas_cifras_de_corpus(self):
        with tempfile.TemporaryDirectory() as carpeta:
            salida = Path(carpeta) / "otra.csv"
            self.assertEqual(correr_benchmark_e3(ARGS_CHICOS, salida), 0)
            with open(salida, encoding="utf-8", newline="") as archivo:
                otras = list(csv.DictReader(archivo))

        def descripcion(filas):
            return sorted({(f["escenario"], f["familia"], f["D"], f["P"],
                            f["V"], f["J"], f["M"], f["alfa"], f["Fmax"])
                           for f in filas})
        self.assertEqual(descripcion(self.filas), descripcion(otras))
        self.assertEqual(len(self.filas), len(otras))

    def test_parametros_invalidos_se_rechazan(self):
        casos = [
            ["--repeticiones", "6"],
            ["--docs", "10,20"],
            ["--familias", "C"],
            ["--docs", "diez,20,30"],
        ]
        for extra in casos:
            with self.subTest(extra=extra):
                with tempfile.TemporaryDirectory() as carpeta:
                    with contextlib.redirect_stderr(io.StringIO()):
                        codigo = correr_benchmark_e3(
                            ARGS_CHICOS + extra, Path(carpeta) / "x.csv")
                    self.assertEqual(codigo, 1)
                    self.assertFalse((Path(carpeta) / "x.csv").exists())

    def test_consultas_de_sugerencia_tienen_un_solo_error(self):
        azar = random.Random(3)
        palabras = ["a", "ab", "casa", "python", "algoritmos", "zeta"] * 40
        for palabra in palabras:
            con_error = benchmark_e3._con_un_error(palabra, azar)
            self.assertEqual(levenshtein(palabra, con_error), 1,
                             (palabra, con_error))
        with tempfile.TemporaryDirectory() as carpeta:
            p = benchmark_e3.preparar("B", 20, 2026, carpeta)
        grupos = benchmark_e3.consultas_de_sugerencia(p.indice, 2026, 3)
        self.assertIn("ausentes", grupos)
        for nombre, consultas in grupos.items():
            self.assertTrue(consultas, nombre)
            for consulta in consultas:
                self.assertEqual(consulta, consulta.casefold())
                if nombre.startswith("typos"):
                    self.assertTrue(any(
                        levenshtein(consulta, t) == 1 for t in p.indice),
                        consulta)

    def test_pares_sinteticos_tienen_v_y_fmax_exactos(self):
        pares = benchmark_e3.pares_sinteticos(500, 4321, 2026)
        self.assertEqual(len(pares), 500)
        self.assertEqual(max(f for _, f in pares), 4321)
        terminos = [t for t, _ in pares]
        self.assertEqual(terminos, sorted(terminos))
        self.assertEqual(pares, benchmark_e3.pares_sinteticos(500, 4321,
                                                              2026))


class T22SeDetieneSiLasSalidasDifieren(unittest.TestCase):
    """T22: antes de comparar velocidades se comprueba que las salidas
    sean iguales; si no, el experimento se detiene."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.p = benchmark_e3.preparar("B", 20, 2026, cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_sugerencias_con_poda_distinta(self):
        original = benchmark_e3.sugerir_en

        def torcido(vocabulario, consulta, max_dist=2, podar=True):
            resultado = original(vocabulario, consulta, max_dist, podar)
            return resultado if podar else resultado + [("zzz", 0)]

        with mock.patch.object(benchmark_e3, "sugerir_en", torcido):
            with self.assertRaises(AssertionError):
                benchmark_e3.escenario_sugerencias(self.p, 7, 2, 2026)

    def test_sugerencias_con_motor_distinto(self):
        with mock.patch.object(MotorBusqueda, "sugerir",
                               return_value=[("zzz", 9)]):
            with self.assertRaises(AssertionError):
                benchmark_e3.escenario_sugerencias(self.p, 7, 2, 2026)

    def test_sugerencias_cuentan_bien_los_terminos_comparados(self):
        filas, comparaciones = benchmark_e3.escenario_sugerencias(
            self.p, 7, 3, 2026)
        grupos = benchmark_e3.consultas_de_sugerencia(
            self.p.indice, 2026, 3)
        self.assertEqual(comparaciones,
                         sum(len(c) for c in grupos.values()))
        vocabulario = list(self.p.indice)
        for f in filas:
            if f["estructura"] != "terminos_comparados_con_poda":
                continue
            consultas = grupos[f["conjunto"]]
            esperado = sum(
                sum(1 for t in vocabulario if abs(len(t) - len(c)) <= 2)
                for c in consultas) / len(consultas)
            self.assertAlmostEqual(f["mediana"], esperado, places=2)
            self.assertLessEqual(f["mediana"], len(vocabulario))

    def test_colisiones_cuentan_las_comparaciones(self):
        filas, comparaciones = benchmark_e3.escenario_colisiones(
            self.p, 7, 10, 2026)
        grupos = benchmark_e3.b.armar_consultas(self.p.indice, 10, 2026)
        self.assertEqual(comparaciones,
                         sum(len(g) for g in grupos.values()))
        self.assertEqual(len(filas), 6)

    def test_colisiones_con_tabla_distinta(self):
        class Mala(TablaHash):
            def hash_buscar(self, clave):
                return ["X"]

        with mock.patch.object(benchmark_e3, "TablaHash", Mala):
            with self.assertRaises(AssertionError):
                benchmark_e3.escenario_colisiones(self.p, 7, 10, 2026)

    def test_ranking_sintetico_con_orden_distinto(self):
        def al_reves(pares):
            return list(reversed(
                benchmark_e3.ranking_referencia(pares, len(pares))))

        with mock.patch.object(benchmark_e3, "ordenar_por_frecuencia",
                               al_reves):
            with self.assertRaises(AssertionError):
                benchmark_e3.escenario_ranking_sintetico(
                    [30], [5], 30, 5, 7, 2026)

    def test_corpus_generado_coincide_con_el_generador(self):
        filas, _ = generador_corpus.generar_corpus("B", 20, 2026)
        self.assertEqual(len(self.p.documentos), len(filas))


if __name__ == "__main__":
    unittest.main(verbosity=2)
