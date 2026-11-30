"""Pruebas de aceptación de E3: T12, T13 y T20 (Levenshtein y sugerencias).

Cada clase indica la prueba T y los requisitos RT que comprueba:
    T12 (RT21): distancias conocidas y propiedades de la distancia.
    T13 (RT22, RT23): la consulta «pythom» sugiere «python» a distancia 1.
    T20 (RT22, RT23): solo distancia <= max_dist, orden (distancia,
        término), empates y consulta exacta que no altera los IDs.
Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s pruebas -v
"""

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
for ruta in (str(RAIZ), str(PRUEBAS)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import interfaz_evaluacion as adaptador  # noqa: E402
from src import levenshtein as modulo_lev  # noqa: E402
from src.levenshtein import (  # noqa: E402
    construir_tabla, levenshtein, reconstruir, sugerir_en, validar_max_dist,
)
from src.motor import MODOS, MotorBusqueda  # noqa: E402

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
