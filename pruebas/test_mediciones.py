"""Pruebas del generador de corpus y del benchmark (E2; apoyan T22 de E3).

Comprueban lo que hace confiable un experimento: que el corpus sea
reproducible con la misma semilla, que las dos familias tengan la forma
prometida, que localizar sin copiar dé lo mismo que buscar, y que el
benchmark se detenga si dos métodos devuelven resultados distintos.
Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s pruebas -v
"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PRUEBAS = Path(__file__).resolve().parent
RAIZ = PRUEBAS.parent
for ruta in (str(RAIZ), str(RAIZ / "datos"), str(RAIZ / "mediciones")):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import benchmark  # noqa: E402
import generador_corpus as gen  # noqa: E402
from src.carga import Documento, cargar_documentos  # noqa: E402
from src.indice import construir_indice  # noqa: E402
from src.motor import MotorBusqueda  # noqa: E402
from src.tabla_hash import TablaHash  # noqa: E402

REFERENCIA = RAIZ / "datos" / "documentos_referencia.csv"


def indice_de(filas):
    return construir_indice([Documento(*fila) for fila in filas])


class GeneradorReproducible(unittest.TestCase):
    def test_misma_semilla_mismo_csv_byte_a_byte(self):
        with tempfile.TemporaryDirectory() as carpeta:
            hashes = []
            for nombre in ("uno.csv", "dos.csv"):
                filas, _ = gen.generar_corpus("A", 50, 2026)
                ruta = Path(carpeta) / nombre
                hashes.append(gen.escribir_csv(ruta, filas))
            self.assertEqual(hashes[0], hashes[1])
            crudo = (Path(carpeta) / "uno.csv").read_bytes()
            self.assertEqual(hashlib.sha256(crudo).hexdigest(), hashes[0])
            self.assertNotIn(b"\r", crudo)

    def test_otra_semilla_da_otro_corpus(self):
        a, _ = gen.generar_corpus("A", 30, 1)
        b, _ = gen.generar_corpus("A", 30, 2)
        self.assertNotEqual(a, b)

    def test_el_motor_carga_el_csv_generado(self):
        for familia in ("A", "B"):
            with tempfile.TemporaryDirectory() as carpeta:
                filas, meta = gen.generar_corpus(familia, 40, 7)
                ruta = Path(carpeta) / "c.csv"
                gen.escribir_csv(ruta, filas)
                self.assertEqual(len(cargar_documentos(ruta)), 40)
                motor = MotorBusqueda()
                motor.reiniciar_corpus(ruta)
                self.assertTrue(motor.verificar_ranking())
                self.assertEqual(meta["familia"], familia)
                self.assertEqual(len(set(f[0] for f in filas)), 40)

    def test_los_corpus_de_la_familia_a_estan_anidados(self):
        chico, _ = gen.generar_corpus("A", 100, 2026)
        grande, _ = gen.generar_corpus("A", 300, 2026)
        self.assertEqual(chico, grande[:100])

    def test_parametros_invalidos(self):
        invalidos = [
            ("C", 10, 1), ("A", 0, 1), ("A", -3, 1), ("A", "10", 1),
            ("A", True, 1), ("A", 10, 1.5), ("A", 10, None),
        ]
        for familia, docs, semilla in invalidos:
            with self.assertRaises(ValueError, msg=(familia, docs)):
                gen.generar_corpus(familia, docs, semilla)
        with self.assertRaises(ValueError):
            gen.generar_corpus("A", 10, 1, vocabulario=0)

    def test_linea_de_comandos(self):
        with tempfile.TemporaryDirectory() as carpeta:
            salida = str(Path(carpeta) / "x.csv")
            with mock.patch("builtins.print"):
                self.assertEqual(gen.main(
                    ["--familia", "B", "--docs", "20", "--salida", salida]),
                    0)
                self.assertEqual(gen.main(
                    ["--familia", "A", "--docs", "0", "--salida", salida]),
                    1)
            self.assertEqual(len(cargar_documentos(salida)), 20)


class FamiliasControladas(unittest.TestCase):
    def test_familia_a_vocabulario_casi_constante_y_p_crece(self):
        chico = indice_de(gen.generar_corpus("A", 500, 2026)[0])
        grande = indice_de(gen.generar_corpus("A", 2000, 2026)[0])
        v1, v2 = len(chico), len(grande)
        self.assertLessEqual(v2, gen.V_FAMILIA_A)
        self.assertGreaterEqual(v1, 0.9 * v2)           # V casi constante
        p1 = sum(f for f, _ in chico.values())
        p2 = sum(f for f, _ in grande.values())
        self.assertAlmostEqual(p2 / p1, 4.0, delta=0.01)   # P ~ D
        fmax1 = max(f for f, _ in chico.values())
        fmax2 = max(f for f, _ in grande.values())
        self.assertGreater(fmax2, 3 * fmax1)             # posteos largos

    def test_familia_a_tiene_frecuencias_muy_desiguales(self):
        indice = indice_de(gen.generar_corpus("A", 1000, 2026)[0])
        frecuencias = sorted((f for f, _ in indice.values()), reverse=True)
        mediana = frecuencias[len(frecuencias) // 2]
        self.assertGreater(frecuencias[0], 50 * mediana)

    def test_familia_b_v_crece_y_los_posteos_son_pequenos(self):
        chico = indice_de(gen.generar_corpus("B", 200, 2026)[0])
        grande = indice_de(gen.generar_corpus("B", 1000, 2026)[0])
        self.assertGreater(len(grande), 4 * len(chico))
        for indice in (chico, grande):
            j = sum(len(ids) for _, ids in indice.values())
            self.assertLess(j / len(indice), 12)         # listas cortas
            self.assertLess(max(f for f, _ in indice.values()), 40)


class LocalizarSinCopiar(unittest.TestCase):
    def setUp(self):
        self.motor = MotorBusqueda()
        self.motor.reiniciar_corpus(REFERENCIA)

    def test_localizar_da_lo_mismo_que_buscar(self):
        for termino in self.motor.vocabulario() + ["ausente", "zzz"]:
            esperado = self.motor.buscar(termino, "avl")
            en_avl = self.motor.arbol.localizar(termino)
            en_hash = self.motor.tabla.hash_localizar(termino)
            if esperado:
                self.assertEqual(en_avl, esperado)
                self.assertEqual(en_hash, esperado)
            else:
                self.assertIsNone(en_avl)
                self.assertIsNone(en_hash)

    def test_localizar_no_copia_pero_buscar_si(self):
        self.assertIs(self.motor.tabla.hash_localizar("python"),
                      self.motor.tabla.hash_localizar("python"))
        self.assertIsNot(self.motor.tabla.hash_buscar("python"),
                         self.motor.tabla.hash_localizar("python"))
        self.assertIs(self.motor.arbol.localizar("python"),
                      self.motor.arbol.localizar("python"))

    def test_localizar_con_colisiones_forzadas(self):
        tabla = TablaHash(capacidad=1, factor_max=1000)
        for i in range(20):
            tabla.hash_insertar(f"t{i}", [f"D{i}"])
        for i in range(20):
            self.assertEqual(tabla.hash_localizar(f"t{i}"), [f"D{i}"])
        self.assertIsNone(tabla.hash_localizar("no_esta"))


class BenchmarkConfiable(unittest.TestCase):
    def test_estadistica_mediana_y_cuartiles(self):
        self.assertEqual(benchmark.resumir([1, 2, 3, 4, 5, 6, 7]),
                         (4, 2.5, 5.5))
        self.assertEqual(benchmark.resumir([5]), (5, 5, 5))

    def test_cronometrar_cuenta_calentamiento_y_repeticiones(self):
        llamadas = []
        duraciones = benchmark.cronometrar(lambda: llamadas.append(1), 7)
        self.assertEqual(len(duraciones), 7)
        self.assertEqual(len(llamadas), 8)       # 1 calentamiento + 7
        self.assertTrue(all(d >= 0 for d in duraciones))

    def test_una_escala_pequena_registra_todo_lo_exigido(self):
        with tempfile.TemporaryDirectory() as carpeta:
            filas, resumen = benchmark.medir_escala(
                "A", 60, 2026, repeticiones=2, consultas=10,
                directorio=carpeta)
        self.assertGreater(resumen["comparaciones_de_igualdad"], 0)
        etapas = {(f["etapa"], f["estructura"]) for f in filas}
        for esperado in (("construccion", "avl"), ("construccion", "hash"),
                         ("construccion", "bloom"),
                         ("localizacion", "bloom_hash"),
                         ("materializacion", "copiar_posteo"),
                         ("lineal", "lineal"), ("ranking", "counting_sort"),
                         ("ranking", "oraculo_sorted"),
                         ("memoria_tracemalloc", "bloom")):
            self.assertIn(esperado, etapas)
        for columna in benchmark.COLUMNAS:
            self.assertIn(columna, filas[0])
        for fila in filas:
            self.assertEqual(fila["semilla"], 2026)
            self.assertGreaterEqual(fila["q3"], fila["q1"])
        self.assertEqual({f["D"] for f in filas}, {60})

    def test_el_benchmark_se_detiene_si_las_salidas_difieren(self):
        with tempfile.TemporaryDirectory() as carpeta:
            with mock.patch.object(TablaHash, "hash_buscar",
                                   return_value=[]):
                with self.assertRaises(AssertionError):
                    benchmark.medir_escala("A", 40, 2026, 2, 8, carpeta)

    def test_cada_modo_se_compara_por_separado(self):
        original = MotorBusqueda.buscar
        for modo_roto in ("hash", "bloom_hash", "lineal"):
            def torcido(self, termino, modo="avl", _roto=modo_roto):
                ids = original(self, termino, modo)
                return ids + ["X"] if modo == _roto and ids else ids
            with tempfile.TemporaryDirectory() as carpeta:
                with mock.patch.object(MotorBusqueda, "buscar", torcido):
                    with self.assertRaises(AssertionError, msg=modo_roto):
                        benchmark.medir_escala("A", 40, 2026, 2, 8, carpeta)

    def test_minimo_de_repeticiones_y_escalas_en_la_consola(self):
        with mock.patch("sys.stderr"), mock.patch("builtins.print"):
            self.assertEqual(benchmark.main(["--repeticiones", "3"]), 1)
            self.assertEqual(benchmark.main(["--docs", "100"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
