"""Pruebas de aceptación de E2: T09, T10, T11, T17, T18, T19 y T21.

Cada clase indica la prueba T y los requisitos RT que comprueba.
Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s pruebas -v
"""

import os
import random
import string
import subprocess
import sys
import unittest
from pathlib import Path

PRUEBAS = Path(__file__).resolve().parent
RAIZ = PRUEBAS.parent
for ruta in (str(RAIZ), str(PRUEBAS)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import interfaz_evaluacion as adaptador  # noqa: E402
from src.motor import MotorBusqueda  # noqa: E402
from src.tabla_hash import TablaHash, fnv1a  # noqa: E402

REFERENCIA = RAIZ / "datos" / "documentos_referencia.csv"
EXTRA = RAIZ / "datos" / "corpus_extra.csv"


def claves_en_un_cubo(cantidad, m):
    """Claves distintas que FNV-1a manda al mismo cubo para M = m."""
    por_cubo = {}
    n = 0
    while True:
        clave = f"termino{n}"
        cubo = fnv1a(clave) % m
        por_cubo.setdefault(cubo, []).append(clave)
        if len(por_cubo[cubo]) == cantidad:
            return por_cubo[cubo]
        n += 1


class FuncionHashFnv1a(unittest.TestCase):
    """RT10: el hash de cadenas es FNV-1a, determinista y documentado."""

    def test_vectores_oficiales_fnv1a_64(self):
        self.assertEqual(fnv1a(""), 0xCBF29CE484222325)
        self.assertEqual(fnv1a("a"), 0xAF63DC4C8601EC8C)
        self.assertEqual(fnv1a("foobar"), 0x85944171F73967E8)

    def test_igual_en_otro_proceso_con_otra_semilla_de_python(self):
        esperado = fnv1a("canción")
        for semilla in ("1", "2"):
            entorno = dict(os.environ, PYTHONHASHSEED=semilla)
            salida = subprocess.run(
                [sys.executable, "-c",
                 "from src.tabla_hash import fnv1a; print(fnv1a('canción'))"],
                cwd=RAIZ, env=entorno, capture_output=True, text=True,
                check=True,
            ).stdout.strip()
            self.assertEqual(int(salida), esperado)

    def test_entradas_invalidas(self):
        for malo in (7, None, b"abc", ["a"]):
            with self.assertRaises(ValueError):
                fnv1a(malo)
        for capacidad in (0, -4, 2.5, True, "8"):
            with self.assertRaises(ValueError):
                TablaHash(capacidad=capacidad)
        for factor in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                TablaHash(factor_max=factor)


class T09ColisionesForzadas(unittest.TestCase):
    """T09 (RT10, RT11): una colisión no borra ninguna clave del cubo."""

    def test_un_solo_cubo_recupera_todo(self):
        tabla = TablaHash(capacidad=1, factor_max=1000)
        claves = [f"palabra{i}" for i in range(30)]
        for i, clave in enumerate(claves):
            self.assertTrue(tabla.hash_insertar(clave, [f"D{i:02d}"]))
        d = tabla.hash_diagnostico()
        self.assertEqual((d["M"], d["V"]), (1, 30))
        self.assertEqual(d["cubos_ocupados"], 1)
        self.assertEqual(d["cadena_maxima"], 30)
        self.assertEqual(d["colisiones"], 29)
        for i, clave in enumerate(claves):
            self.assertEqual(tabla.hash_buscar(clave), [f"D{i:02d}"])
        self.assertEqual(tabla.hash_buscar("ausente"), [])

    def test_colision_natural_de_fnv1a(self):
        claves = claves_en_un_cubo(5, 8)
        self.assertEqual(len({fnv1a(c) % 8 for c in claves}), 1)
        tabla = TablaHash(capacidad=8)
        for i, clave in enumerate(claves):
            tabla.hash_insertar(clave, [f"D{i}"])
        self.assertEqual(tabla.m, 8)          # 5/8 = 0.625: no hay rehash
        d = tabla.hash_diagnostico()
        self.assertEqual(d["cubos_ocupados"], 1)
        self.assertEqual(d["cadena_maxima"], 5)
        for i, clave in enumerate(claves):
            self.assertEqual(tabla.hash_buscar(clave), [f"D{i}"])

    def test_actualizar_no_duplica_ni_toca_a_los_vecinos(self):
        a, b = claves_en_un_cubo(2, 8)
        tabla = TablaHash(capacidad=8)
        self.assertTrue(tabla.hash_insertar(a, ["D01"]))
        self.assertTrue(tabla.hash_insertar(b, ["D02"]))
        self.assertFalse(tabla.hash_insertar(a, ["D03", "D04"]))
        self.assertEqual(len(tabla), 2)
        self.assertEqual(tabla.hash_buscar(a), ["D03", "D04"])
        self.assertEqual(tabla.hash_buscar(b), ["D02"])

    def test_el_posteo_guardado_es_una_copia(self):
        tabla = TablaHash()
        posteo = ["D01"]
        tabla.hash_insertar("x", posteo)
        posteo.append("D99")
        tabla.hash_buscar("x").append("D98")
        self.assertEqual(tabla.hash_buscar("x"), ["D01"])


class T17DiagnosticoYRehash(unittest.TestCase):
    """T17 (RT12, RT13): M, V y alfa coherentes; crece y no pierde claves."""

    def test_diagnostico_de_tabla_vacia(self):
        d = TablaHash().hash_diagnostico()
        self.assertEqual(d, {"M": 8, "V": 0, "alfa": 0.0, "cubos_ocupados": 0,
                             "cadena_maxima": 0, "colisiones": 0})

    def test_valores_coherentes(self):
        tabla = TablaHash(capacidad=16)
        for i in range(10):
            tabla.hash_insertar(f"clave{i}", [f"D{i}"])
        d = tabla.hash_diagnostico()
        self.assertEqual(d["V"], 10)
        self.assertEqual(d["alfa"], d["V"] / d["M"])
        self.assertEqual(d["cubos_ocupados"] + d["colisiones"], d["V"])
        self.assertLessEqual(d["cubos_ocupados"], min(d["V"], d["M"]))
        self.assertGreaterEqual(d["cadena_maxima"], 1)
        self.assertEqual(sum(len(c) for c in tabla.contenido_cubos()), 10)

    def test_crece_al_superar_el_umbral(self):
        tabla = TablaHash(capacidad=4, factor_max=0.75)
        for i in range(3):
            tabla.hash_insertar(f"k{i}", [f"D{i}"])
        self.assertEqual((tabla.m, tabla.rehashes), (4, 0))   # alfa = 0.75
        tabla.hash_insertar("k3", ["D3"])                     # alfa = 1.0
        self.assertEqual((tabla.m, tabla.rehashes), (8, 1))
        for i in range(4):
            self.assertEqual(tabla.hash_buscar(f"k{i}"), [f"D{i}"])
        self.assertLessEqual(tabla.hash_diagnostico()["alfa"], 0.75)

    def test_alfa_nunca_pasa_del_objetivo(self):
        azar = random.Random(2026)
        tabla = TablaHash()
        for i in range(3000):
            tabla.hash_insertar("w" + str(azar.randrange(10**6)), [f"D{i}"])
            self.assertLessEqual(tabla.v / tabla.m, 0.75)
        self.assertGreater(tabla.rehashes, 0)

    def test_rehash_explicito_no_pierde_nada(self):
        tabla = TablaHash(capacidad=4, factor_max=1000)
        esperado = {f"t{i}": [f"D{i}", f"D{i + 1}"] for i in range(200)}
        for clave, posteo in esperado.items():
            tabla.hash_insertar(clave, posteo)
        for veces in (1, 2, 3):
            m_antes = tabla.m
            self.assertEqual(tabla.rehash(), m_antes * 2)
            self.assertEqual(tabla.m, m_antes * 2)
            self.assertEqual(len(tabla), 200)
            self.assertEqual(dict(tabla.items()), esperado)
        self.assertEqual(tabla.rehashes, 3)

    def test_rehash_cambia_posiciones_no_asociaciones(self):
        tabla = TablaHash(capacidad=4, factor_max=1000)
        claves = [f"k{i}" for i in range(20)]
        for clave in claves:
            tabla.hash_insertar(clave, [clave.upper()])
        antes = {c: tabla.indice_de(c) for c in claves}
        tabla.rehash()
        despues = {c: tabla.indice_de(c) for c in claves}
        self.assertNotEqual(antes, despues)       # posiciones físicas nuevas
        for clave in claves:                      # misma semántica
            self.assertEqual(tabla.hash_buscar(clave), [clave.upper()])

    def test_contra_un_dict_como_oraculo(self):
        azar = random.Random(7)
        tabla, oraculo = TablaHash(capacidad=2), {}
        alfabeto = string.ascii_lowercase + "ñé"
        for i in range(2500):
            clave = "".join(azar.choices(alfabeto, k=azar.randint(1, 4)))
            posteo = [f"D{azar.randint(1, 9)}"]
            tabla.hash_insertar(clave, posteo)
            oraculo[clave] = posteo
        self.assertEqual(len(tabla), len(oraculo))
        self.assertEqual(dict(tabla.items()), oraculo)
        self.assertEqual(tabla.claves(), sorted(oraculo))
        for clave in ("zzzzz", "ñññññ", "a1"):
            self.assertEqual(tabla.hash_buscar(clave), oraculo.get(clave, []))


class RT11HashIgualAAVL(unittest.TestCase):
    """RT11 (T02, T09): hash y AVL devuelven el mismo posteo siempre."""

    def comparar_todo(self, ruta):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(ruta)
        vocabulario = motor.vocabulario()
        self.assertEqual(len(motor.tabla), len(vocabulario))
        self.assertEqual(motor.tabla.claves(), vocabulario)
        for termino in vocabulario + ["ausente", "zzzz", "algoritmo9"]:
            with self.subTest(termino=termino):
                self.assertEqual(motor.buscar(termino, "hash"),
                                 motor.buscar(termino, "avl"))
                self.assertEqual(motor.buscar(termino, "hash"),
                                 motor.buscar(termino, "lineal"))

    def test_corpus_de_referencia(self):
        self.comparar_todo(REFERENCIA)

    def test_corpus_extra(self):
        self.comparar_todo(EXTRA)

    def test_reinicio_no_deja_terminos_residuales(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        self.assertEqual(motor.buscar("python", "hash"), ["D01"])
        motor.reiniciar_corpus(EXTRA)
        self.assertEqual(len(motor.tabla), len(motor.vocabulario()))
        for termino in set(motor.indice) ^ set(motor.tabla.claves()):
            self.fail(f"término residual o faltante: {termino}")

    def test_modo_hash_valida_la_consulta(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        for consulta in ("", "dos palabras", "!!!", None, 7):
            with self.assertRaises(ValueError):
                motor.buscar(consulta, "hash")
        self.assertEqual(motor.buscar("PYTHON", "hash"), ["D01"])

    def test_adaptador_modo_hash(self):
        adaptador.cargar(REFERENCIA)
        self.assertEqual(adaptador.buscar("busca", "hash"),
                         adaptador.buscar("busca", "avl"))
        self.assertEqual(adaptador.buscar("busca", "hash"),
                         ["D01", "D02", "D03"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
