"""Pruebas de aceptación de E2: T09, T10, T11, T17, T18, T19 y T21.

Cada clase indica la prueba T y los requisitos RT que comprueba.
Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s pruebas -v
"""

import inspect
import os
import random
import string
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

PRUEBAS = Path(__file__).resolve().parent
RAIZ = PRUEBAS.parent
for ruta in (str(RAIZ), str(PRUEBAS)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import interfaz_evaluacion as adaptador  # noqa: E402
from src.bloom import (  # noqa: E402
    FiltroBloom, bloom_construir, bloom_parametros, generar_ausentes,
)
from src.motor import (  # noqa: E402
    ETAPA_DESCARTE_BLOOM, ETAPA_ENCONTRADO_HASH, ETAPA_FALSO_POSITIVO,
    MotorBusqueda,
)
from src import ranking as modulo_ranking  # noqa: E402
from src.ranking import (  # noqa: E402
    count_estable, ordenar_por_frecuencia, pares_alfabeticos,
    ranking_counting, ranking_referencia,
)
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


class T10BloomPositivosReales(unittest.TestCase):
    """T10 (RT14, RT15, RT16): todo término insertado responde True."""

    def test_vocabulario_sintetico_sin_falsos_negativos(self):
        vocabulario = generar_ausentes(set(), 10000, semilla=1)
        filtro = bloom_construir(vocabulario)
        self.assertEqual(filtro.parametros()["n"], 10000)
        for termino in vocabulario:
            self.assertTrue(filtro.bloom_podria_estar(termino))

    def test_vocabulario_de_los_dos_corpus(self):
        for ruta in (REFERENCIA, EXTRA):
            motor = MotorBusqueda()
            motor.reiniciar_corpus(ruta)
            for termino in motor.indice:
                with self.subTest(termino=termino):
                    self.assertTrue(motor.bloom.bloom_podria_estar(termino))

    def test_acentos_digitos_y_agregados_despues(self):
        filtro = bloom_construir(["canción", "búsqueda"])
        for termino in ("canción", "búsqueda"):
            self.assertTrue(filtro.bloom_podria_estar(termino))
        for termino in ("algoritmo2", "ñandú", "x"):
            filtro.bloom_agregar(termino)
            self.assertTrue(filtro.bloom_podria_estar(termino))
        self.assertEqual(filtro.parametros()["insertados"], 5)

    def test_filtro_vacio_dice_siempre_ausente(self):
        filtro = FiltroBloom(100)
        for i in range(200):
            self.assertFalse(filtro.bloom_podria_estar(f"clave{i}"))
        self.assertEqual(filtro.parametros()["bits_en_uno"], 0)

    def test_no_hay_eliminacion(self):
        for nombre in ("bloom_eliminar", "eliminar", "remove", "delete",
                       "bloom_quitar"):
            self.assertFalse(hasattr(FiltroBloom, nombre), nombre)

    def test_entradas_invalidas(self):
        filtro = FiltroBloom(10)
        for malo in (5, None, b"x", ["a"]):
            with self.assertRaises(ValueError):
                filtro.bloom_agregar(malo)
            with self.assertRaises(ValueError):
                filtro.bloom_podria_estar(malo)
        with self.assertRaises(ValueError):
            bloom_construir([])

    def test_ocupacion_cercana_a_la_esperada(self):
        filtro = bloom_construir(generar_ausentes(set(), 10000, semilla=1))
        ocupacion = filtro.parametros()["ocupacion"]
        self.assertGreater(ocupacion, 0.45)
        self.assertLess(ocupacion, 0.58)


class T18ParametrosYTasaBloom(unittest.TestCase):
    """T18 (RT14, RT17): n, m, k y tasa empírica con semilla y muestra."""

    def test_parametros_conocidos_del_curso(self):
        m, k, teorica = bloom_parametros(50000, 0.01)        # S26
        self.assertEqual((m, k), (479253, 7))
        self.assertAlmostEqual(teorica, 0.010039, places=6)
        self.assertEqual(bloom_parametros(1000, 0.01)[:2], (9586, 7))   # S20
        self.assertEqual(bloom_parametros(10000, 0.01)[:2], (95851, 7))  # S22
        self.assertEqual(bloom_parametros(100, 1e-5)[:2], (2397, 17))   # S25

    def test_parametros_invalidos(self):
        for n in (0, -1, 2.5, True, "10"):
            with self.assertRaises(ValueError):
                bloom_parametros(n)
        for p in (0, 1, -0.1, 1.5, True, "0.01", None):
            with self.assertRaises(ValueError):
                bloom_parametros(10, p)

    def test_reporte_con_semilla_y_muestra_identificadas(self):
        vocabulario = generar_ausentes(set(), 10000, semilla=1)
        filtro = bloom_construir(vocabulario)
        ausentes = generar_ausentes(vocabulario, 20000, semilla=2)
        self.assertFalse(set(ausentes) & set(vocabulario))
        reporte = filtro.bloom_evaluar(ausentes, set(vocabulario), semilla=2)
        self.assertEqual((reporte["n"], reporte["m"], reporte["k"]),
                         (10000, 95851, 7))
        self.assertEqual(reporte["consultas"], 20000)
        self.assertEqual(reporte["semilla"], 2)
        self.assertEqual(len(reporte["muestra_id"]), 12)
        self.assertAlmostEqual(reporte["tasa_teorica"], 0.010039, places=5)
        self.assertEqual(reporte["tasa_empirica"],
                         reporte["falsos_positivos"] / 20000)
        # Ronda 0.01: la muestra finita da ruido de alrededor de +-0.001.
        self.assertGreater(reporte["tasa_empirica"], 0.006)
        self.assertLess(reporte["tasa_empirica"], 0.015)

    def test_misma_semilla_misma_muestra(self):
        voc = ["algoritmo", "python"]
        a = generar_ausentes(voc, 500, semilla=9)
        self.assertEqual(a, generar_ausentes(voc, 500, semilla=9))
        self.assertNotEqual(a, generar_ausentes(voc, 500, semilla=10))
        filtro = bloom_construir(voc)
        r1 = filtro.bloom_evaluar(a, voc, semilla=9)
        r2 = filtro.bloom_evaluar(a, voc, semilla=9)
        self.assertEqual(r1, r2)
        r3 = filtro.bloom_evaluar(
            generar_ausentes(voc, 500, semilla=10), voc, semilla=10)
        self.assertNotEqual(r1["muestra_id"], r3["muestra_id"])

    def test_rechaza_muestra_con_terminos_presentes(self):
        filtro = bloom_construir(["python", "hash"])
        with self.assertRaises(ValueError):
            filtro.bloom_evaluar(["zzzz", "python"], {"python", "hash"})
        with self.assertRaises(ValueError):
            filtro.bloom_evaluar([])

    def test_reporte_del_corpus_de_referencia(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        vocabulario = motor.vocabulario()
        ausentes = generar_ausentes(vocabulario, 20000, semilla=2026)
        reporte = motor.bloom.bloom_evaluar(ausentes, motor.indice, 2026)
        self.assertEqual(reporte["n"], len(vocabulario))
        m, k, _ = bloom_parametros(len(vocabulario), 0.01)
        self.assertEqual((reporte["m"], reporte["k"]), (m, k))
        self.assertGreater(reporte["tasa_empirica"], 0.0005)
        self.assertLess(reporte["tasa_empirica"], 0.03)


class T21BloomIntegradoConHash(unittest.TestCase):
    """T21 (RT16): bloom_hash coincide con la tabla hash exacta."""

    def comparar(self, motor, consultas):
        for termino in consultas:
            esperado = motor.buscar(termino, "hash")
            self.assertEqual(motor.buscar(termino, "bloom_hash"), esperado)
            self.assertEqual(motor.buscar(termino, "avl"), esperado)

    def test_presentes_y_ausentes_en_los_dos_corpus(self):
        for ruta in (REFERENCIA, EXTRA):
            motor = MotorBusqueda()
            motor.reiniciar_corpus(ruta)
            vocabulario = motor.vocabulario()
            ausentes = generar_ausentes(vocabulario, 2000, semilla=3)
            self.comparar(motor, vocabulario + ausentes)

    def test_etapas_de_la_consulta(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        ids, etapa = motor.buscar_bloom_hash_con_traza("python")
        self.assertEqual((ids, etapa), (["D01"], ETAPA_ENCONTRADO_HASH))
        etapas = set()
        for ausente in generar_ausentes(motor.vocabulario(), 20000, 5):
            ids, etapa = motor.buscar_bloom_hash_con_traza(ausente)
            self.assertEqual(ids, [])
            etapas.add(etapa)
        self.assertEqual(etapas,
                         {ETAPA_DESCARTE_BLOOM, ETAPA_FALSO_POSITIVO})

    def test_con_un_bloom_muy_malo_el_resultado_sigue_exacto(self):
        motor = MotorBusqueda(p0_bloom=0.9)       # casi todo da "quizá"
        motor.reiniciar_corpus(REFERENCIA)
        vocabulario = motor.vocabulario()
        ausentes = generar_ausentes(vocabulario, 1000, semilla=4)
        falsos = sum(1 for a in ausentes
                     if motor.bloom.bloom_podria_estar(a))
        self.assertGreater(falsos, 200)           # muchos falsos positivos
        self.comparar(motor, vocabulario + ausentes)
        for ausente in ausentes:
            self.assertEqual(motor.buscar(ausente, "bloom_hash"), [])

    def test_consulta_invalida_y_adaptador(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        for consulta in ("", "dos palabras", "!!!", None, 7):
            with self.assertRaises(ValueError):
                motor.buscar(consulta, "bloom_hash")
        self.assertEqual(motor.buscar("PYTHON", "bloom_hash"), ["D01"])
        adaptador.cargar(REFERENCIA)
        self.assertEqual(adaptador.buscar("busca", "bloom_hash"),
                         ["D01", "D02", "D03"])
        self.assertEqual(adaptador.buscar("inexistente", "bloom_hash"), [])

    def test_p0_invalida(self):
        for p0 in (0, 1, -1, 2, "0.01", None):
            with self.assertRaises(ValueError):
                MotorBusqueda(p0_bloom=p0)

    def test_reinicio_reconstruye_el_bloom(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        n_ref = motor.bloom.parametros()["n"]
        motor.reiniciar_corpus(EXTRA)
        self.assertEqual(motor.bloom.parametros()["n"],
                         len(motor.vocabulario()))
        self.assertNotEqual(n_ref, motor.bloom.parametros()["n"])
        invalido = RAIZ / "datos" / "invalidos" / "ids_duplicados.csv"
        n_antes = motor.bloom.parametros()["n"]
        with self.assertRaises(ValueError):
            motor.reiniciar_corpus(invalido)
        self.assertEqual(motor.bloom.parametros()["n"], n_antes)


# Ranking con Counting Sort (RT18-RT20) --------------------------------
EJEMPLO_PARES = [("avl", 3), ("bloom", 5), ("hash", 3), ("python", 5),
                 ("zeta", 1)]
EJEMPLO_RANKING = [("bloom", 5), ("python", 5), ("avl", 3), ("hash", 3),
                   ("zeta", 1)]
PRIMEROS_8_REFERENCIA = [
    ("palabras", 4), ("busca", 3), ("datos", 3), ("algoritmos", 2),
    ("de", 2), ("python", 2), ("un", 2), ("y", 2),
]


def pares_al_azar(azar, v_max=40, f_max=200):
    """[(término, frecuencia)] alfabéticos, con muchos empates y acentos."""
    terminos = sorted({
        "".join(azar.choices("abcñé", k=azar.randint(1, 4)))
        for _ in range(azar.randint(0, v_max))
    })
    tope = azar.choice([1, 2, 3, 10, f_max])
    return [(t, azar.randint(1, tope)) for t in terminos]


class T11RankingDeEmpate(unittest.TestCase):
    """T11 (RT18, RT19): misma lista que sorted; empates alfabéticos."""

    def test_ejemplo_a_mano(self):
        self.assertEqual(ranking_counting(EJEMPLO_PARES, 10),
                         EJEMPLO_RANKING)
        self.assertEqual(ranking_referencia(EJEMPLO_PARES, 10),
                         EJEMPLO_RANKING)

    def test_corpus_de_referencia(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        completo = motor.ranking_counting(len(motor.vocabulario()))
        self.assertEqual(completo[:8], PRIMEROS_8_REFERENCIA)
        self.assertEqual(completo, motor.ranking_referencia(len(completo)))
        # Todos los de frecuencia 1 van al final, en orden alfabético.
        unos = [t for t, f in completo if f == 1]
        self.assertEqual(unos, sorted(unos))
        self.assertEqual(sum(f for _, f in completo),
                         sum(d[0] for d in motor.indice.values()))

    def test_empates_en_orden_alfabetico_con_acentos(self):
        motor = MotorBusqueda()
        motor.reiniciar_corpus(EXTRA)
        completo = motor.ranking_counting(10 ** 6)
        self.assertEqual(completo, motor.ranking_referencia(10 ** 6))
        self.assertEqual(completo[0], ("y", 10))
        self.assertEqual(completo[1], ("ñandú", 4))
        for (t1, f1), (t2, f2) in zip(completo, completo[1:]):
            self.assertTrue(f1 > f2 or (f1 == f2 and t1 < t2), (t1, t2))

    def test_estabilidad_con_todas_las_frecuencias_iguales(self):
        pares = [("a", 1), ("b", 1), ("c", 1), ("d", 1)]
        self.assertEqual(ranking_counting(pares, 4), pares)
        pares = [("a", 7), ("b", 7), ("c", 7)]
        self.assertEqual(ranking_counting(pares, 3), pares)

    def test_orden_inverso_si_cada_frecuencia_es_distinta(self):
        pares = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
        self.assertEqual(ranking_counting(pares, 4), pares[::-1])

    def test_aleatorio_con_semilla_igual_al_oraculo(self):
        azar = random.Random(2026)
        for _ in range(500):
            pares = pares_al_azar(azar)
            k = azar.randint(1, 60)
            self.assertEqual(ranking_counting(pares, k),
                             ranking_referencia(pares, k))

    def test_no_modifica_la_entrada_y_devuelve_tuplas(self):
        pares = [["a", 2], ["b", 5]]
        copia = [list(p) for p in pares]
        resultado = ranking_counting(pares, 2)
        self.assertEqual(pares, copia)
        self.assertEqual(resultado, [("b", 5), ("a", 2)])
        self.assertTrue(all(type(p) is tuple for p in resultado))

    def test_frecuencia_maxima_muy_grande(self):
        pares = [("a", 1), ("b", 500000), ("c", 1)]
        self.assertEqual(ranking_counting(pares, 3),
                         [("b", 500000), ("a", 1), ("c", 1)])

    def test_entrada_vacia(self):
        self.assertEqual(ranking_counting([], 5), [])

    def test_el_oraculo_no_depende_del_orden_de_entrada(self):
        revuelto = [("b", 1), ("c", 2), ("a", 1), ("d", 2)]
        self.assertEqual(ranking_referencia(revuelto, 4),
                         [("c", 2), ("d", 2), ("a", 1), ("b", 1)])

    def test_la_etapa_evaluada_no_usa_sorted(self):
        """sorted solo es oráculo (RT19): no aparece en el algoritmo."""
        for funcion in (count_estable, ordenar_por_frecuencia,
                        ranking_counting, pares_alfabeticos):
            fuente = inspect.getsource(funcion)
            self.assertNotIn("sorted(", fuente, funcion.__name__)
            self.assertNotIn(".sort(", fuente, funcion.__name__)
        motor = MotorBusqueda()
        motor.reiniciar_corpus(REFERENCIA)
        esperado = motor.ranking_referencia(5)
        with mock.patch("builtins.sorted", side_effect=AssertionError):
            self.assertEqual(motor.ranking_counting(5), esperado)

    def test_entrada_mal_ordenada_o_invalida_se_rechaza(self):
        malas = [
            [("b", 1), ("a", 1)],               # no alfabética
            [("a", 1), ("a", 2)],               # término repetido
            [("a", 0)], [("a", -1)], [("a", 1.5)], [("a", True)],
            [(1, 1)], [("a",)], ["ab"], [None],
        ]
        for pares in malas:
            with self.assertRaises(ValueError, msg=repr(pares)):
                ranking_counting(pares, 3)

    def test_clave_fuera_de_rango_no_da_la_vuelta(self):
        with self.assertRaises(ValueError):
            count_estable([5], 0, 3)            # 5 no cabe en 0..2
        with self.assertRaises(ValueError):
            count_estable([-1], 0, 3)           # -1 no debe leer el final


class T19RankingCompletoYLimites(unittest.TestCase):
    """T19 (RT18-RT20): coincide con el oráculo en todo V; límites de k."""

    def setUp(self):
        self.motor = MotorBusqueda()
        self.motor.reiniciar_corpus(REFERENCIA)
        self.v = len(self.motor.vocabulario())

    def test_coincide_con_el_oraculo_para_todo_k(self):
        for k in range(1, self.v + 4):
            self.assertEqual(self.motor.ranking_counting(k),
                             self.motor.ranking_referencia(k), k)
        self.assertTrue(self.motor.verificar_ranking())

    def test_top_k_mayor_que_v_devuelve_todos(self):
        for k in (self.v, self.v + 1, 10 ** 9):
            ranking = self.motor.ranking_counting(k)
            self.assertEqual(len(ranking), self.v)
            self.assertEqual({t for t, _ in ranking},
                             set(self.motor.vocabulario()))
            for termino, frecuencia in ranking:
                self.assertEqual(frecuencia,
                                 self.motor.frecuencia(termino))

    def test_top_k_menor_es_el_prefijo_del_completo(self):
        completo = self.motor.ranking_counting(self.v)
        for k in (1, 2, 5, self.v - 1):
            self.assertEqual(self.motor.ranking_counting(k), completo[:k])

    def test_top_k_invalido_se_rechaza(self):
        invalidos = (0, -1, -100, 2.5, 3.0, "3", None, True, [3])
        for k in invalidos:
            for llamada in (self.motor.ranking_counting,
                            self.motor.ranking_referencia,
                            adaptador.ranking):
                if llamada is adaptador.ranking:
                    adaptador.cargar(REFERENCIA)
                with self.assertRaises(ValueError, msg=repr(k)) as ctx:
                    llamada(k)
                self.assertIn("top_k", str(ctx.exception))

    def test_sin_corpus_cargado_hay_error_claro(self):
        vacio = MotorBusqueda()
        with self.assertRaises(ValueError):
            vacio.ranking_counting(3)
        with self.assertRaises(ValueError):
            vacio.verificar_ranking()

    def test_verificar_ranking_detecta_un_conteo_roto(self):
        """Si el conteo no fuera estable o ordenara mal, RT20 lo avisa."""
        def sin_ordenar(A, minimo, K, key=lambda x: x):
            return list(A)                      # deja el orden alfabético
        with mock.patch.object(modulo_ranking, "count_estable",
                               sin_ordenar):
            self.assertFalse(self.motor.verificar_ranking())
        self.assertTrue(self.motor.verificar_ranking())

    def test_adaptador_devuelve_lista_de_tuplas(self):
        adaptador.cargar(REFERENCIA)
        ranking = adaptador.ranking(3)
        self.assertEqual(ranking, PRIMEROS_8_REFERENCIA[:3])
        self.assertIsInstance(ranking, list)
        for par in ranking:
            self.assertIs(type(par), tuple)
            self.assertIs(type(par[0]), str)
            self.assertIs(type(par[1]), int)

    def test_reinicio_no_deja_terminos_residuales(self):
        self.motor.reiniciar_corpus(EXTRA)
        vocabulario = set(self.motor.vocabulario())
        ranking = self.motor.ranking_counting(10 ** 6)
        self.assertEqual({t for t, _ in ranking}, vocabulario)
        self.assertNotIn("balanceados", vocabulario)
        invalido = RAIZ / "datos" / "invalidos" / "ids_duplicados.csv"
        antes = self.motor.ranking_counting(10 ** 6)
        with self.assertRaises(ValueError):
            self.motor.reiniciar_corpus(invalido)
        self.assertEqual(self.motor.ranking_counting(10 ** 6), antes)

    def test_dos_motores_no_comparten_el_ranking(self):
        otro = MotorBusqueda()
        otro.reiniciar_corpus(EXTRA)
        self.assertEqual(self.motor.ranking_counting(1),
                         [("palabras", 4)])
        self.assertEqual(otro.ranking_counting(1), [("y", 10)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
