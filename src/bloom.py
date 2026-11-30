"""Filtro Bloom propio, solo de inserción (RT14 a RT17).

Idea: un arreglo de m bits y k posiciones por clave. Agregar una clave
enciende sus k posiciones; consultar mira esas k posiciones.
  * Si alguna está en 0  -> la clave NO está (respuesta segura).
  * Si todas están en 1  -> la clave PODRÍA estar (hay que verificar en la
    tabla hash; un positivo puede ser un falso positivo).

Parámetros (n términos, meta de falsos positivos p0):
    m = ceil(-n ln(p0) / (ln 2)^2)            bits
    k = round((m / n) ln 2)                   posiciones por clave (k >= 1)
    tasa teórica aproximada  p = (1 - e^(-k n / m))^k
Con n = 50 000 y p0 = 0.01 resultan m = 479 253 bits (58.50 KiB), k = 7 y
p = 0.010039; el redondeo de k explica que p no sea exactamente 0.01. La
fórmula es una aproximación: se contrasta con la tasa empírica medida sobre
consultas realmente ausentes (bloom_evaluar).

Posiciones: para i = 0..k-1, SHA-256 de (i en 4 bytes little-endian + bytes
UTF-8 de la clave); los primeros 8 bytes del resumen, como entero, módulo m.
Es la misma técnica de los filtros de S20-S22 del curso, determinista entre
ejecuciones. Se calculan una por una: si una posición está en 0, la consulta
termina sin calcular las demás.

Representación compacta: bytearray de ceil(m / 8) bytes
(bit p -> byte p >> 3, máscara 1 << (p & 7)).

Por qué no hay falsos negativos: los bits solo pasan de 0 a 1, nunca al
revés, y las posiciones de una clave son siempre las mismas. Entonces, tras
bloom_agregar(clave), sus k posiciones quedan en 1 para siempre y
bloom_podria_estar(clave) devuelve True. No existe operación de borrado
(apagar un bit puede borrar otras claves que lo comparten).

Costos (L = bytes de la clave): bloom_agregar Θ(k·L); bloom_podria_estar
Θ(k·L) en el peor caso (clave presente o falso positivo) y menos cuando una
posición temprana está en 0; construcción Θ(n·k·L); espacio ceil(m/8) bytes.
"""

import hashlib
import math


def bloom_parametros(n, p0=0.01):
    """(m, k, tasa_teorica) para n términos y meta de falsos positivos p0."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n debe ser un entero >= 1.")
    if not isinstance(p0, (int, float)) or isinstance(p0, bool):
        raise ValueError("p0 debe ser un número entre 0 y 1.")
    if not 0 < p0 < 1:
        raise ValueError("p0 debe estar estrictamente entre 0 y 1.")
    m = math.ceil(-n * math.log(p0) / (math.log(2) ** 2))
    k = max(1, round((m / n) * math.log(2)))
    teorica = (1 - math.exp(-k * n / m)) ** k
    return m, k, teorica


def _validar_clave(clave):
    if not isinstance(clave, str):
        raise ValueError("La clave del filtro Bloom debe ser texto.")


class FiltroBloom:
    """Filtro Bloom con bytearray; sin eliminación."""

    def __init__(self, n, p0=0.01):
        self._m, self._k, self._teorica = bloom_parametros(n, p0)
        self._n = n
        self._p0 = p0
        self._bits = bytearray((self._m + 7) // 8)
        self._insertados = 0

    def _posiciones(self, clave):
        crudo = clave.encode("utf-8")
        for i in range(self._k):
            resumen = hashlib.sha256(i.to_bytes(4, "little") + crudo).digest()
            yield int.from_bytes(resumen[:8], "little") % self._m

    # RT15 -----------------------------------------------------------
    def bloom_agregar(self, clave):
        """Enciende las k posiciones de la clave."""
        _validar_clave(clave)
        for pos in self._posiciones(clave):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._insertados += 1

    # RT16 -----------------------------------------------------------
    def bloom_podria_estar(self, clave):
        """False: la clave seguro no está. True: podría estar (verificar)."""
        _validar_clave(clave)
        for pos in self._posiciones(clave):
            if not self._bits[pos >> 3] & (1 << (pos & 7)):
                return False
        return True

    # Reporte ---------------------------------------------------------
    def parametros(self):
        """n, m, k, p0, tasa teórica, bytes y ocupación de bits."""
        unos = int.from_bytes(self._bits, "little").bit_count()
        return {
            "n": self._n,
            "m": self._m,
            "k": self._k,
            "p0": self._p0,
            "tasa_teorica": self._teorica,
            "bytes": len(self._bits),
            "bits_en_uno": unos,
            "ocupacion": unos / self._m,
            "insertados": self._insertados,
        }

    # RT17 -----------------------------------------------------------
    def bloom_evaluar(self, ausentes, conocidos=None, semilla=None):
        """Tasa de falsos positivos sobre consultas realmente ausentes.

        ausentes: textos que NO se usaron para insertar. Si se pasa
        conocidos (el vocabulario real), se rechaza la muestra si alguna
        consulta sí pertenece a él: medir falsos positivos con claves
        presentes daría un resultado sin sentido.
        semilla solo se anota en el reporte para identificar la muestra;
        muestra_id es un resumen SHA-256 corto de la muestra completa.
        """
        ausentes = list(ausentes)
        if not ausentes:
            raise ValueError("La muestra de ausentes está vacía.")
        if conocidos is not None:
            repetidas = [c for c in ausentes if c in conocidos]
            if repetidas:
                raise ValueError(
                    f"{len(repetidas)} consultas de la muestra sí están en "
                    f"el vocabulario (por ejemplo {repetidas[0]!r}); no son "
                    "ausentes."
                )
        falsos = sum(1 for c in ausentes if self.bloom_podria_estar(c))
        total = len(ausentes)
        muestra_id = hashlib.sha256(
            "\n".join(ausentes).encode("utf-8")
        ).hexdigest()[:12]
        info = self.parametros()
        return {
            "n": info["n"],
            "m": info["m"],
            "k": info["k"],
            "p0": info["p0"],
            "tasa_teorica": info["tasa_teorica"],
            "consultas": total,
            "falsos_positivos": falsos,
            "tasa_empirica": falsos / total,
            "semilla": semilla,
            "muestra_id": muestra_id,
        }


# RT14 ---------------------------------------------------------------
def bloom_construir(vocabulario, p0=0.01):
    """Elige m y k con n = términos distintos y p0, e inserta todos."""
    terminos = set(vocabulario)
    if not terminos:
        raise ValueError("El vocabulario está vacío; no se puede construir.")
    filtro = FiltroBloom(len(terminos), p0)
    for termino in terminos:
        filtro.bloom_agregar(termino)
    return filtro


def generar_ausentes(vocabulario, cantidad, semilla):
    """Cadenas minúsculas (4 a 12 letras) que NO están en el vocabulario.

    Reproducible: la misma semilla produce la misma lista, sin importar la
    versión de Python (solo usa random.random()).
    """
    import random

    if not isinstance(cantidad, int) or isinstance(cantidad, bool) \
            or cantidad < 1:
        raise ValueError("cantidad debe ser un entero >= 1.")
    conocidos = set(vocabulario)
    azar = random.Random(semilla)
    vistas = set()
    ausentes = []
    while len(ausentes) < cantidad:
        largo = 4 + int(azar.random() * 9)
        candidato = "".join(
            chr(97 + int(azar.random() * 26)) for _ in range(largo)
        )
        if candidato in conocidos or candidato in vistas:
            continue
        vistas.add(candidato)
        ausentes.append(candidato)
    return ausentes
