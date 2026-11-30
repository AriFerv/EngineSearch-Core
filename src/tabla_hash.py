"""Tabla hash propia con encadenamiento y rehash (RT10 a RT13).

Estructura
  * M cubos: una lista de M listas. Cada cubo es una cadena de entradas
    [clave, posteo]. Una colisión solo agrega una entrada a la cadena.
  * V = número de claves distintas. Factor de carga: alfa = V / M.
  * No se usa dict ni set para guardar las entradas (la tabla evaluada
    es esta; dict solo aparece en las pruebas como oráculo).

Función hash (determinista y documentada): FNV-1a de 64 bits sobre los
bytes UTF-8 de la clave.
    h = 14695981039346656037                      (base de desplazamiento)
    para cada byte b de la clave: h = ((h XOR b) * 1099511628211) mod 2^64
El cubo de una clave es h mod M. No depende de hash() de Python, cuyo
valor cambia entre ejecuciones (PYTHONHASHSEED). Calcularlo cuesta
Θ(L), con L = número de bytes de la clave.

Invariante de la tabla (I_E): cada clave aparece EXACTAMENTE una vez, en la
cadena del cubo fnv1a(clave) mod M. Insertar, actualizar y rehacer la tabla
conservan este invariante; por eso una colisión nunca borra datos y el
rehash conserva toda asociación término -> posteo.

Costos (V claves, M cubos, alfa = V / M, claves de L bytes)
  * hash_buscar: esperado Θ(L + 1 + alfa) bajo dispersión uniforme; peor
    caso Θ(L + V) si todas las claves caen en un mismo cubo.
  * hash_insertar: igual que buscar, más el rehash cuando alfa > factor_max.
  * rehash: Θ(M + V) cada vez. Como M se duplica, el costo total de todos
    los rehashes hasta V claves es O(V): amortizado O(1) por inserción.
  * Espacio: Θ(M + V).
  * hash_diagnostico: Θ(M), recorre todos los cubos.
"""

_FNV_BASE = 0xCBF29CE484222325
_FNV_PRIMO = 0x100000001B3
_MASCARA_64 = 0xFFFFFFFFFFFFFFFF


def fnv1a(clave):
    """Hash FNV-1a de 64 bits de una cadena (determinista entre corridas)."""
    if not isinstance(clave, str):
        raise ValueError("La clave debe ser texto.")
    h = _FNV_BASE
    for octeto in clave.encode("utf-8"):
        h ^= octeto
        h = (h * _FNV_PRIMO) & _MASCARA_64
    return h


class TablaHash:
    """Tabla hash con encadenamiento; crece cuando alfa supera factor_max."""

    def __init__(self, capacidad=8, factor_max=0.75):
        if (not isinstance(capacidad, int) or isinstance(capacidad, bool)
                or capacidad < 1):
            raise ValueError("La capacidad inicial debe ser un entero >= 1.")
        if not factor_max > 0:
            raise ValueError("factor_max debe ser un número positivo.")
        self._m = capacidad
        self._v = 0
        self._factor_max = factor_max
        self._rehashes = 0
        self._cubos = [[] for _ in range(capacidad)]

    # Consultas de estado --------------------------------------------
    @property
    def m(self):
        """Número de cubos M."""
        return self._m

    @property
    def v(self):
        """Número de claves distintas V."""
        return self._v

    @property
    def factor_max(self):
        return self._factor_max

    @property
    def rehashes(self):
        """Cuántas veces se ha rehecho la tabla."""
        return self._rehashes

    def __len__(self):
        return self._v

    # RT10 -----------------------------------------------------------
    def hash_insertar(self, clave, posteo):
        """Inserta la clave o actualiza su posteo (una entrada por término).

        Devuelve True si la clave era nueva y False si solo se actualizó.
        Guarda una copia del posteo. Si tras insertar alfa > factor_max,
        la tabla crece con rehash() hasta cumplirlo.
        """
        cadena = self._cubos[fnv1a(clave) % self._m]
        for entrada in cadena:
            if entrada[0] == clave:
                entrada[1] = list(posteo)
                return False
        cadena.append([clave, list(posteo)])
        self._v += 1
        while self._v / self._m > self._factor_max:
            self.rehash()
        return True

    # RT11 -----------------------------------------------------------
    def hash_buscar(self, clave):
        """Posteo de la clave o lista vacía, igual que ArbolAVL.buscar."""
        for entrada in self._cubos[fnv1a(clave) % self._m]:
            if entrada[0] == clave:
                return list(entrada[1])
        return []

    def hash_localizar(self, clave):
        """Posteo almacenado SIN copiarlo, o None si la clave no está.

        Solo para medir (E2): separa el costo de localizar la clave,
        O(1 + α) esperado, del costo Θ(r) de copiar sus r identificadores.
        El resultado es la lista interna de la tabla: no se debe modificar.
        """
        for entrada in self._cubos[fnv1a(clave) % self._m]:
            if entrada[0] == clave:
                return entrada[1]
        return None

    # RT12 -----------------------------------------------------------
    def hash_diagnostico(self):
        """M, V, alfa, cubos ocupados, cadena máxima y colisiones.

        colisiones = V - cubos_ocupados: claves que entraron a un cubo que
        ya tenía otra.
        """
        ocupados = 0
        maxima = 0
        for cadena in self._cubos:
            if cadena:
                ocupados += 1
                if len(cadena) > maxima:
                    maxima = len(cadena)
        return {
            "M": self._m,
            "V": self._v,
            "alfa": self._v / self._m,
            "cubos_ocupados": ocupados,
            "cadena_maxima": maxima,
            "colisiones": self._v - ocupados,
        }

    # RT13 -----------------------------------------------------------
    def rehash(self):
        """Duplica M y recoloca TODAS las entradas con el nuevo módulo.

        Construye los cubos nuevos aparte y los publica al final, así que
        ninguna entrada se pierde ni se duplica. Cambian las posiciones
        físicas (h mod 2M en vez de h mod M), no las asociaciones.
        Devuelve el nuevo M. Costo Θ(M + V).
        """
        nuevo_m = self._m * 2
        nuevos = [[] for _ in range(nuevo_m)]
        for cadena in self._cubos:
            for entrada in cadena:
                nuevos[fnv1a(entrada[0]) % nuevo_m].append(entrada)
        self._cubos = nuevos
        self._m = nuevo_m
        self._rehashes += 1
        return nuevo_m

    # Recorridos auxiliares (pruebas, informes) ----------------------
    def items(self):
        """Pares (clave, posteo) en el orden físico de los cubos."""
        for cadena in self._cubos:
            for clave, posteo in cadena:
                yield clave, list(posteo)

    def claves(self):
        """Todas las claves, en orden alfabético."""
        return sorted(clave for cadena in self._cubos for clave, _ in cadena)

    def contenido_cubos(self):
        """Lista con las claves de cada cubo (para dibujar la estructura)."""
        return [[clave for clave, _ in cadena] for cadena in self._cubos]

    def indice_de(self, clave):
        """Número de cubo donde está (o estaría) la clave."""
        return fnv1a(clave) % self._m
