"""Motor de búsqueda: corpus, índice invertido, lineal, AVL y hash (E1-E2).

Todo el estado vive en una única tupla _Estado. reiniciar_corpus (RT05)
construye un estado nuevo completo en variables locales y solo al final lo
publica con UNA asignación; si algo falla antes, self._estado no se toca y
el corpus anterior queda íntegro (T07, T14, T15).

E2 agrega la tabla hash propia (RT10-RT13) al mismo estado: se reconstruye
junto con el AVL en cada reinicio, así que nunca quedan términos residuales.
"""

from typing import NamedTuple

from .avl import ArbolAVL
from .carga import cargar_documentos
from .indice import buscar_lineal, construir_indice, validar_consulta
from .tabla_hash import TablaHash

MODOS = ("lineal", "avl", "hash", "bloom_hash")


class _Estado(NamedTuple):
    ruta: str
    documentos: tuple
    indice: dict
    arbol: ArbolAVL
    tabla: TablaHash


class MotorBusqueda:
    """Cada instancia tiene su propio estado, aislado de las demás."""

    def __init__(self):
        self._estado = None

    @property
    def cargado(self):
        return self._estado is not None

    def _requerir_estado(self):
        if self._estado is None:
            raise ValueError(
                "No hay ningún corpus cargado; use reiniciar_corpus(ruta)."
            )
        return self._estado

    # RT05 -----------------------------------------------------------
    def reiniciar_corpus(self, ruta):
        """Carga atómica: reconstruye todo o conserva el corpus previo."""
        documentos = cargar_documentos(ruta)
        indice = construir_indice(documentos)
        if not indice:
            raise ValueError(
                "El corpus no produce ningún token (solo letras o dígitos "
                "cuentan); se rechaza."
            )
        arbol = ArbolAVL()
        for termino, (_, ids) in indice.items():
            arbol.insertar(termino, ids)
        if not arbol.verificar():
            raise RuntimeError("El AVL construido viola sus invariantes.")
        tabla = TablaHash()
        for termino, (_, ids) in indice.items():
            tabla.hash_insertar(termino, ids)
        if len(tabla) != len(indice):
            raise RuntimeError("La tabla hash perdió términos del índice.")
        self._estado = _Estado(
            str(ruta), tuple(documentos), indice, arbol, tabla
        )

    # Búsqueda -------------------------------------------------------
    def buscar(self, termino, modo="avl"):
        """IDs ordenados que contienen el término, según el modo."""
        if modo not in MODOS:
            raise ValueError(
                f"Modo desconocido '{modo}'. Modos: lineal, avl, hash, "
                "bloom_hash."
            )
        if modo == "bloom_hash":
            raise NotImplementedError(
                "El modo 'bloom_hash' todavía no está integrado."
            )
        estado = self._requerir_estado()
        token = validar_consulta(termino)
        if modo == "lineal":
            return buscar_lineal(estado.documentos, token)
        if modo == "hash":
            return estado.tabla.hash_buscar(token)
        return estado.arbol.buscar(token)

    def buscar_avl_con_traza(self, termino):
        """(IDs, camino de claves visitadas) usando solo el AVL."""
        estado = self._requerir_estado()
        return estado.arbol.buscar_con_traza(validar_consulta(termino))

    # Consulta de estado ---------------------------------------------
    def frecuencia(self, termino):
        """Frecuencia total del término en el corpus (0 si no existe)."""
        estado = self._requerir_estado()
        token = validar_consulta(termino)
        return estado.indice.get(token, (0, []))[0]

    def vocabulario(self):
        """Términos distintos en orden lexicográfico."""
        return list(self._requerir_estado().indice)

    @property
    def indice(self):
        """Índice invertido de referencia (no modificar)."""
        return self._requerir_estado().indice

    @property
    def arbol(self):
        """El AVL del corpus actual (para diagnóstico y pruebas)."""
        return self._requerir_estado().arbol

    @property
    def tabla(self):
        """La tabla hash del corpus actual (para diagnóstico y pruebas)."""
        return self._requerir_estado().tabla

    def ids_documentos(self):
        return [doc.doc_id for doc in self._requerir_estado().documentos]

    def resumen(self):
        estado = self._requerir_estado()
        return {
            "ruta": estado.ruta,
            "documentos": len(estado.documentos),
            "vocabulario": len(estado.indice),
            "altura_avl": estado.arbol.altura,
        }
