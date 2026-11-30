"""Adaptador de evaluación (Parte B, sección 1).

Expone cargar(ruta), buscar(termino, modo), ranking(k) y
sugerir(termino, max_dist=2) sobre un único motor. En E2 funcionan los
cuatro modos de buscar y ranking(k); sugerir se implementa en E3.
"""

import sys
from pathlib import Path

_RAIZ = Path(__file__).resolve().parent.parent
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from src.motor import MotorBusqueda  # noqa: E402

_motor = MotorBusqueda()


def cargar(ruta):
    """Reconstruye el estado desde el CSV; si falla conserva el anterior."""
    _motor.reiniciar_corpus(ruta)


def buscar(termino, modo):
    """list[str] con IDs ordenados. Modos: lineal, avl, hash, bloom_hash."""
    return _motor.buscar(termino, modo)


def ranking(k):
    """list[tuple[str, int]] con (término, frecuencia); Counting Sort."""
    return _motor.ranking_counting(k)


def sugerir(termino, max_dist=2):
    raise NotImplementedError("sugerir() se implementa en E3.")
