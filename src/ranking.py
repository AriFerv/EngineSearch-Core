"""Ranking de términos por frecuencia con Counting Sort estable (RT18-RT20).

Qué se pide: los términos del vocabulario por frecuencia total descendente
y, dentro de cada empate, en orden alfabético ascendente.

Cómo se logra sin comparar términos entre sí:
  1. Preparación: el recorrido in-order del AVL entrega los V términos en
     orden alfabético (Θ(V)); cada término se une con su frecuencia.
  2. Ordenamiento: un Counting Sort ESTABLE con clave  Fmax - frecuencia.
     Frecuencia alta -> clave baja -> sale primero (orden descendente).
     Como el conteo es estable, los términos con la misma frecuencia
     conservan el orden alfabético de la entrada (el desempate gratis).
  3. Recorte: se toman los primeros top_k de la lista ya ordenada.

El conteo es la plantilla de la lectura de S12 (count_estable: contar,
acumular, recorrer la entrada al revés para conservar la estabilidad), con
dos adaptaciones: la clave es Fmax - frecuencia y K = Fmax.

Costos (V términos distintos, Fmax = frecuencia más alta):
  * Preparación (in-order del AVL + frecuencias): Θ(V).
  * Etapa de Counting Sort: Θ(V + Fmax) en tiempo y en espacio auxiliar
    (el arreglo de K = Fmax conteos y la lista de salida de V elementos).
  * Recorte top_k: Θ(top_k).
  Si el orden alfabético se obtuviera con sorted() habría que sumar
  O(V log V); aquí NO se usa: el AVL ya lo tiene. sorted() aparece solo en
  ranking_referencia, que es el oráculo de las pruebas (RT19).

Límites que hay que saber explicar:
  * Si Fmax es muy grande y V pequeño (una palabra que se repite millones de
    veces), el arreglo de K = Fmax conteos pesa mucho más que los V términos:
    Θ(V + Fmax) puede ser peor que O(V log V) y sorted() gana.
  * No contradice la cota Ω(n log n): esa cota es para ordenar COMPARANDO.
    Counting Sort no compara términos; usa que las frecuencias son enteros
    en un rango acotado.
"""

__all__ = [
    "validar_top_k", "count_estable", "pares_alfabeticos",
    "ordenar_por_frecuencia", "ranking_counting", "ranking_referencia",
]


def validar_top_k(top_k):
    """top_k debe ser un entero positivo (bool, float y str se rechazan)."""
    if (not isinstance(top_k, int) or isinstance(top_k, bool)
            or top_k <= 0):
        raise ValueError(
            f"top_k debe ser un entero positivo; se recibió {top_k!r}."
        )
    return top_k


def count_estable(A, minimo, K, key=lambda x: x):
    """Counting Sort estable de la lectura de S12.

    key(x) - minimo debe caer en 0..K-1. Θ(len(A) + K) tiempo y espacio.
    Se agrega la revisión del rango: un índice negativo en Python no falla,
    da la vuelta al final del arreglo y mezclaría los conteos sin avisar.
    """
    C = [0] * K
    for x in A:
        j = key(x) - minimo
        if not 0 <= j < K:
            raise ValueError(
                f"La clave {key(x)} queda fuera del rango del conteo "
                f"[{minimo}, {minimo + K - 1}]."
            )
        C[j] += 1
    for j in range(1, K):
        C[j] += C[j - 1]
    salida = [None] * len(A)
    for x in reversed(A):                  # al revés: conserva la estabilidad
        j = key(x) - minimo
        C[j] -= 1
        salida[C[j]] = x
    return salida


def pares_alfabeticos(arbol, indice):
    """[(término, frecuencia)] en orden alfabético, usando el AVL.

    El recorrido in-order del AVL da los términos ordenados en Θ(V); la
    frecuencia total de cada uno sale del índice invertido.
    """
    return [(termino, indice[termino][0]) for termino in arbol.inorder()]


def _revisar_pares(pares):
    """Copia como tuplas y exige términos estrictamente alfabéticos y
    frecuencias enteras >= 1. Θ(V). Sin esto la estabilidad no se garantiza.
    """
    revisados = []
    anterior = None
    for par in pares:
        try:
            termino, frecuencia = par
        except (TypeError, ValueError):
            raise ValueError(
                f"Cada elemento debe ser (término, frecuencia): {par!r}."
            ) from None
        if not isinstance(termino, str):
            raise ValueError(f"El término debe ser str: {termino!r}.")
        if (not isinstance(frecuencia, int) or isinstance(frecuencia, bool)
                or frecuencia < 1):
            raise ValueError(
                f"La frecuencia de {termino!r} debe ser un entero >= 1: "
                f"{frecuencia!r}."
            )
        if anterior is not None and not anterior < termino:
            raise ValueError(
                "La entrada debe venir en orden alfabético estricto "
                f"(sin repetidos): {anterior!r} antes de {termino!r}."
            )
        anterior = termino
        revisados.append((termino, frecuencia))
    return revisados


def ordenar_por_frecuencia(pares_alfabeticos):
    """Etapa propia de Counting Sort: lista COMPLETA, sin recorte.

    Entrada: [(término, frecuencia)] en orden alfabético estricto.
    Salida: frecuencia descendente; empates en orden alfabético.
    Θ(V + Fmax) tiempo y espacio auxiliar.
    """
    pares = _revisar_pares(pares_alfabeticos)
    if not pares:
        return []
    fmax = max(frecuencia for _, frecuencia in pares)
    return count_estable(pares, 0, fmax, key=lambda p: fmax - p[1])


def ranking_counting(pares_alfabeticos, top_k):
    """RT18: los top_k términos con mayor frecuencia (Counting Sort).

    Si top_k es mayor que V se devuelven los V términos. top_k <= 0 o no
    entero lanza ValueError (se valida antes de hacer cualquier trabajo).
    """
    validar_top_k(top_k)
    return ordenar_por_frecuencia(pares_alfabeticos)[:top_k]


def ranking_referencia(pares, top_k):
    """RT19: oráculo independiente con sorted(); NO es el algoritmo medido.

    No necesita que la entrada venga ordenada: ordena por (-frecuencia,
    término). O(V log V). Sirve para comprobar la salida de Counting Sort.
    """
    validar_top_k(top_k)
    pares = [(termino, frecuencia) for termino, frecuencia in pares]
    return sorted(pares, key=lambda p: (-p[1], p[0]))[:top_k]
