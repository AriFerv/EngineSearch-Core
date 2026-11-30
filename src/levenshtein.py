"""Distancia de Levenshtein por programación dinámica y sugerencias (E3).

RT21 (levenshtein), RT22 (sugerir) y la base de RT23 (búsqueda sugerida).
Todo es propio: solo se usa la biblioteca estándar.

Recurrencia (a tiene m letras, b tiene n letras, dp[i][j] = distancia entre
las primeras i letras de a y las primeras j letras de b):

    dp[i][0] = i                 (borrar las i letras de a)
    dp[0][j] = j                 (insertar las j letras de b)
    dp[i][j] = min(dp[i-1][j] + 1,                 borrar a[i]
                   dp[i][j-1] + 1,                 insertar b[j]
                   dp[i-1][j-1] + costo)           igualar o sustituir
    con costo = 0 si a[i] == b[j] y 1 si no.

La respuesta es dp[m][n]. Tiempo y espacio: Θ(m·n).

Dato que usa la poda de sugerir: la distancia nunca es menor que la
diferencia de longitudes, d(a, b) >= |len(a) - len(b)|, porque cada
inserción o borrado cambia la longitud en 1 y una sustitución no la cambia.
Por eso un candidato cuya longitud difiere de la consulta en más de max_dist
no puede estar a distancia <= max_dist y se descarta sin calcular nada.
"""


def _validar_texto(valor, nombre):
    if not isinstance(valor, str):
        raise ValueError(f"{nombre} debe ser texto.")


def construir_tabla(a, b):
    """Tabla dp completa de (len(a)+1) x (len(b)+1) valores."""
    _validar_texto(a, "La primera palabra")
    _validar_texto(b, "La segunda palabra")
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            costo = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1,          # borrar
                           dp[i][j - 1] + 1,          # insertar
                           dp[i - 1][j - 1] + costo)  # igualar o sustituir
    return dp


def levenshtein(a, b):
    """RT21: número mínimo de inserciones, borrados y sustituciones."""
    dp = construir_tabla(a, b)
    return dp[len(a)][len(b)]


def reconstruir(a, b, dp):
    """Una secuencia mínima de operaciones que convierte a en b.

    Cada operación es ("M", letra) igualar, ("S", de, a) sustituir,
    ("D", letra) borrar o ("I", letra) insertar. Se recorre desde
    dp[m][n] hasta dp[0][0] y al final se invierte.
    """
    i, j = len(a), len(b)
    operaciones = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] \
                and dp[i][j] == dp[i - 1][j - 1]:
            operaciones.append(("M", a[i - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            operaciones.append(("S", a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            operaciones.append(("D", a[i - 1]))
            i -= 1
        else:
            operaciones.append(("I", b[j - 1]))
            j -= 1
    return operaciones[::-1]


def validar_max_dist(max_dist):
    """max_dist debe ser un entero >= 0 (no bool, no decimal)."""
    if isinstance(max_dist, bool) or not isinstance(max_dist, int):
        raise ValueError("max_dist debe ser un entero mayor o igual a 0.")
    if max_dist < 0:
        raise ValueError("max_dist debe ser un entero mayor o igual a 0.")
    return max_dist


def sugerir_en(vocabulario, consulta, max_dist=2, podar=True):
    """RT22: [(término, distancia)] con distancia <= max_dist.

    `vocabulario` es cualquier colección de términos ya normalizados (por
    ejemplo, las claves del índice) y `consulta` ya viene normalizada y
    validada. La lista se ordena por (distancia, término): primero los más
    cercanos y, si empatan, en orden alfabético.

    Con podar=True se descartan, sin calcular la tabla, los términos cuya
    longitud difiere de la consulta en más de max_dist. La poda no cambia
    el resultado (ver el dato del encabezado); podar=False existe para
    comprobarlo en las pruebas y medir cuánto ahorra.
    """
    validar_max_dist(max_dist)
    _validar_texto(consulta, "La consulta")
    largo = len(consulta)
    candidatos = []
    for termino in vocabulario:
        if podar and abs(len(termino) - largo) > max_dist:
            continue
        distancia = levenshtein(consulta, termino)
        if distancia <= max_dist:
            candidatos.append((distancia, termino))
    candidatos.sort()
    return [(termino, distancia) for distancia, termino in candidatos]
