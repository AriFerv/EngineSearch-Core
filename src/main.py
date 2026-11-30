"""Consola de EngineSearch-Core (E1, E2 y E3).

Uso, desde la carpeta raíz del proyecto:
    python -m src.main                 consola interactiva (corpus de ref.)
    python -m src.main ruta.csv        consola con otro corpus
    python -m src.main --demo          demostración mínima de E1
    python -m src.main --demo-e2       demostración mínima de E2
    python -m src.main --demo-e3       demostración mínima de E3
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.bloom import generar_ausentes
    from src.indice import validar_consulta
    from src.levenshtein import construir_tabla, reconstruir
    from src.motor import ETAPA_FALSO_POSITIVO, MotorBusqueda
    from src.tabla_hash import TablaHash
else:
    from .bloom import generar_ausentes
    from .indice import validar_consulta
    from .levenshtein import construir_tabla, reconstruir
    from .motor import ETAPA_FALSO_POSITIVO, MotorBusqueda
    from .tabla_hash import TablaHash

RAIZ = Path(__file__).resolve().parent.parent
RUTA_REFERENCIA = RAIZ / "datos" / "documentos_referencia.csv"
RUTA_INVALIDA = RAIZ / "datos" / "invalidos" / "ids_duplicados.csv"

AYUDA = """Comandos:
  cargar <ruta.csv>   carga un corpus (si falla, se conserva el anterior)
  buscar <palabra>    busca con lineal, AVL, hash y Bloom+hash y los compara
  sugerir <palabra> [d]  términos a distancia de edición <= d (d=2)
  ranking [k]         los k términos más frecuentes (Counting Sort; k=10)
  resumen             documentos, términos y altura del AVL
  avl                 muestra la raíz y los primeros términos en orden
  hash                diagnóstico de la tabla hash (M, V, alfa, cadenas)
  bloom               parámetros del filtro Bloom (n, m, k, bits en 1)
  demo                ejecuta la demostración mínima de E1
  demo2               ejecuta la demostración mínima de E2
  demo3               ejecuta la demostración mínima de E3
  ayuda               muestra este texto
  salir               termina el programa"""


def cargar(motor, ruta):
    """Carga un corpus e informa el resultado; devuelve True si tuvo éxito."""
    try:
        motor.reiniciar_corpus(ruta)
    except ValueError as exc:
        print(f"[ERROR] No se cargó el corpus: {exc}")
        if motor.cargado:
            r = motor.resumen()
            print(f"        Se conserva el corpus anterior: "
                  f"{r['documentos']} documentos, {r['vocabulario']} "
                  "términos.")
        return False
    r = motor.resumen()
    print(f"[OK] Corpus cargado: {r['documentos']} documentos, "
          f"{r['vocabulario']} términos distintos, altura AVL = "
          f"{r['altura_avl']}.")
    return True


ETAPAS = {
    "descartado_por_bloom": "el Bloom lo descartó (ausente seguro)",
    "encontrado_en_hash": "el Bloom dijo 'quizá' y la hash lo confirmó",
    "falso_positivo_de_bloom": ("el Bloom dijo 'quizá' pero la hash no lo "
                                "tiene (falso positivo)"),
}


def buscar(motor, texto):
    """Busca con los cuatro métodos y muestra cuánto trabajó cada uno."""
    try:
        token = validar_consulta(texto)
        ids_lineal = motor.buscar(texto, "lineal")
        ids_avl, camino = motor.buscar_avl_con_traza(texto)
        ids_hash = motor.buscar(texto, "hash")
        ids_bloom, etapa = motor.buscar_bloom_hash_con_traza(texto)
    except ValueError as exc:
        print(f"[CONSULTA INVÁLIDA] {exc}")
        return
    r = motor.resumen()
    print(f"Consulta {texto!r} -> palabra normalizada {token!r}")
    print(f"  Lineal    : {ids_lineal}   (recorrió los {r['documentos']} "
          "documentos completos)")
    print(f"  AVL       : {ids_avl}   (visitó {len(camino)} de "
          f"{r['vocabulario']} términos)")
    print(f"  Hash      : {ids_hash}   (un solo cubo y su cadena)")
    print(f"  Bloom+hash: {ids_bloom}   ({ETAPAS[etapa]})")
    print(f"  Camino en el AVL: {' -> '.join(camino)}")
    if not ids_avl:
        print("  La palabra no está en el corpus: lista vacía (no es error).")
        sugerencias = motor.sugerir(texto)
        if sugerencias:
            print("  ¿Quiso decir?  " + ", ".join(
                f"{t} (distancia {d})" for t, d in sugerencias))
        else:
            print("  Sin sugerencias a distancia <= 2.")
    if ids_lineal == ids_avl == ids_hash == ids_bloom:
        print("  [OK] Los cuatro métodos devuelven la misma lista.")
    else:
        print("  [FALLA] Los métodos NO coinciden; hay un defecto.")


def ranking(motor, texto):
    """Muestra los k términos más frecuentes (k por defecto 10)."""
    try:
        k = int(texto) if texto else 10
    except ValueError:
        print("[ERROR] top_k debe ser un entero positivo.")
        return
    try:
        lista = motor.ranking_counting(k)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return
    print(f"Ranking (Counting Sort estable), top {k}:")
    for puesto, (termino, frecuencia) in enumerate(lista, start=1):
        print(f"  {puesto:>3}. {termino:<20} {frecuencia}")
    ok = motor.verificar_ranking()
    print("  [OK] Coincide con el oráculo sorted en todo el vocabulario."
          if ok else "  [FALLA] Counting Sort no coincide con sorted.")


def sugerir(motor, texto):
    """Muestra las sugerencias; 'palabra' o 'palabra d' (d = distancia)."""
    partes = texto.split()
    max_dist = 2
    if len(partes) == 2 and partes[1].isdigit():
        texto, max_dist = partes[0], int(partes[1])
    try:
        lista = motor.sugerir(texto, max_dist)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return
    print(f"Sugerencias para {texto!r} con distancia <= {max_dist} "
          "(orden: distancia, término):")
    if not lista:
        print("  (ninguna)")
    for termino, distancia in lista:
        print(f"  {termino:<20} distancia {distancia}")


def mostrar_hash(motor):
    d = motor.tabla.hash_diagnostico()
    print(f"Tabla hash: M={d['M']} cubos  V={d['V']} claves  "
          f"alfa={d['alfa']:.3f}  cubos ocupados={d['cubos_ocupados']}  "
          f"cadena máxima={d['cadena_maxima']}  colisiones="
          f"{d['colisiones']}  rehashes={motor.tabla.rehashes}")


def mostrar_bloom(motor):
    b = motor.bloom.parametros()
    print(f"Bloom: n={b['n']}  m={b['m']} bits  k={b['k']}  "
          f"{b['bytes']} bytes  bits en 1={b['bits_en_uno']} "
          f"({b['ocupacion']:.1%})  tasa teórica={b['tasa_teorica']:.5f}")


def mostrar_avl(motor):
    arbol = motor.arbol
    vocab = arbol.inorder()
    print(f"Raíz: {arbol.clave_raiz!r}   altura: {arbol.altura}   "
          f"términos: {len(arbol)}   invariantes AVL: "
          f"{'OK' if arbol.verificar() else 'FALLA'}")
    print(f"Primeros términos (in-order): {vocab[:15]}")


def demo(motor):
    """Demostración mínima pedida para E1 (Parte C, sección 3)."""
    print("=== DEMOSTRACIÓN E1 ===")
    print("\n1) Cargar el corpus de referencia")
    cargar(motor, RUTA_REFERENCIA)
    pasos = (("2) Buscar 'busca'", "busca"),
             ("3) Buscar 'python'", "python"),
             ("4) Consulta ausente", "inexistente"),
             ("5) Consulta inválida (dos palabras)", "dos palabras"))
    for titulo, consulta in pasos:
        print(f"\n{titulo}")
        buscar(motor, consulta)
    print("\n6) Error de archivo (IDs duplicados) con corpus ya cargado")
    cargar(motor, RUTA_INVALIDA)
    buscar(motor, "busca")
    print("\n7) ¿Por qué el índice evita revisar todos los documentos?")
    print("  Sin índice, cada consulta recorre y tokeniza todos los\n"
          "  documentos: Θ(T) con T tokens en el corpus.\n"
          "  Con el índice invertido la preparación se paga una sola vez\n"
          "  al cargar; después cada consulta localiza el término en el\n"
          "  AVL con O(log V) comparaciones y lee su lista de posteo,\n"
          "  sin abrir ningún documento.")


def demo_e2(motor):
    """Demostración mínima pedida para E2 (Parte C, sección 4)."""
    print("=== DEMOSTRACIÓN E2 ===")
    print("\n1) AVL y hash devuelven los mismos documentos")
    cargar(motor, RUTA_REFERENCIA)
    buscar(motor, "busca")
    print("\n2) Una colisión no borra datos (tabla con 1 solo cubo)")
    tabla = TablaHash(capacidad=1, factor_max=100)
    for termino, doc in (("avl", "D03"), ("hash", "D02"), ("bloom", "D05")):
        tabla.hash_insertar(termino, [doc])
    print(f"  Cubos: {tabla.contenido_cubos()}")
    for termino in ("avl", "hash", "bloom", "ausente"):
        print(f"  hash_buscar({termino!r}) -> {tabla.hash_buscar(termino)}")
    print("\n3) Bloom puede decir 'quizá', pero el resultado sigue exacto")
    mostrar_bloom(motor)
    ausentes = generar_ausentes(motor.vocabulario(), 5000, 2026)
    for palabra in ausentes:
        ids, etapa = motor.buscar_bloom_hash_con_traza(palabra)
        if etapa == ETAPA_FALSO_POSITIVO:
            print(f"  {palabra!r}: {ETAPAS[etapa]} -> {ids}")
            break
    palabra = ausentes[0]
    ids, etapa = motor.buscar_bloom_hash_con_traza(palabra)
    print(f"  {palabra!r}: {ETAPAS[etapa]} -> {ids}")
    print("\n4) El ranking resuelve empates alfabéticamente")
    ranking(motor, "8")
    print("\n5) Rehash: la tabla duplica sus cubos y no pierde claves")
    chica = TablaHash(capacidad=2)
    for i in range(1, 7):
        chica.hash_insertar(f"termino{i}", [f"D0{i}"])
    d = chica.hash_diagnostico()
    print(f"  Después de 6 inserciones: M={d['M']}  V={d['V']}  "
          f"alfa={d['alfa']:.2f}  rehashes={chica.rehashes}")
    perdidos = [t for t in (f"termino{i}" for i in range(1, 7))
                if not chica.hash_buscar(t)]
    print(f"  Claves no encontradas: {perdidos}")


def _imprimir_tabla(a, b):
    dp = construir_tabla(a, b)
    print("        " + "  ".join(f"{c:>2}" for c in " " + b))
    for i, fila in enumerate(dp):
        etiqueta = " " if i == 0 else a[i - 1]
        print(f"    {etiqueta:>2}  " + "  ".join(f"{v:>2}" for v in fila))
    return dp


def demo_e3(motor):
    """Demostración mínima pedida para E3 (Levenshtein y sugerencias)."""
    print("=== DEMOSTRACIÓN E3 ===")
    print("\n1) Distancia de Levenshtein: tabla de 'gato' contra 'pato'")
    dp = _imprimir_tabla("gato", "pato")
    print(f"  Distancia = dp[4][4] = {dp[4][4]}")
    print("  Operaciones:", reconstruir("gato", "pato", dp))
    print("\n2) Palabra ausente: la lista exacta sigue vacía y se sugiere")
    cargar(motor, RUTA_REFERENCIA)
    ids, sugerencias = motor.busqueda_con_sugerencia("pythom")
    print(f"  'pythom' -> IDs exactos {ids}, sugerencias {sugerencias}")
    print("\n3) Palabra existente: no se ofrecen alternativas")
    ids, sugerencias = motor.busqueda_con_sugerencia("python")
    print(f"  'python' -> IDs exactos {ids}, sugerencias {sugerencias}")
    print("\n4) Empates: se ordena por (distancia, término)")
    print(f"  sugerir('a', 2) -> {motor.sugerir('a', 2)}")
    print("\n5) Límite: max_dist=0 solo acepta la palabra exacta")
    print(f"  sugerir('pythom', 0) -> {motor.sugerir('pythom', 0)}")
    print(f"  sugerir('python', 0) -> {motor.sugerir('python', 0)}")
    print("\n6) Ninguna palabra del corpus está cerca")
    print(f"  sugerir('zzzzzz') -> {motor.sugerir('zzzzzz')}")


def repl(motor):
    print("EngineSearch-Core E3. Escriba 'ayuda' para ver los comandos.")
    while True:
        try:
            linea = input("engine> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not linea:
            continue
        comando, _, resto = linea.partition(" ")
        comando = comando.lower()
        resto = resto.strip().strip('"')
        if comando in ("salir", "exit", "quit"):
            return
        if comando == "ayuda":
            print(AYUDA)
        elif comando == "cargar":
            cargar(motor, resto)
        elif comando == "buscar":
            buscar(motor, resto)
        elif comando == "sugerir" and motor.cargado:
            sugerir(motor, resto)
        elif comando == "ranking" and motor.cargado:
            ranking(motor, resto)
        elif comando == "hash" and motor.cargado:
            mostrar_hash(motor)
        elif comando == "bloom" and motor.cargado:
            mostrar_bloom(motor)
        elif comando == "resumen" and motor.cargado:
            print(motor.resumen())
        elif comando == "avl" and motor.cargado:
            mostrar_avl(motor)
        elif comando == "demo":
            demo(motor)
        elif comando == "demo2":
            demo_e2(motor)
        elif comando == "demo3":
            demo_e3(motor)
        elif comando in ("resumen", "avl", "ranking", "hash", "bloom",
                         "sugerir"):
            print("[ERROR] No hay ningún corpus cargado.")
        else:
            print(f"Comando desconocido: {comando!r}. Escriba 'ayuda'.")


def _configurar_salida():
    """Evita errores de codificación en consolas que no usan UTF-8."""
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    _configurar_salida()
    motor = MotorBusqueda()
    if "--demo" in argv:
        demo(motor)
        return 0
    if "--demo-e2" in argv:
        demo_e2(motor)
        return 0
    if "--demo-e3" in argv:
        demo_e3(motor)
        return 0
    rutas = [a for a in argv if not a.startswith("--")]
    cargar(motor, rutas[0] if rutas else RUTA_REFERENCIA)
    repl(motor)
    return 0


if __name__ == "__main__":
    sys.exit(main())
