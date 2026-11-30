# EngineSearch-Core — Entrega E2 (ICC006 Análisis de Algoritmos)

- Equipo: Individual
- Alumno: Ari Gabriel Fernandez Villarreal (matrícula M045944)
- Repositorio: https://github.com/AriFerv/EngineSearch-Core 
- Entrega del proyecto: E2 (incluye el núcleo de E1)

## Requisitos

- Python 3.10 o superior (probado con 3.13).
- Sin dependencias externas: solo biblioteca estándar.
- No necesita internet. Todo se lee de archivos locales.

## Comandos

Ejecutar siempre desde la carpeta raíz del proyecto. En Windows use `py` en lugar de `python`.

```
python -m src.main                         # consola interactiva
python -m src.main --demo                  # demostración mínima de E1
python -m src.main --demo-e2               # demostración mínima de E2
python -m src.main datos/corpus_extra.csv  # consola con otro corpus
python -m unittest discover -s pruebas -v  # todas las pruebas (E1 y E2)
python datos/generador_corpus.py --familia A --docs 500 --semilla 2026 --salida datos/generados/A_500.csv
python mediciones/benchmark.py --familias A,B --docs 500,2000,5000 --semilla 2026 --repeticiones 7 --salida mediciones/resultados_E2.csv
```

Comandos de la consola: `cargar <ruta>`, `buscar <palabra>` (lineal, AVL,
hash y Bloom+hash), `ranking [k]`, `resumen`, `avl`, `hash`, `bloom`, `demo`,
`demo2`, `ayuda`, `salir`.

El benchmark tarda unos minutos, comprueba que todos los métodos devuelven
las mismas salidas antes de medir velocidad y se detiene si alguna difiere.
Para tiempos limpios conviene cerrar otros programas mientras corre.

## Estructura

```
datos/documentos_referencia.csv   corpus oficial D01-D06
datos/corpus_extra.csv            corpus adicional (acentos, NFKC, comillas)
datos/invalidos/                  CSV inválidos para T07 y T15
datos/generador_corpus.py         generador de corpus con semilla (familias A y B)
src/normalizacion.py              normalizar y tokenizar (RT01, RT02)
src/carga.py                      lectura y validación del CSV (contrato)
src/indice.py                     índice invertido y búsqueda lineal (RT03, RT04)
src/avl.py                        árbol AVL propio (RT06-RT09)
src/tabla_hash.py                 tabla hash propia con FNV-1a y rehash (RT10-RT13)
src/bloom.py                      filtro Bloom propio (RT14-RT17)
src/ranking.py                    ranking con Counting Sort estable y oráculo (RT18-RT20)
src/motor.py                      estado del corpus, reinicio atómico y modos de búsqueda
src/main.py                       consola y demostraciones
mediciones/benchmark.py           benchmark con igualdad de salidas previa
mediciones/resultados_E2.csv      resultados medidos (semilla 2026)
pruebas/interfaz_evaluacion.py    adaptador: cargar, buscar, ranking, sugerir
pruebas/test_engine_search.py     pruebas de E1
pruebas/test_e2.py                pruebas de E2
pruebas/test_mediciones.py        pruebas del generador y del benchmark
evidencias/                       E1_Evidencias_arifernandez.pdf, E2_Evidencias_arifernandez.pdf
bitacora_contribuciones.md        bitácora
```

## Alcance de E2

Incluido: tabla hash propia con encadenamiento y rehash, filtro Bloom propio
integrado con la hash (modo `bloom_hash`), ranking con Counting Sort estable
contrastado con `sorted`, generador de corpus con semilla y benchmark
preliminar. Pendiente para E3: distancia de Levenshtein y `sugerir`
(`pruebas/interfaz_evaluacion.sugerir` todavía lanza `NotImplementedError`).

| Prueba | Qué comprueba | Clase en `test_e2.py` |
|--------|---------------|-----------------------|
| T09 | colisiones forzadas: se recuperan todas las claves del mismo cubo | `T09ColisionesForzadas` |
| T10 | Bloom: cero falsos negativos en las claves insertadas | `T10BloomPositivosReales` |
| T11 | ranking de empate: igual que `sorted`, empates A-Z | `T11RankingDeEmpate` |
| T17 | diagnóstico M, V, alfa; el rehash no pierde claves | `T17DiagnosticoYRehash` |
| T18 | parámetros n, m, k y tasa empírica con semilla y muestra | `T18ParametrosYTasaBloom` |
| T19 | ranking completo = oráculo; top_k > V devuelve todos; k <= 0 se rechaza | `T19RankingCompletoYLimites` |
| T21 | `bloom_hash` coincide con la hash exacta | `T21BloomIntegradoConHash` |

Regresión de E1: las pruebas de E1 siguen pasando. Cambios registrados como
delta en `test_engine_search.py`: T02 y T05 comparan también los modos hash y
`bloom_hash`; en T16 el adaptador ya no espera `NotImplementedError` en
`bloom_hash` ni en `ranking`.

## Decisiones de E2

- Función hash propia FNV-1a de 64 bits sobre los bytes UTF-8 (no se usa
  `hash()` de Python, que cambia entre ejecuciones, ni `dict` en la tabla
  evaluada). Factor de carga máximo 0.75; al superarlo M se duplica.
- Bloom: `m = ceil(-n ln p0 / (ln 2)^2)`, `k = round((m/n) ln 2)`; las k
  posiciones salen de SHA-256 de (i en 4 bytes + palabra). No tiene borrado.
  Un `False` del Bloom responde ausente; un `True` siempre se verifica en la
  tabla hash, que es la autoridad.
- Counting Sort: la entrada es el recorrido in-order del AVL (orden A-Z), la
  clave es `Fmax - frecuencia` y el último ciclo recorre al revés para ser
  estable. `sorted` solo se usa como oráculo de las pruebas.
- `top_k` debe ser un entero positivo (0, negativos, decimales, texto y
  booleanos se rechazan); si excede V se devuelven todos los términos.
- Los corpus de medición no se entregan: los fabrica `generador_corpus.py`
  con semilla (la misma semilla da el mismo CSV).

## Alcance de E1 (núcleo que sigue vigente)

Incluido: carga y validación de CSV, normalización NFKC + casefold,
tokenización, índice invertido, búsqueda lineal, búsqueda con AVL y
reinicio atómico del corpus.

| Prueba | Qué comprueba | Clase en `test_engine_search.py` |
|--------|---------------|----------------------------------|
| T01 | seis documentos, IDs únicos | `T01CorpusReferencia` |
| T02 | `busca` → D01, D02, D03 en lineal, AVL, hash y Bloom+hash | `T02ConsultaBusca` |
| T03 | `palabras` → D02, D03, D05, D06; frecuencia 4 | `T03ConsultaPalabras` |
| T04 | `python` → D01; frecuencia 2 | `T04ConsultaPython` |
| T05 | consulta ausente → lista vacía | `T05Inexistente` |
| T06 | mayúsculas se unifican, acentos se conservan | `T06MayusculasYAcentos` |
| T07 | IDs repetidos y CSV corrupto, sin carga parcial | `T07CSVInvalido` |
| T08 | rotaciones LL, RR, LR, RL; balance e in-order | `T08RotacionesAVL` |
| T14 | reinicio sin residuos | `T14ReinicioConOtroCorpus` |
| T15 | corpus vacío o sin tokens | `T15CorpusVacioOSinTokens` |
| T16 | consulta vacía o de dos palabras | `T16ConsultaInvalida` |

## Decisiones

- Encabezados exactos `doc_id,title,body`. Se tolera el BOM de UTF-8 que
  agrega Excel; cualquier otro byte no UTF-8 se rechaza.
- `doc_id` se recorta con `strip`, no puede estar vacío y es único
  distinguiendo mayúsculas (`A` y `a` son distintos).
- `title` no puede estar vacío tras `strip`; `body` sí puede.
- Las líneas completamente en blanco se ignoran; una fila con más o menos
  de tres columnas se rechaza indicando la línea.
- Frecuencia total = apariciones en título y cuerpo de todos los
  documentos; el posteo lista cada `doc_id` una sola vez, ordenado.
- La búsqueda exacta acepta una sola palabra tras normalizar; una
  palabra ausente devuelve `[]`.
- Un corpus que no produce ningún token se rechaza.
- `reiniciar_corpus` valida y construye todo en variables locales y publica
  el estado nuevo en una sola asignación; si falla, el corpus anterior
  queda intacto.
