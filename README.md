# EngineSearch-Core — Entrega E3 (ICC006 Análisis de Algoritmos)

- Equipo: Individual (trabajo individual, con permiso del profesor)
- Alumno: Ari Gabriel Fernandez Villarreal (matrícula M045944)
- Repositorio: https://github.com/AriFerv/EngineSearch-Core
- Entrega del proyecto: E3 (incluye el núcleo de E1 y lo de E2)
- Video: ver `video_o_enlace.txt`
- Informe final: `informe_final.pdf` (10 secciones; incluye la matriz T01-T22 y la decisión técnica)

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
python -m src.main --demo-e3               # demostración mínima de E3
python -m src.main datos/corpus_extra.csv  # consola con otro corpus
python -m unittest discover -s pruebas -v  # todas las pruebas (T01 a T22)
python pruebas/matriz_pruebas.py --csv evidencias/matriz_T01_T22.csv   # matriz T01-T22
python datos/generador_corpus.py --familia A --docs 500 --semilla 2026 --salida datos/generados/A_500.csv
python mediciones/benchmark.py --familias A,B --docs 500,2000,5000 --semilla 2026 --repeticiones 7 --salida mediciones/resultados_E2.csv
python mediciones/benchmark_e3.py --familias A,B --docs 500,2000,5000 --semilla 2026 --repeticiones 7 --salida mediciones/resultados_E3.csv
```

Comandos de la consola: `cargar <ruta>`, `buscar <palabra>` (lineal, AVL,
hash y Bloom+hash; si la palabra no existe muestra sugerencias),
`sugerir <palabra> [d]`, `ranking [k]`, `resumen`, `avl`, `hash`, `bloom`,
`demo`, `demo2`, `demo3`, `ayuda`, `salir`.

Cada benchmark tarda unos minutos, comprueba que los métodos devuelven las
mismas salidas antes de medir velocidad y se detiene si alguna difiere. Para
tiempos limpios conviene cerrar otros programas mientras corre.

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
src/levenshtein.py                distancia de edición y sugerencias (RT21, RT22)
src/motor.py                      estado del corpus, reinicio atómico, modos de búsqueda,
                                  sugerir y busqueda_con_sugerencia (RT23)
src/main.py                       consola y demostraciones
mediciones/benchmark.py           benchmark de E2 (familias A y B, igualdad de salidas previa)
mediciones/benchmark_e3.py        benchmark de E3 (sugerencias, colisiones, Fmax, perfiles de Q)
mediciones/resultados_E2.csv      resultados medidos en E2 (semilla 2026)
mediciones/resultados_E3.csv      resultados medidos en E3 (semilla 2026)
pruebas/interfaz_evaluacion.py    adaptador: cargar, buscar, ranking, sugerir
pruebas/test_engine_search.py     pruebas de E1 (T01-T08, T14-T16)
pruebas/test_e2.py                pruebas de E2 (T09-T11, T17-T19, T21)
pruebas/test_e3.py                pruebas de E3 (T12, T13, T20, T22)
pruebas/test_mediciones.py        pruebas del generador y del benchmark de E2
pruebas/matriz_pruebas.py         matriz T01-T22: entrada, esperado, obtenido, estado
evidencias/                       PDF de evidencias de E1 y E2, matriz_T01_T22.csv
informe_final.pdf                 informe final (10 secciones)
video_o_enlace.txt                video de 5 a 7 minutos (archivo o enlace)
bitacora_contribuciones.md        bitácora
```

## Alcance de E3

Incluido: distancia de Levenshtein propia por programación dinámica
(`src/levenshtein.py`), `sugerir(consulta, max_dist=2)`, la búsqueda con
sugerencia (`busqueda_con_sugerencia`), la suite completa T01 a T22, un
benchmark que completa el de E2 y el informe final. Bloofi, filtros Bloom con
contadores o escalables, FKS, mochila y Huffman no se implementaron (solo se
explican en el informe y en la defensa).

| Prueba | Qué comprueba | Clase en `test_e3.py` |
|--------|---------------|-----------------------|
| T12 | gato/pato = 1, abc/abc = 0, abc/ab = 1; tabla, simetría y reconstrucción | `T12DistanciasConocidas` |
| T13 | «pythom» sugiere «python» a distancia 1 | `T13ConsultaPythom` |
| T20 | solo distancia <= max_dist; orden (distancia, término); empates; la consulta exacta no altera los IDs | `T20SugerenciasLimiteYEmpate` |
| T22 | las mediciones registran semilla, familias A y B, D, P, V, J, repeticiones, unidades y entorno; se detienen si las salidas difieren | `T22ReproducibilidadDeMediciones`, `T22SeDetieneSiLasSalidasDifieren` |

Regresión: las pruebas de E1 y E2 siguen pasando. Cambio registrado como
delta en `test_engine_search.py`: en T16 el adaptador ya no espera
`NotImplementedError` en `sugerir`, sino `[("python", 1)]` para «pythom».
`pruebas/matriz_pruebas.py` corre un ejemplo de cada prueba T01 a T22 y
guarda lo esperado, lo obtenido y el estado en `evidencias/matriz_T01_T22.csv`.

## Decisiones de E3

- Recurrencia de Levenshtein: `dp[i][0] = i`, `dp[0][j] = j` y
  `dp[i][j] = min(borrar, insertar, igualar o sustituir)` con costo 0 si las
  letras son iguales y 1 si no. Se guarda la tabla completa (Θ(m·n) tiempo y
  espacio) para poder reconstruir las operaciones.
- Poda de `sugerir`: la distancia nunca es menor que la diferencia de
  longitudes, así que se descartan sin calcular los términos cuya longitud
  difiere de la consulta en más de `max_dist`. No cambia el resultado (hay
  prueba contra la búsqueda sin poda y contra un oráculo recursivo).
- Orden de las sugerencias: `(distancia, término)`; los empates quedan en
  orden alfabético. La distancia 0 aparece si la palabra existe.
- `busqueda_con_sugerencia` busca primero la palabra exacta. Si existe,
  devuelve `(IDs, [])`; si no existe, devuelve `([], sugerencias)`. La lista
  exacta nunca se altera. Usa la misma normalización y validación de palabra
  única que la búsqueda exacta, y lee todo de un solo estado del corpus.
- `max_dist` debe ser un entero mayor o igual a 0 (no se acepta bool, decimal
  ni texto).
- Benchmark de E3: cada caso tiene 1 corrida de calentamiento y 7
  repeticiones, con mediana e IQR; el entorno va en cada fila del CSV. Las
  sugerencias, el ranking y la materialización de posteos se miden aparte.
  `T(Q) = B + Q·t` se estima con B y t medidos; los valores para Q grande son
  estimaciones, no mediciones, y se compara contra una corrida real con
  Q = 1000.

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
