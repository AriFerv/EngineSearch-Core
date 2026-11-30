# Bitácora — EngineSearch-Core E1 y E2

- Ari Gabriel Fernandez Villarreal, matrícula M045944

Registrar aquí, con fecha, cada implementación, revisión o prueba.
Anotar también las herramientas o ayudas externas utilizadas,
conforme a las reglas de integridad del curso.

|   Fecha    | Tipo (implementación / revisión / prueba) | Módulo o prueba | Descripción |
|------------|-------------------------------------------|-----------------|-------------|
| 2026-11-01 | implementación | src/, pruebas/, datos/ | Analice el proyecto y empece a realizar el borrador del codigo del proyecto. |
| 2026-11-02 | implementación | src/, pruebas/, datos/ | Termine el primer borrador de mi código con ayuda de Claude (asistente de IA). |
| 2026-11-04 | revisión | src/*.py | Recorrido guiado; respondí preguntas sobre normalización, carga atómica, índice e invariante del AVL. |
| 2026-11-04 | implementación | pruebas/test_engine_search.py | Comence a realizar pruebas y CSV para verificaciones con ayuda de Claude (asistente de IA). |
| 2026-11-05 | prueba | pruebas/test_engine_search.py | El programa finalmente ejecuto correctamente las pruebas T01-T08 y T14-T16 con Python 3.13.7|
| 2026-11-05 | prueba | src/main.py --demo | Ejecuté la demostración mínima (busca, python, ausente, consulta inválida, error de archivo). |
| 2026-11-05 | revisión | evidencias/E1_Evidencias_arifernandez.pdf | Se realizó el PDF estructurado con base en mis borradores, respuestas y ejecuciones reales, aplicando mejoras de redacción y un formato limpio con ayuda de Claude (asistente de IA)|
| 2026-11-05 | implementación | README.md | Completé mis datos, el enlace del repositorio, los comandos para Windows y el alcance. |
| 2026-11-05 | revisión | carpeta del proyecto | Revisé que el ZIP contenga todos los archivos pedidos para E1 y lo probé desde una copia limpia. |
| 2026-11-05 | entrega | repositorio y Blackboard | Subí el proyecto a GitHub y el ZIP a Blackboard. |
| 2026-11-30 | entrega | repositorio | Cloné mi repositorio de GitHub, comprobé que el código de E1 coincide con lo entregado y subí la etiqueta Git E1. |
| 2026-11-30 | implementación | src/tabla_hash.py, src/motor.py | Se escribió la tabla hash propia (FNV-1a, encadenamiento, rehash) y el modo `hash` del motor, adaptando plantillas de mis actividades del curso (S17, S18). Se aplico los archivos y los publiqué en dos commits. |
| 2026-11-30 | prueba | pruebas/test_e2.py (T09, T17, RT11) | Corrí la suite completa con la hash; incluye colisiones forzadas, diagnóstico y rehash sin pérdida, e igualdad con el AVL. |
| 2026-11-30 | implementación | src/bloom.py, src/motor.py | Claude (asistente de IA) transcribió el filtro Bloom propio (bytearray, SHA-256 indexado, m y k por fórmula, tasa empírica con semilla) y el modo `bloom_hash`, siguiendo mis actividades S20, S21 y S22 y el marco de decisión de S26. Yo apliqué los archivos y los publiqué en dos commits. |
| 2026-11-30 | prueba | pruebas/test_e2.py (T10, T18, T21) | Corrí la suite completa con el Bloom: 77 pruebas OK. |
| 2026-11-30 | implementación | src/ranking.py, src/motor.py, pruebas/interfaz_evaluacion.py | Claude (asistente de IA) escribió el ranking con Counting Sort estable y el oráculo con `sorted`, adaptando la plantilla `count_estable` de la lectura S12. Yo apliqué los archivos y los publiqué en dos commits. |
| 2026-11-30 | prueba | pruebas/test_e2.py (T11, T19) | Corrí la suite completa con el ranking: 99 pruebas OK. |
| 2026-11-30 | revisión | pruebas/test_engine_search.py | Delta de E1 registrado: T02 y T05 comparan también los modos hash y bloom_hash; en T16 el adaptador ya no espera NotImplementedError en bloom_hash ni en ranking. |
| 2026-11-30 | implementación | datos/generador_corpus.py, mediciones/benchmark.py, pruebas/test_mediciones.py, src/main.py | Claude (asistente de IA) escribió el generador de corpus con semilla (familias A y B), el benchmark con comprobación de igualdad de salidas y la consola de E2. Yo apliqué los archivos y los publiqué en cuatro commits. |
| 2026-11-30 | prueba | src/main.py --demo-e2 | Ejecuté la demostración mínima de E2 y vi la salida: AVL y hash iguales, colisión sin pérdida, Bloom «quizá» con resultado exacto, ranking con empates y rehash. |
| 2026-11-30 | prueba | mediciones/benchmark.py | Ejecuté en mi computadora el benchmark (familias A y B, D = 500, 2000 y 5000, 7 repeticiones, semilla 2026) y guardé mediciones/resultados_E2.csv. |
| 2026-11-30 | revisión | evidencias/E2_Evidencias_arifernandez.pdf | Se realizó el PDF con base en el código del repositorio y en mi archivo resultados_E2.csv. |
| 2026-11-30 | implementación | README.md | Se actualizó el README con los comandos, la estructura y el alcance de E2. |
| 2026-11-30 | implementación | src/levenshtein.py, src/motor.py, src/main.py | Claude (asistente de IA) escribió la distancia de Levenshtein por programación dinámica, adaptando mi actividad S29, además de `sugerir`, `busqueda_con_sugerencia` y el comando `sugerir` de la consola. Yo apliqué los archivos y los publiqué en tres commits. |
| 2026-11-30 | prueba | pruebas/test_e3.py (T12, T13, T20) | Corrí la suite completa con Levenshtein y las sugerencias: 148 pruebas OK. |
| 2026-11-30 | implementación | mediciones/benchmark_e3.py, pruebas/test_e3.py (T22) | Claude (asistente de IA) escribió el benchmark de E3 (sugerencias con y sin poda, colisiones desfavorables, ranking contra Fmax y V, frecuencias desiguales y perfiles de Q) y la prueba T22. Yo apliqué los archivos y los publiqué en dos commits. |
| 2026-11-30 | prueba | pruebas/ | Corrí la suite completa: 169 pruebas OK. |
| 2026-11-30 | prueba | mediciones/benchmark_e3.py | Ejecuté en mi computadora el benchmark de E3 (familias A y B, D = 500, 2000 y 5000, 7 repeticiones, semilla 2026) y guardé mediciones/resultados_E3.csv (242 filas). |
| 2026-11-30 | implementación | pruebas/matriz_pruebas.py | Claude (asistente de IA) escribió la matriz de pruebas T01-T22. Yo apliqué el archivo, lo corrí (22 de 22 casos OK) y publiqué en dos commits la matriz y evidencias/matriz_T01_T22.csv. |
| 2026-11-30 | revisión | informe_final.pdf | Se realizó el informe final de 10 secciones con base en el código del repositorio, mis archivos resultados_E2.csv y resultados_E3.csv y la matriz de pruebas. |
| 2026-11-30 | implementación | README.md | Se actualizó el README con los comandos, la estructura y el alcance de E3. |