# Guía de sustentación

**Sistema Híbrido Relacional-Vectorial para la Gestión y Consulta Inteligente de Evidencias Forenses Físicas y Digitales**

Universidad de Caldas · Bases de Datos Relacionales

Juan José Ipia Achury y Jacobo González Márquez · `feat/ingesta-consultas`

## Problema y objetivo

En un expediente, las transferencias de custodia se verifican con datos estructurados, mientras que los detalles de un hallazgo pueden aparecer en un dictamen, una bitácora o una fotografía. El sistema reúne esos registros en PostgreSQL, conserva las relaciones que sustentan la trazabilidad y usa pgvector para recuperar material por similitud. El RAG genera una respuesta a partir de los fragmentos recuperados y registra las fuentes que recibió. El corpus es ficticio.

## Arquitectura y modelo de datos

```mermaid
flowchart LR
    subgraph corpus ["Corpus simulado"]
        fuentes["Expedientes y preguntas JSON, informes TXT y fotografías JPEG"]
    end
    subgraph python ["Procesos Python"]
        ingesta["Carga relacional, chunking y vectorización"]
        busqueda["Consultas SQL y recuperación RAG"]
        generacion["Generación RAG y evaluación RAGAS"]
    end
    subgraph datos ["Neon PostgreSQL con pgvector"]
        relacional["Expedientes, custodia, documentos y fotografías"]
        vectores["Fragmentos, embeddings de fotos y de preguntas"]
        registro["Consultas, fuentes y evaluaciones"]
    end
    subgraph demo ["Sustentación"]
        clientes["Notebook y CLI"]
        editor["Neon SQL Editor"]
    end
    api["Groq"]
    fuentes -->|"Provee los datos"| ingesta
    ingesta -->|"Carga registros"| relacional
    ingesta -->|"Persiste embeddings"| vectores
    busqueda -->|"Aplica relaciones y filtros"| relacional
    busqueda -->|"Ordena por coseno"| vectores
    busqueda -->|"Entrega contextos"| generacion
    generacion -.->|"Solicita generación y evaluación"| api
    generacion -->|"Registra resultados"| registro
    clientes -->|"Ejecutan consultas de lectura"| busqueda
    clientes -->|"Leen resultados persistidos"| registro
    editor -->|"Ejecuta SELECT"| relacional
    editor -->|"Consulta vectores y evaluaciones"| vectores
    editor -->|"Consulta el progreso"| registro
```

Las 15 tablas conectan tres partes del sistema. Un expediente agrupa evidencias, peritajes y preguntas. Los embalajes y sus transferencias permiten seguir la custodia. `evidencias_analizadas` relaciona evidencias y peritajes N:M. Una fotografía pertenece a una evidencia y puede vincularse a un peritaje que analizó esa misma evidencia. Los documentos se vinculan directamente al expediente o a un peritaje, y de cada documento salen los fragmentos. Cada ejecución RAG pertenece a una pregunta y un funcionario, registra el expediente aplicado cuando corresponde y puede tener varias fuentes y una evaluación. [Esquema PostgreSQL](../sql/schema.sql)

| Restricción | Implementación y efecto |
| --- | --- |
| PK | Las entidades principales usan `id` UUID. La PK compuesta de `evidencias_analizadas` impide repetir el par evidencia–peritaje. |
| FK | `transferencias_custodia.embalaje_id` referencia el embalaje. La FK compuesta de `fotografias_evidencia(evidencia_id, peritaje_id)` exige la asociación registrada cuando hay peritaje. El vínculo directo de la foto con la evidencia es obligatorio. |
| UNIQUE | Aplica al radicado, rótulo, precinto, código de foto y número de dictamen. También a `(documento_id, estrategia_chunking, chunk_index)`, `(fotografia_id, modelo_vectorizador)`, `(consulta_id, posicion)` en resultados y `evaluaciones.consulta_id`. |
| CHECK | Controla roles, estrategias permitidas, índices de fragmento desde 0, posiciones de recuperación desde 1, similitud en [-1, 1] y métricas en [0, 1] cuando se informan. Entre otras comprobaciones, exige entregar a un funcionario distinto y que los metadatos de embeddings sean objetos JSONB. |
| XOR con CHECK | `num_nonnulls(...) = 1` exige un único origen para `documentos_forenses` (expediente o peritaje) y una única modalidad para cada fila de `resultados_recuperacion` (embedding textual o visual). |

### Cadena de custodia

La transferencia identifica el embalaje. La evidencia se deriva por `transferencias_custodia → embalajes → evidencias`, conservando la tercera forma normal y permitiendo consultar los distintos embalajes de una evidencia. Un trigger protege la identidad del embalaje y su evidencia. Otro bloquea la fila de la evidencia para serializar transferencias concurrentes, comprueba que quien entrega es el custodio inicial o el último receptor de la evidencia, y exige una fecha posterior a la última transferencia y nunca anterior al hallazgo. El historial es de solo inserción y un trigger rechaza cambios y borrados de eventos.

En C02, `SELLO-98421` identifica un embalaje de `EV-001-A` en `EXP-001`. El corpus registra tres movimientos el 15 de marzo de 2026, hora de Colombia. A las 11:00 Andrés Salazar entrega a Laura Méndez, a las 13:00 Laura entrega a Carlos Ramírez y a las 14:30 Carlos devuelve a Laura. El historial consultado por precinto se refiere a un embalaje. La regla que calcula el custodio vigente considera todos los embalajes de la evidencia. [Esquema y triggers](../sql/schema.sql) · [Registro de custodia del corpus](../data/parte1/documentos/doc_02.txt)

## Fragmentación y espacios vectoriales

| Estrategia | Parámetros implementados |
| --- | --- |
| `fixed_size` | Ventana de hasta 120 tokens de contenido y solapamiento de 16. El avance nominal con ventana llena es de 104 tokens. |
| `sentence_aware` | Hasta cinco oraciones y 120 tokens de contenido. Se repite una oración completa si cabe y permite avanzar. |
| `semantic` | Agrupa oraciones consecutivas mientras el coseno entre la nueva y la anterior sea al menos 0,80 y el fragmento siga dentro del límite. Sin solapamiento. |

Las tres estrategias respetan también el límite efectivo de 128 tokens de secuencia de MiniLM, incluidos los especiales. En las estrategias por oraciones se subdividen primero las oraciones que no caben. La ingesta guarda texto, índice, conteos de tokens y configuración por fragmento. La celda 3 compara los primeros fragmentos de las tres estrategias para un único documento. Prefiere la bitácora `doc_02.txt` si está disponible con las tres. [Implementación de chunking](../src/ingesta/chunking.py) · [Metadatos de ingesta](../src/ingesta/vectorizar.py)

- **MiniLM** codifica los fragmentos en español y las preguntas textuales en 384 dimensiones. La ingesta y el recuperador comparten el checkpoint fijado y normalizan L2.
- **OpenCLIP** usa `ViT-B-32`, pesos `openai` y QuickGELU para codificar tanto píxeles como preguntas en un espacio compartido de 512 dimensiones. La torre textual dispone de 77 posiciones con tokens especiales y usa hasta 75 tokens BPE de contenido.
- **Distancia coseno** se calcula con `<=>`. La similitud es `1 - distancia` y puede ser negativa. Las consultas vectoriales e híbridas validan dimensión y norma de la referencia. Para los candidatos también exigen identidad, revisión, SHA-256 y normalización L2 en metadatos, además de comprobar la norma. OpenCLIP valida también arquitectura, pesos y QuickGELU. Las referencias en `preguntas` carecen de metadatos de checkpoint en el esquema y su compatibilidad numérica se auditó aparte. [Modelos](../src/modelos.py) · [SQL vectorial](../src/consultas/sql_vectorial.py) · [Protocolo](protocolo.md#34-compatibilidad-de-preguntas-históricas)

## Consultas y hallazgos demostrados

| Consulta | Demostración |
| --- | --- |
| C01 | `EXP-001` y etiqueta exacta `macro` en JSONB. En los resultados guardados apareció `FOTO-002`, asociada a `EV-001-A`. |
| C02 | Cadena de custodia de `SELLO-98421`, ordenada por fecha y UUID. |
| C03 | Número de evidencias por estado. En el corpus validado hay 14 en custodia, 11 en laboratorio y 1 en peritaje. |
| V01 y H01 | Misma pregunta sobre el sello y misma estrategia `sentence_aware`. La primera busca globalmente. La segunda limita candidatos a `EXP-001`, resolviendo el expediente por el documento o el peritaje. |
| H02 | Pregunta sobre `PER-001-A` y filtro `peritajes.disciplina = 'lofoscopia'`. Usa documentos vinculados a peritajes. |
| V02 y H03 | La pregunta visual parte de `FOTO-002` y ambas excluyen esa fotografía. H03 exige además la etiqueta exacta `macro`, sin restricción de expediente. |
| V03 y H04 | La pregunta sobre el sello se proyecta en OpenCLIP. H04 restringe el radicado a `EXP-001` por la relación fotografía–evidencia–expediente. |

Hallazgos históricos de las ejecuciones verificadas en Neon (T07 y T08). Los datos actuales se vuelven a leer durante la sustentación.

| Consulta | Candidatos elegibles observados | Devueltos | De `EXP-001` |
| --- | ---: | ---: | ---: |
| V01 | 440 | 5 | 0 de 5 |
| H01 | 33 | 5 | 5 de 5 |
| V03 | — | 5 | 0 de 5 |
| H04 | 5 | 5 | 5 de 5 |

H03 tuvo **6 candidatos elegibles** y devolvió **5**. En la comparación guardada, 2 de 5 resultados de V02 tenían la etiqueta `macro` y 5 de 5 de H03 la tenían. El conteo por expediente mide el alcance del filtro. Por sí solo, pertenecer al expediente no constituye una medida de relevancia semántica ni de precisión forense. Los respaldos históricos de `outputs/` incluyen los resultados T07 y T08 y el inventario de la ingesta T05, que registra 440 fragmentos `sentence_aware`. [Consultas de producción](../src/consultas/pruebas_consultas.py) · [Validación de híbridas](../scripts/validar_consultas_hibridas.py)

## RAG, RAGAS y experimento

1. El recuperador lee la pregunta y su embedding. Para el experimento filtra fragmentos por la estrategia y el expediente de `preguntas.expediente_id`, ordena por distancia y desempata por UUID.
2. El generador arma un contexto numerado con títulos y fragmentos y lo envía con la pregunta a Groq. El prompt exige responder con las fuentes y reconocer si el contexto es insuficiente. La respuesta de referencia `ground_truth` se reserva para evaluación.
3. La ejecución se guarda en `consultas` y las fuentes con posición y similitud en `resultados_recuperacion`. RAGAS usa la pregunta, la respuesta, los contextos textuales recuperados y el `ground_truth` para las métricas que lo requieren. Sus puntajes se guardan en `evaluaciones`. [Recuperador](../src/rag/retriever.py) · [Generador](../src/rag/generator.py) · [Evaluación](../src/evaluacion/evaluar_ragas.py)

| Métrica | Qué mide en este diseño |
| --- | --- |
| `faithfulness` | Qué proporción de las afirmaciones de la respuesta puede sustentarse con los contextos entregados. |
| `answer_relevancy` | En qué medida la respuesta atiende la pregunta. La implementación configura `strictness=1` y usa MiniLM verificado en el evaluador. |
| `context_recall` | Cuánto de la información de la respuesta de referencia puede respaldarse con los contextos recuperados. |

El diseño empareja las mismas 20 preguntas (10 puntuales y 10 multipárrafo) con las tres estrategias, para **60 pares**. Mantiene fijos el corpus, los filtros, MiniLM, `top_k=5`, `top_k_img=0`, el prompt, los modelos generador y evaluador y la temperatura 0,0. En la configuración de producción el generador y el evaluador usan `openai/gpt-oss-20b` por defecto y el orquestador fija 1024 tokens de completado para generación, 2048 para el evaluador y razonamiento `low` para GPT-OSS. La visualización incluye media y desviación estándar muestral por estrategia y métrica. Cada cálculo usa su propio n de valores válidos. Los valores nulos se cuentan entre evaluaciones registradas y las consultas sin evaluación figuran en el progreso. Con n menor que 2 la desviación muestral se muestra vacía. [Orquestador](../src/evaluacion/correr_experimento.py) · [Reporte existente](../src/evaluacion/generar_reporte.py) · [Protocolo](protocolo.md)

### Reanudación

El orquestador toma un bloqueo asesor de sesión en el endpoint directo y consulta los pares `(pregunta_id, estrategia_chunking)` existentes. Si detecta duplicados, detiene la ejecución. Verifica la huella del manifiesto antes de reanudar, cotejando configuración, inventario, preguntas, dependencias y huellas de código, entre otros datos. Si hay consultas persistidas y falta el manifiesto, se necesita restaurar el original. Omite cada par con sus tres métricas válidas. Si la consulta ya existe con evaluación ausente o incompleta, recarga su respuesta y fuentes y evalúa sobre el mismo UUID. Para un par sin consulta, genera y persiste la respuesta antes de evaluar. `evaluaciones.consulta_id` es único y permite guardar la evaluación sobre la misma ejecución. [Orquestador y control de estado](../src/evaluacion/correr_experimento.py) · [Persistencia de evaluaciones](../src/evaluacion/evaluar_ragas.py)

### Limitaciones

- El límite diario de tokens de Groq interrumpió la corrida definitiva. La celda 6 y los bloques SQL leen el estado vigente. Con resultados parciales, las medias son descriptivas y pueden reflejar muestras diferentes. El reporte de sustentación deja sin decidir cuál estrategia rinde mejor.
- El corpus es simulado y pequeño. El coseno mide cercanía en el espacio del modelo. RAGAS es una estimación automática y el uso del mismo LLM como generador y juez puede introducir sesgo. La revisión pericial sigue siendo necesaria para conclusiones forenses.
- OpenCLIP puede perder matices del español y de contenido que supera el límite de tokens. El flujo implementado demuestra texto a texto, imagen a imagen y texto a imagen.
- PostgreSQL conserva el resultado y sus fuentes. Las latencias de generación, el `finish_reason` y el consumo de tokens dependen de la telemetría del experimento. El notebook y el SQL consultan las tablas y por esa vía no pueden certificar truncamiento ni consumo.
- El SQL expone `estado_referencia` de las búsquedas V/H. Una fila diagnóstica con `embedding_id` nulo indica ausencia de vecinos o una referencia sin vector compatible, según el estado. Una referencia inexistente no produce filas. En Python, las referencias inválidas generan un error explícito.

## Ejecutar el notebook de sustentación

La demostración consulta vectores, respuestas y métricas ya persistidos mediante transacciones de solo lectura. El notebook no genera embeddings, no llama a Groq y se ejecuta sin `GROQ_API_KEY`.

### VS Code y Jupyter en Windows

1. Abre la raíz del repositorio en VS Code. Desde PowerShell prepara `.venv` con Python 3.10 o posterior e instala las dependencias de demostración. Si ya tienes un `.env`, conserva ese archivo.

   ```powershell
   if (-not (Test-Path .venv)) { python -m venv .venv }
   .\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

2. Completa `DATABASE_URL` en el `.env` de la raíz con la conexión a la base que contiene el corpus auditado. Usa un rol de lectura si está disponible. Incluye `sslmode=require`, `sslmode=verify-ca` o `sslmode=verify-full`. Los modos de verificación requieren una configuración de certificados compatible con libpq. El notebook también admite `DATABASE_URL` como variable del entorno del kernel.
3. En VS Code, elige `.venv\Scripts\python.exe` con **Python: Select Interpreter**. Abre el notebook y escoge el mismo Python en **Seleccionar kernel**. En Jupyter, selecciona el kernel de `.venv`, que puedes registrar con el comando de la sección siguiente. [Notebook de sustentación](../notebooks/04_sustentacion.ipynb)
4. Ejecuta las seis celdas de código en orden. La primera muestra PostgreSQL, pgvector, la base y el esquema, TLS negociado por el cliente, solo lectura, aislamiento `REPEATABLE READ` y disponibilidad de las funciones vectoriales. Las siguientes presentan el modelo relacional, el chunking, las consultas clásicas, las búsquedas vectoriales e híbridas y el estado de RAG y RAGAS. Antes de guardar el notebook original, limpia las salidas.

Si `DATABASE_URL` tiene valores distintos en el entorno y en `.env`, el notebook detiene la ejecución. Corrige el valor obsoleto o conserva una única fuente. Para usar `.env`, quita la variable del PowerShell con `Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue` y reinicia el kernel. Si VS Code conserva un entorno anterior, ciérralo y vuelve a abrirlo desde ese PowerShell. Si ambos valores coinciden, el notebook usa el del entorno. En Colab, el secreto se consulta cuando ambas fuentes locales están vacías.

### Ejecutar y exportar con nbconvert

En Git Bash, desde la raíz del repositorio, registra el kernel dentro de `.venv`. Cuando vayas a ejecutar la demostración contra Neon, usa ese kernel para guardar las seis celdas ejecutadas en una copia.

```bash
.venv/Scripts/python.exe -m ipykernel install --sys-prefix --name sustentacion --display-name "Python (.venv sustentación)"
.venv/Scripts/python.exe -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=sustentacion \
  --output-dir=outputs/sustentacion --output=04_sustentacion_ejecutado \
  notebooks/04_sustentacion.ipynb
```

Para exportar las salidas de `outputs/sustentacion/04_sustentacion_ejecutado.ipynb` sin volver a ejecutar las consultas, convierte esa copia a HTML.

```bash
.venv/Scripts/python.exe -m nbconvert --to html --output-dir=outputs/sustentacion \
  outputs/sustentacion/04_sustentacion_ejecutado.ipynb
```

Abre `outputs/sustentacion/04_sustentacion_ejecutado.html` para revisar las salidas. Conserva el respaldo manual en `outputs/sustentacion/04_sustentacion_validacion_manual.ipynb`. Git ignora `.env` y `outputs/`. Mantén fuera del historial las credenciales y los resultados privados.

### Google Colab

1. Abre el notebook con una copia completa del repositorio en `/content/pj_bases_datos`. Si usas Drive u otra ubicación, monta la copia si hace falta y define `SUSTENTACION_ROOT` con la ruta a la raíz.
2. En una celda auxiliar de la sesión ejecuta `%pip install -r /content/pj_bases_datos/requirements-demo.txt`. Ajusta la ruta si la copia está en otra ubicación.
3. En **Secrets**, agrega `DATABASE_URL` con un modo SSL admitido y autoriza el acceso del notebook. Para que se use el secreto, deja `DATABASE_URL` sin valor en el entorno y en el `.env` de la copia de Colab.
4. Ejecuta las seis celdas de código en orden.

## Demostración desde Git Bash y el editor de Neon

Trabaja desde la raíz del repositorio, con el entorno existente activado. Para usar la CLI con Neon, configura `DATABASE_URL` como variable de entorno o en el `.env` local. El ejemplo lee la variable de forma silenciosa. Usa la base con el corpus auditado.

```bash
cd /c/ing_sistemas_UdC/bases_datos/pj_bases_datos
source .venv/Scripts/activate
python scripts/00_seed_relacional.py --validate-only
python -m src.consultas.pruebas_consultas --help
read -r -s -p 'DATABASE_URL de lectura: ' DATABASE_URL
printf '\n'
export DATABASE_URL
python -m src.consultas.pruebas_consultas --consulta suite --csv
```

El comando `--validate-only` trabaja con los archivos del corpus. La opción `--consulta suite` ejecuta las diez consultas con sus propios parámetros predeterminados. La CLI muestra filas y tiempos y exporta los resultados a `outputs/consultas_suite/`. Para mostrar cada caso de forma aislada, usa los siguientes comandos en el mismo entorno.

```bash
python -m src.consultas.pruebas_consultas --consulta C01 --radicado EXP-001 --etiqueta macro --csv
python -m src.consultas.pruebas_consultas --consulta C02 --precinto SELLO-98421 --csv
python -m src.consultas.pruebas_consultas --consulta C03 --csv
python -m src.consultas.pruebas_consultas --consulta V01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V02 --codigo-foto FOTO-002 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V03 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H02 --pregunta-id 56e8d16d-d227-40cd-84e7-1cb0803afe03 --tipo-peritaje lofoscopia --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H03 --codigo-foto FOTO-002 --etiqueta macro --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H04 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --top-k 5 --csv
```

- **Neon SQL Editor.** Selecciona la rama y base con el corpus en `public`. Pega y ejecuta [el archivo SQL completo](../sql/consultas_sustentacion.sql). Para mostrar una salida concreta, ejecuta en un solo bloque el `BEGIN` del archivo, el `SELECT` completo marcado con `-- @nombre` y `ROLLBACK`. Así puedes abrir directamente `@c02`, `@comparar_v01_h01` o `@progreso_rag`. Termina con `ROLLBACK` si una sesión quedó en una transacción abierta tras un error.

## Reparto de 20 minutos

| Tiempo | Integrante | Contenido y acción |
| --- | --- | --- |
| 00:00–02:00 | Juan José Ipia Achury | Problema, objetivo y arquitectura con el diagrama. |
| 02:00–05:00 | Juan José | Celdas 1 y 2. Mostrar PK, FK, restricciones XOR, modalidades y conteos vigentes. |
| 05:00–07:00 | Juan José | Celda 3. Contrastar dos fragmentos por estrategia en el mismo documento. |
| 07:00–10:00 | Juan José | Celda 4. Leer las tres transferencias de C02 y explicar la custodia por embalaje. Pasar por C01 y C03. |
| 10:00–14:00 | Jacobo González Márquez | Celda 5. Comparar V01/H01, V02/H03 y V03/H04, y ubicar H02 como filtro por disciplina. |
| 14:00–17:00 | Jacobo | Celda 6. Mostrar pregunta, fragmentos, respuesta, métricas y tamaños muestrales. |
| 17:00–19:00 | Jacobo | Explicar el diseño comparativo, la cuota diaria, el carácter provisional y la reanudación. |
| 19:00–20:00 | Jacobo | Mostrar el bloque SQL disponible en Neon y cerrar con las limitaciones. |

## Preguntas técnicas probables

1. **¿Por qué usar PostgreSQL con pgvector?** Las relaciones y restricciones viven en la misma base que los embeddings. Una consulta puede aplicar un filtro relacional y luego ordenar por distancia.
2. **¿Qué separa una evidencia de un embalaje?** La evidencia es el elemento identificado por rótulo. El embalaje es su contenedor identificado por precinto. Una evidencia puede tener varios embalajes.
3. **¿Cómo se identifica una transferencia?** Por su UUID. La FK al embalaje determina la evidencia y las dos FK a funcionarios indican quién entrega y quién recibe.
4. **¿Qué motivó la normalización de custodia?** `embalaje_id` determina `evidencia_id` en `embalajes`. Guardar también la evidencia en la transferencia duplicaría esa dependencia y permitiría contradicciones.
5. **¿Cómo se calcula el custodio vigente?** Se toma el receptor de la transferencia más reciente entre los embalajes de la evidencia. Si no hay transferencias, se usa `custodio_inicial_id`.
6. **¿Cómo se protegen las transferencias concurrentes?** El trigger bloquea la fila de la evidencia con `FOR UPDATE` antes de determinar el último custodio. Valida que quien entrega coincida y que la fecha sea posterior.
7. **¿Puede editarse una transferencia pasada?** Un trigger rechaza cambios o borrados en el historial mediante operaciones de fila.
8. **¿Para qué sirve la clave compuesta en `evidencias_analizadas`?** Identifica una asociación N:M sin repeticiones. Un trigger exige que ambos registros pertenezcan al mismo expediente.
9. **¿Cómo se verifica el peritaje de una foto?** Cuando se informa un peritaje, la FK compuesta exige la fila con esa misma evidencia y ese peritaje en `evidencias_analizadas`.
10. **¿Cómo se aplica XOR a documentos?** `num_nonnulls(expediente_id, peritaje_id) = 1`. Con un documento pericial se obtiene el expediente por el peritaje.
11. **¿Cómo se modela una submuestra?** `evidencia_padre_id` referencia otra evidencia del mismo expediente. El trigger exige que el padre exista al crear la submuestra y otro protege esa relación de cambios.
12. **¿Qué impide repetir un chunk?** La combinación de documento, estrategia e índice es única. Se puede guardar el mismo índice para el mismo documento bajo otra estrategia.
13. **¿Cómo se cuentan los vectores de preguntas?** Cada fila de `preguntas` tiene dos columnas vectoriales opcionales. Se cuenta cada valor presente, por separado, según su modalidad.
14. **¿Por qué existen dos dimensiones?** MiniLM genera 384 componentes para el texto. OpenCLIP genera 512 para imágenes y texto en un espacio compartido distinto.
15. **¿Cómo seleccionan el checkpoint?** Los cargadores fijan revisión y comprueban SHA-256 antes de usar los pesos. Las búsquedas filtran candidatos con identidad y metadatos coincidentes.
16. **¿Qué hace la normalización L2?** Divide cada vector por su norma. La ingesta valida la finitud y las búsquedas exigen norma unitaria dentro de una tolerancia de 0,000101.
17. **¿Cómo se interpreta un score negativo?** El coseno puede ser negativo. En estas consultas el score es `1 - <=>`; el orden se calcula por distancia ascendente.
18. **¿Por qué desempatar por UUID?** Da un orden reproducible ante distancias iguales y fija el límite de cinco resultados de forma determinista.
19. **¿Las demostraciones usan necesariamente HNSW?** El esquema tiene dos índices HNSW con `vector_cosine_ops`. Las consultas evaluadas materializan las distancias de los candidatos elegibles y ordenan ese conjunto. La mera presencia de un índice no garantiza que el plan lo utilice.
20. **¿Por qué V02 excluye la foto antes del límite?** La foto tendría una coincidencia consigo misma. Excluirla en el conjunto de candidatos permite dedicar los cinco puestos a otras fotografías.
21. **¿Qué agrega H03 frente a V02?** Usa la misma foto de entrada y exige que el arreglo JSONB de etiquetas contenga la cadena `macro`. El orden sigue siendo por coseno y UUID.
22. **¿Qué mide el cambio de 0/5 a 5/5 entre V01 y H01?** Mide la pertenencia al expediente de los resultados devueltos. Para establecer relevancia o precisión forense hace falta evaluar el contenido y la pertinencia de las fuentes.
23. **¿H02 filtra por el tipo de documento?** El filtro es `peritajes.disciplina`, con `lofoscopia` en esta demo. Los documentos deben estar vinculados a un peritaje.
24. **¿Por qué limitar el chunk a 120 tokens de contenido?** Deja espacio para los tokens especiales dentro del límite efectivo de 128. El código verifica el texto reconstruido porque su tokenización puede diferir de la suma de partes.
25. **¿Qué criterio usa la estrategia semántica para cortar?** Si el coseno con la unidad anterior cae por debajo de 0,80 o la incorporación supera el límite, cierra el fragmento y abre el siguiente.
26. **¿Cómo se rastrea una respuesta a sus fuentes?** `resultados_recuperacion` guarda posición, score y un único embedding de origen. Si es textual, se puede seguir el fragmento hasta el documento y su expediente.
27. **¿En qué momento se usa el `ground_truth`?** RAGAS lo usa en métricas que requieren referencia, como `context_recall`. El generador recibe los contextos y la pregunta.
28. **¿Cómo se interpretan los nulos de RAGAS?** Son métricas que no quedaron disponibles. Se excluyen de la media y de la desviación y se cuentan aparte. Una consulta puede existir sin fila en `evaluaciones`.
29. **¿Qué protege contra duplicar consultas al reanudar?** El orquestador toma un bloqueo de sesión, lee los pares y detiene la corrida si hay duplicados. El esquema garantiza una evaluación por consulta y el orquestador comprueba la unicidad del par experimental.
30. **¿Qué se puede concluir mientras faltan pares?** Se puede describir avance, tamaños muestrales y valores observados. Las comparaciones inferenciales requieren completar las corridas y considerar que las preguntas se repiten entre estrategias.
31. **¿Qué hace que el notebook sea de solo lectura?** Psycopg configura las conexiones para comenzar transacciones `READ ONLY` y la celda 1 verifica ese ajuste. Las celdas usan SELECT y funciones de consulta, y la lectura experimental toma un corte consistente.
32. **¿Por qué las latencias se discuten por separado?** El tiempo de las C/V/H mide `execute` más `fetchall`. El orquestador registra los tiempos de recuperación y generación por separado porque la latencia de Groq depende de otras condiciones.
