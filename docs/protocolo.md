# Protocolo Experimental — Entrega 2 (RAG Forense)

**Versión propuesta para integración — 4 de diciembre de 2026.** Los parámetros siguientes deben ser acordados por ambos integrantes y comprobados en una corrida piloto antes del experimento definitivo. No constituyen resultados experimentales.

## 1. Objetivo

Comparar tres estrategias de fragmentación textual (`fixed_size`, `sentence_aware` y `semantic`) sobre el mismo corpus forense simulado en español. Mantener constantes el modelo de embeddings, el filtro relacional, el recuperador, el LLM, las instrucciones y las preguntas. La variable independiente es la estrategia de chunking y su configuración definida en la sección 4.

Hipótesis de trabajo: la segmentación semántica podría recuperar contextos más coherentes que la fragmentación por ventanas fijas. Esta hipótesis debe contrastarse con los resultados; no se presupone que una estrategia sea superior.

## 2. Corpus y conjunto de evaluación

- 14 expedientes judiciales simulados (7 por integrante).
- 40 documentos TXT en español, de 400 a 800 palabras cada uno.
- 60 fotografías sintéticas asociadas a evidencias y, cuando corresponda, a peritajes.
- 20 preguntas fijas con `ground_truth`: 10 de hecho puntual y 10 multipárrafo. El identificador de referencia y el tipo de pregunta se conservan en los JSON del corpus.
- 60 ejecuciones objetivo: las mismas 20 preguntas en cada una de las tres estrategias. Se espera un registro de `consultas` y uno de `evaluaciones` por ejecución satisfactoria.

Antes de iniciar, verificar conteos, referencias, ausencia de duplicados y correspondencia entre preguntas, respuestas de referencia y documentos. Conservar la versión del corpus mediante el hash del commit de Git. No cambiar los documentos ni las preguntas entre estrategias.

## 3. Modelos y representación vectorial

### 3.1. Texto

- Modelo: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Dimensión 384 y normalización L2 en `embeddings_texto.embedding` y `preguntas.embedding_texto`.
- Fragmentos, oraciones y preguntas comparten la revisión `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Verificar el SHA-256 de `model.safetensors` antes de cargarlo. El valor comprobado en el piloto es `eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b`.
- Codificar el texto original sin prefijos `query:` ni `passage:`. Para preguntas, admitir hasta `model.max_seq_length` (128 en este checkpoint), incluidos tokens especiales, y rechazar cualquier exceso. Los 120 tokens de contenido de la sección 4 se aplican a los fragmentos.

### 3.2. Imágenes y consultas cruzadas

- OpenCLIP `ViT-B-32`, pesos `openai`, dimensión 512, normalización L2 y `force_quick_gelu=True` en las torres visual y textual. La revisión del piloto es `a6f597a30f7b82c51704746581f9a4e41421e878`. Verificar `open_clip_model.safetensors` con SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`.
- Generar embeddings de imágenes a partir de píxeles, nunca de nombres de archivo o rutas. Usar el preprocesamiento oficial del mismo checkpoint.
- Para texto a imagen, usar el codificador textual del mismo CLIP, con el resultado en `preguntas.embedding_clip`; no comparar vectores MiniLM con vectores CLIP.
- Para imagen a imagen, codificar la imagen de entrada con el mismo codificador visual. Para imagen a texto, codificar en el espacio CLIP un catálogo textual de descripciones de fotografías y devolver sus referencias; esto no equivale a recuperar fragmentos de documentos mediante MiniLM. Si el alcance exige recuperar documentos desde imágenes, acordar e implementar adicionalmente una representación textual CLIP de esos documentos antes de afirmar que se cumple esa modalidad.
- Registrar `open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878` como identidad de las fotografías. Conservar sus etiquetas y el SHA-256 del checkpoint en `embeddings_imagen.metadata`.
- Comprobar el contexto efectivo de 77 posiciones. Para cada pregunta se usan los primeros 75 tokens BPE de contenido como máximo, con SOT al inicio, EOT después del contenido y padding a la derecha. Registrar los conteos original y utilizado, y los tokens descartados. El texto almacenado permanece intacto y es la única fuente del embedding de la pregunta.
- En recuperación visual en español pueden perderse matices del vocabulario y detalles que queden fuera del prefijo BPE. Las demostraciones usan el español original, sin traducción automática ni uso del `ground_truth` como entrada.

### 3.3. Distancia

Usar distancia coseno (`<=>` de pgvector), con similitud `1 - distancia`. Comparar únicamente vectores del mismo espacio y modelo.

### 3.4. Compatibilidad de preguntas históricas

La auditoría recalcula ambas modalidades en una lectura de Neon sin escrituras. Comprueba dimensión, finitud, norma unitaria (tolerancias relativa `1e-4` y absoluta `1e-6`), coseno mínimo `0.99999` y coincidencia por coordenada (tolerancias relativa `1e-4` y absoluta `1e-5`). El informe registra el coseno, la diferencia absoluta máxima, el estado y las huellas de los vectores. Una coincidencia demuestra compatibilidad numérica con el contrato dentro de esas tolerancias. La revisión original de los vectores históricos sigue sin acreditación documental.

La actualización selectiva conserva los MiniLM compatibles y vuelve a generar todos los CLIP cuando se elige esa modalidad. Verifica los valores almacenados en la misma transacción y revierte por defecto. Bloquea cualquier sustitución si la pregunta afectada tiene consultas previas, incluidas sus evaluaciones. El esquema registra las fotografías devueltas y no registra si se solicitó recuperación visual y esta quedó vacía, por lo que la misma protección se aplica a CLIP. Los comandos operativos están en el README.

Para confirmar la ingesta se exige el informe de una auditoría o de una actualización confirmada, con cobertura de las modalidades seleccionadas. Bajo bloqueo transaccional se comprueban configuración, conteo, UUID, texto, expediente y huella SHA-256 de los bytes float32 little-endian de los vectores vigentes. La ingesta vuelve a calcular los vectores con los checkpoints verificados y, en modo completo, exige los 20 UUID del conjunto informado. El recuperador verifica los vectores de las modalidades consultadas y filtra los candidatos por modelo y metadatos del checkpoint.

## 4. Estrategias de chunking (tope común)

Las tres estrategias utilizan un máximo de **120 tokens de contenido** por fragmento y deben satisfacer la longitud real máxima del modelo, incluidos tokens especiales. Este límite deja margen respecto a los 128 tokens de secuencia publicados por MiniLM. El tope es una decisión experimental propuesta, no un requisito original del enunciado.

| Valor en PostgreSQL | Configuración | Tope de contenido |
| --- | --- | ---: |
| `fixed_size` | Ventana de 120 tokens, solapamiento de 16 tokens (avance de 104) | 120 |
| `sentence_aware` | Hasta 5 oraciones; solapamiento de 1 oración completa si cabe y permite avanzar | 120 |
| `semantic` | Agrupar oraciones consecutivas si su similitud coseno con la oración anterior es >= 0.80; sin solapamiento | 120 |

Reglas comunes:

- Conservar el orden del texto y no mezclar documentos distintos en un fragmento.
- Dividir previamente las oraciones que individualmente excedan el límite, usando ventanas de tokens sin solapamiento en esa subdivisión y preservando todo el contenido. Aplicar la misma regla a ambas estrategias basadas en oraciones.
- Verificar nuevamente la longitud al reconstruir cada fragmento con texto, ya que la tokenización de una concatenación puede diferir de la suma de sus partes.
- Garantizar que el algoritmo siempre avance, sin fragmentos vacíos ni duplicaciones accidentales; preservar la última ventana parcial.
- Guardar `documento_id`, `estrategia_chunking`, `chunk_index` desde cero, `chunk_texto`, `embedding`, `modelo_vectorizador` y metadatos de longitud/configuración. No sobrescribir una configuración experimental con otra sin gestionar la versión de la ingesta.

## 5. Parámetros fijos del pipeline RAG

| Parámetro | Configuración propuesta |
| --- | --- |
| Recuperación textual | `top_k = 5` (o todos si hay menos de cinco) |
| Filtro SQL | Estrategia y expediente indicado por `preguntas.expediente_id`; incluir documentos del expediente y de sus peritajes mediante la relación XOR |
| Ranking | Distancia coseno ascendente, con desempate estable por identificador |
| LLM generador | Groq, `openai/gpt-oss-20b`, sujeto a disponibilidad de la cuenta |
| Temperatura | `0.0` si la API la admite; no garantiza reproducibilidad exacta |
| Límite de salida | 1024 tokens de completado propuestos; verificar que no cause respuestas truncadas, incluyendo razonamiento si aplica |
| Herramientas externas | Desactivadas para el experimento |
| Recuperación visual | Separada de la comparación principal, `top_k_img = 2` para demostraciones multimodales |

Groq retiró `llama-3.1-8b-instant` para uso gratuito y de desarrolladores el 16 de agosto de 2026. Su reemplazo recomendado es `openai/gpt-oss-20b`. Comprobar el acceso y los límites gratuitos reales antes de ejecutar. Si se requiere otro modelo, elegirlo antes de las 60 corridas y registrar el cambio. No mezclar modelos entre estrategias.

El experimento principal usa `top_k_img = 0` y recupera fragmentos textuales para aislar el efecto de chunking. Las fotografías y sus descripciones se usan en demostraciones separadas; no enviar píxeles a un LLM que solo admite texto. No incluir el `ground_truth` en el prompt del generador.

**System prompt fijo:**

> Eres un asistente técnico forense. Responde la pregunta únicamente con base en el contexto recuperado de los documentos del expediente. No inventes datos, códigos, fechas ni nombres. Si el contexto no contiene información suficiente para responder, indícalo explícitamente. Cita el código o título del documento fuente en tu respuesta.

**Formato fijo del mensaje de usuario:** contexto numerado con título y texto de cada fragmento, seguido de la pregunta. Mantener el orden de recuperación. Registrar los parámetros definitivos de razonamiento y generación que admita la API, además de versiones de dependencias y modelos. Ejecutar primero un piloto; no incluir sus resultados en la corrida definitiva.

## 6. Evaluación automática (RAGAS)

Usar las métricas definidas en el esquema: `faithfulness`, `answer_relevancy` y `context_recall`. Los datos de evaluación serán la pregunta, la respuesta generada, los contextos efectivamente recuperados y el `ground_truth`.

- Fijar antes de las 60 corridas la versión de RAGAS, el modelo evaluador y el modelo de embeddings para evaluación, verificando su compatibilidad y disponibilidad. Como candidato inicial, utilizar `openai/gpt-oss-20b` también para evaluación y MiniLM multilingüe como embeddings, sujeto a piloto de las métricas; documentar el posible sesgo si el generador actúa como evaluador.
- El evaluador usa la instancia devuelta por `cargar_minilm`. Abre el checkpoint local tras verificar el SHA-256 y la revisión fijada. Codifica en CPU, en 384 dimensiones y con normalización L2. `modelo_embeddings` admite únicamente el identificador del contrato y `evaluator_bundle` permite reutilizar la tupla de `crear_evaluador_ragas` con sus embeddings verificados. [Contrato de modelos](../src/modelos.py)
- RAGAS recibe la pregunta, la respuesta y los contextos recuperados tal como se preparan para la evaluación. El adaptador entrega cada texto que RAGAS solicita codificar como una sola entrada de MiniLM, reemplazando los saltos de línea por espacios. Sentence Transformers aplica su truncamiento al `max_seq_length` efectivo del modelo, incluidos los tokens especiales. El límite de 120 tokens de contenido se aplica a la fragmentación del corpus. El LLM evaluador sigue usando su propia ventana de contexto.
- Cada evaluación del experimento registra `embeddings_evaluador` en `reports/telemetria_experimento.jsonl`, junto con el identificador de la consulta y el modelo LLM evaluador. El registro incluye el modelo MiniLM, la revisión y el SHA-256 de la instancia cargada, la dimensión, la normalización, el dispositivo y el límite efectivo de tokens.
- Mantener el mismo evaluador y los mismos parámetros en todas las estrategias. No sustituir fallos por ceros ni inventar valores. Registrar y reintentar fallos con la misma configuración, sin duplicar ejecuciones definitivas.
- Registrar `consultas` con `pregunta_id`, funcionario, expediente aplicado, estrategia y modelo LLM; `resultados_recuperacion` con el fragmento, posición y similitud; y `evaluaciones` con las métricas y `modelo_evaluador`. Respetar el XOR de resultados y una evaluación por consulta.
- Calcular por estrategia número de fragmentos, tiempo de recuperación, tiempo de generación y promedio de las tres métricas, con cantidad de resultados válidos. Informar también resultados por tipo de pregunta y dispersión de las métricas. Si se usan `context_precision` o `answer_correctness` como métricas adicionales, registrarlas en archivos de resultados separados, no en columnas inexistentes.
- Mantener separadas las latencias de recuperación y de generación. Para comparar recuperación usar el mismo modo de búsqueda (exacta o indexada, elegido antes del piloto definitivo), las mismas condiciones y el mismo filtro.

## 7. Entorno y reproducibilidad

- Neon PostgreSQL 18.7 y pgvector 0.8.6, según inspección inicial; volver a comprobar las versiones antes de ejecutar. Base `neondb`, esquema `public`.
- Python local para validación y carga relacional; Google Colab para ingesta vectorial y experimentos. Registrar versiones efectivamente instaladas y revisión de modelos.
- El archivo de restricciones de Colab registra las versiones observadas para CPU. Se usa con `pip install -r requirements.txt -c constraints-colab.txt --extra-index-url https://download.pytorch.org/whl/cpu`. La resolución completa incluye paquetes transitivos adicionales. [Restricciones de Colab](../constraints-colab.txt)
- Credenciales mediante `.env` local o secretos de Colab. Nunca subir contraseñas, claves API o cadenas de conexión al repositorio.
- Ejecutar primero el cargador relacional sin `--apply`, comprobar los conteos y que el `ROLLBACK` no deja registros nuevos. Usar `--apply` solo tras validar en una rama de pruebas y acordar el despliegue.
- El piloto de ingesta se ejecutó por CPU en una rama aislada de Neon con dos expedientes, cinco documentos y cinco fotografías. Generó 300 embeddings textuales (43 fragmentos `fixed_size`, 56 `sentence_aware` y 201 `semantic`) y cinco vectores visuales. La prueba con `ROLLBACK` dejó cero inserciones y la prueba con `COMMIT` persistió los 305 vectores. Las recargas idempotentes y concurrentes reutilizaron esos vectores sin inserciones adicionales ni discrepancias.
- El piloto de recuperación verificó 12 búsquedas textuales frente a SQL y ejecutó una prueba funcional de RAG y RAGAS. Los informes del piloto registran cero consultas, resultados de recuperación y evaluaciones persistidos. El informe de la ingesta completa (T05) y las 60 corridas definitivas corresponden a sus propias ejecuciones.

## 8. Referencias técnicas

- Configuración de MiniLM: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/sentence_bert_config.json
- Ficha del modelo: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Retiro de modelos Groq: https://console.groq.com/docs/deprecations
- Modelos disponibles: https://console.groq.com/docs/models
- Límites de uso: https://console.groq.com/docs/rate-limits

Consultar y registrar las versiones y condiciones efectivas antes del experimento. Fecha de revisión del protocolo: 4 de diciembre de 2026.
