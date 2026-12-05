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
- Dimensión: 384; almacenamiento en `embeddings_texto.embedding` y `preguntas.embedding_texto`.
- Usar el mismo modelo y revisión para fragmentos, oraciones y preguntas; sin prefijos `query:` ni `passage:`.
- Normalizar los embeddings L2. Usar el tokenizador del modelo y verificar `model.max_seq_length`, que en su configuración publicada es 128. Contar tokens especiales al comprobar la longitud final. No truncar silenciosamente; si una pregunta excede el límite, resolverlo antes de congelar el conjunto de evaluación y documentar la decisión.

### 3.2. Imágenes y consultas cruzadas

- Modelo propuesto: OpenCLIP `ViT-B-32`, pesos `openai`, dimensión 512. Verificar disponibilidad, revisión y dimensión en la prueba piloto.
- Generar embeddings de imágenes a partir de píxeles, nunca de nombres de archivo o rutas. Usar el preprocesamiento oficial del mismo checkpoint.
- Para texto a imagen, usar el codificador textual del mismo CLIP, con el resultado en `preguntas.embedding_clip`; no comparar vectores MiniLM con vectores CLIP.
- Para imagen a imagen, codificar la imagen de entrada con el mismo codificador visual. Para imagen a texto, codificar en el espacio CLIP un catálogo textual de descripciones de fotografías y devolver sus referencias; esto no equivale a recuperar fragmentos de documentos mediante MiniLM. Si el alcance exige recuperar documentos desde imágenes, acordar e implementar adicionalmente una representación textual CLIP de esos documentos antes de afirmar que se cumple esa modalidad.
- Registrar el modelo y los metadatos en `embeddings_imagen`. Conservar las etiquetas del JSON en `embeddings_imagen.metadata` durante la ingesta, sin cambiar el esquema relacional.
- CLIP tiene un espacio diferente del modelo textual multilingüe. Comprobar el límite de su tokenizador y la calidad de las consultas en español; si se decide traducir o abreviar consultas visuales, fijar y documentar una política común antes de las pruebas multimodales. No truncar silenciosamente.

### 3.3. Distancia

Usar distancia coseno (`<=>` de pgvector), con similitud `1 - distancia`. Comparar únicamente vectores del mismo espacio y modelo.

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

El experimento principal utiliza exclusivamente fragmentos textuales para aislar el efecto de chunking. Las fotografías y sus descripciones se usan en demostraciones separadas; no enviar píxeles a un LLM que solo admite texto. No incluir el `ground_truth` en el prompt del generador.

**System prompt fijo:**

> Eres un asistente técnico forense. Responde la pregunta únicamente con base en el contexto recuperado de los documentos del expediente. No inventes datos, códigos, fechas ni nombres. Si el contexto no contiene información suficiente para responder, indícalo explícitamente. Cita el código o título del documento fuente en tu respuesta.

**Formato fijo del mensaje de usuario:** contexto numerado con título y texto de cada fragmento, seguido de la pregunta. Mantener el orden de recuperación. Registrar los parámetros definitivos de razonamiento y generación que admita la API, además de versiones de dependencias y modelos. Ejecutar primero un piloto; no incluir sus resultados en la corrida definitiva.

## 6. Evaluación automática (RAGAS)

Usar las métricas definidas en el esquema: `faithfulness`, `answer_relevancy` y `context_recall`. Los datos de evaluación serán la pregunta, la respuesta generada, los contextos efectivamente recuperados y el `ground_truth`.

- Fijar antes de las 60 corridas la versión de RAGAS, el modelo evaluador y el modelo de embeddings para evaluación, verificando su compatibilidad y disponibilidad. Como candidato inicial, utilizar `openai/gpt-oss-20b` también para evaluación y MiniLM multilingüe como embeddings, sujeto a piloto de las métricas; documentar el posible sesgo si el generador actúa como evaluador.
- Mantener el mismo evaluador y los mismos parámetros en todas las estrategias. No sustituir fallos por ceros ni inventar valores. Registrar y reintentar fallos con la misma configuración, sin duplicar ejecuciones definitivas.
- Registrar `consultas` con `pregunta_id`, funcionario, expediente aplicado, estrategia y modelo LLM; `resultados_recuperacion` con el fragmento, posición y similitud; y `evaluaciones` con las métricas y `modelo_evaluador`. Respetar el XOR de resultados y una evaluación por consulta.
- Calcular por estrategia número de fragmentos, tiempo de recuperación, tiempo de generación y promedio de las tres métricas, con cantidad de resultados válidos. Informar también resultados por tipo de pregunta y dispersión de las métricas. Si se usan `context_precision` o `answer_correctness` como métricas adicionales, registrarlas en archivos de resultados separados, no en columnas inexistentes.
- Mantener separadas las latencias de recuperación y de generación. Para comparar recuperación usar el mismo modo de búsqueda (exacta o indexada, elegido antes del piloto definitivo), las mismas condiciones y el mismo filtro.

## 7. Entorno y reproducibilidad

- Neon PostgreSQL 18.7 y pgvector 0.8.6, según inspección inicial; volver a comprobar las versiones antes de ejecutar. Base `neondb`, esquema `public`.
- Python local para validación y carga relacional; Google Colab para ingesta vectorial y experimentos. Registrar versiones efectivamente instaladas y revisión de modelos.
- Credenciales mediante `.env` local o secretos de Colab. Nunca subir contraseñas, claves API o cadenas de conexión al repositorio.
- Ejecutar primero el cargador relacional sin `--apply`, comprobar los conteos y que el `ROLLBACK` no deja registros nuevos. Usar `--apply` solo tras validar en una rama de pruebas y acordar el despliegue.

## 8. Referencias técnicas

- Configuración de MiniLM: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/sentence_bert_config.json
- Ficha del modelo: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Retiro de modelos Groq: https://console.groq.com/docs/deprecations
- Modelos disponibles: https://console.groq.com/docs/models
- Límites de uso: https://console.groq.com/docs/rate-limits

Consultar y registrar las versiones y condiciones efectivas antes del experimento. Fecha de revisión del protocolo: 4 de diciembre de 2026.
