# Protocolo Experimental — Entrega 2 (RAG Forense)

## 1. Objetivo
Comparar experimentalmente el desempeño de tres estrategias de fragmentación textual (`fixed-size`, `sentence-aware` y `semantic`) sobre el mismo corpus forense en español, manteniendo constantes el modelo de embeddings, el recuperador, el LLM y las preguntas de prueba.

## 2. Corpus y Conjunto de Evaluación
- **Expedientes:** 14 expedientes judiciales simulados (7 Integrante 1, 7 Integrante 2).
- **Documentos forenses:** 40 documentos en español (actas y dictámenes, 400–800 palabras c/u).
- **Fotografías:** 60 imágenes asociadas a evidencias (y opcionalmente a peritajes).
- **Preguntas de prueba:** 20 preguntas fijas almacenadas en la tabla `preguntas` con su `ground_truth` exacto (10 de hechos puntuales + 10 multipárrafo/síntesis).
- **Total de ejecuciones del experimento:** 20 preguntas × 3 estrategias = 60 registros en `consultas` y 60 en `evaluaciones`.

## 3. Modelos y Representación Vectorial
- **Embeddings de texto (384 dims):** `paraphrase-multilingual-MiniLM-L12-v2` (prefijo `"passage: "` para chunks y `"query: "` para preguntas).
- **Embeddings de imagen / texto-imagen (512 dims):** `CLIP ViT-B/32`.
- **Métrica de distancia:** Distancia coseno en `pgvector` (`<=>`), con similitud `1 - distancia`.

## 4. Estrategias de Chunking (Tope Único de Tokens)
Para garantizar una comparación justa sin truncamiento del tokenizador, las tres estrategias comparten un **tope máximo único de 192 tokens por chunk**:

| Estrategia (`estrategia_chunking`) | Configuración exacta | Tope máximo |
| :--- | :--- | :---: |
| `fixed-size` | Ventana fija de 192 tokens, overlap de 32 tokens | 192 tokens |
| `sentence-aware` | Máximo 5 oraciones completas por chunk, overlap de 1 oración (corte anticipado si supera 192 tokens) | 192 tokens |
| `semantic` | Agrupación de oraciones consecutivas con similitud coseno ≥ 0.80, sin overlap (corte si supera 192 tokens) | 192 tokens |

## 5. Parámetros Fijos del Pipeline RAG
- **Recuperación (`top_k`):** `k = 5` fragmentos textuales por consulta (filtrados estrictamente por `estrategia_chunking`).
- **Recuperación visual (opcional/multimodal):** `top_k_img = 2` fotografías mediante `embedding_pregunta_clip`.
- **LLM generador (API gratuita):** Groq API — modelo `llama-3.1-8b-instant`.
- **Temperatura:** `0.0` (respuestas deterministas).
- **System Prompt fijo:**
  > "Eres un asistente técnico forense. Responde la pregunta únicamente con base en el contexto recuperado de los documentos y fotografías del expediente. No inventes datos, códigos, fechas ni nombres. Si el contexto no contiene información suficiente para responder, indícalo explícitamente. Cita el código o título del documento fuente en tu respuesta."

## 6. Evaluación Automática (RAGAS)
- **Métricas obligatorias (tabla `evaluaciones`):** `faithfulness`, `answer_relevancy`, `context_recall`.
- **Métricas opcionales (nota extra):** `context_precision`, `answer_correctness`.
- Todas las corridas se registran en `consultas`, `resultados_recuperacion` y `evaluaciones` en Neon.