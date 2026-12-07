-- T09.1 | Sustentación en Neon SQL Editor
-- Selecciona la rama y base que contienen el corpus y el esquema public.
-- Pega el archivo completo y ejecútalo como un bloque. Para inspeccionar un
-- resultado individual, ejecuta desde BEGIN, incluye solo el SELECT completo
-- del bloque @ indicado y cierra con ROLLBACK en la misma ejecución.
-- V/H muestran estado_referencia. Una fila sin embedding_id es diagnóstica.
-- Si no hay filas, el UUID o código de referencia no existe en esta base.
-- Los literales de C/V/H vienen de pruebas_consultas.py y src/modelos.py.
BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY;

-- @inventario
-- Inventario de las 15 tablas del esquema. Cuenta todas las filas sin filtros
-- y ordena por nombre de tabla. Demuestra cobertura relacional y experimental.
SELECT tabla, filas
FROM (
    SELECT 'funcionarios' AS tabla, COUNT(*) AS filas FROM funcionarios
    UNION ALL SELECT 'expedientes_judiciales', COUNT(*) FROM expedientes_judiciales
    UNION ALL SELECT 'evidencias', COUNT(*) FROM evidencias
    UNION ALL SELECT 'embalajes', COUNT(*) FROM embalajes
    UNION ALL SELECT 'transferencias_custodia', COUNT(*) FROM transferencias_custodia
    UNION ALL SELECT 'peritajes', COUNT(*) FROM peritajes
    UNION ALL SELECT 'evidencias_analizadas', COUNT(*) FROM evidencias_analizadas
    UNION ALL SELECT 'fotografias_evidencia', COUNT(*) FROM fotografias_evidencia
    UNION ALL SELECT 'documentos_forenses', COUNT(*) FROM documentos_forenses
    UNION ALL SELECT 'embeddings_texto', COUNT(*) FROM embeddings_texto
    UNION ALL SELECT 'embeddings_imagen', COUNT(*) FROM embeddings_imagen
    UNION ALL SELECT 'preguntas', COUNT(*) FROM preguntas
    UNION ALL SELECT 'consultas', COUNT(*) FROM consultas
    UNION ALL SELECT 'resultados_recuperacion', COUNT(*) FROM resultados_recuperacion
    UNION ALL SELECT 'evaluaciones', COUNT(*) FROM evaluaciones
) AS inventario
ORDER BY tabla;

-- @fragmentos_por_estrategia
-- Compara cobertura del chunking en embeddings_texto. Cuenta fragmentos y
-- documentos distintos por estrategia, mostrando incluso estrategias vacías.
-- Orden por estrategia. Demuestra diferencias de granularidad del corpus.
WITH estrategias(estrategia) AS (
    VALUES ('fixed_size'), ('sentence_aware'), ('semantic')
)
SELECT s.estrategia, COUNT(et.id) AS fragmentos,
       COUNT(DISTINCT et.documento_id) AS documentos
FROM estrategias AS s
LEFT JOIN embeddings_texto AS et ON et.estrategia_chunking = s.estrategia
GROUP BY s.estrategia
ORDER BY s.estrategia;

-- @dimensiones
-- Mide vector_dims en los embeddings del corpus y las dos columnas de preguntas.
-- Incluye vectores ausentes y con dimensión inesperada. Orden por modalidad.
-- Demuestra la separación entre MiniLM de 384 y OpenCLIP de 512 dimensiones.
WITH dimensiones(modalidad, esperada, observada) AS (
    SELECT 'fragmento MiniLM', 384, vector_dims(embedding) FROM embeddings_texto
    UNION ALL SELECT 'foto OpenCLIP', 512, vector_dims(embedding) FROM embeddings_imagen
    UNION ALL SELECT 'pregunta MiniLM', 384, vector_dims(embedding_texto) FROM preguntas
    UNION ALL SELECT 'pregunta OpenCLIP', 512, vector_dims(embedding_clip) FROM preguntas
), modalidades(modalidad, esperada) AS (
    VALUES ('fragmento MiniLM', 384), ('foto OpenCLIP', 512),
           ('pregunta MiniLM', 384), ('pregunta OpenCLIP', 512)
)
SELECT m.modalidad, m.esperada AS dimension_esperada,
       ARRAY_AGG(DISTINCT d.observada ORDER BY d.observada)
           FILTER (WHERE d.observada IS NOT NULL) AS dimensiones_observadas,
       COUNT(d.observada) AS vectores,
       COUNT(d.modalidad) FILTER (WHERE d.observada IS NULL) AS ausentes,
       COUNT(*) FILTER (WHERE d.observada <> m.esperada) AS dimension_distinta,
       SUM(COUNT(d.observada)) OVER () AS vectores_totales
FROM modalidades AS m
LEFT JOIN dimensiones AS d USING (modalidad, esperada)
GROUP BY m.modalidad, m.esperada
ORDER BY m.modalidad;

-- @c01
-- Fotografías de EXP-001 con etiqueta exacta macro.
-- Une expedientes, evidencias, fotografías y embeddings visuales. LATERAL elige
-- una coincidencia por foto según modelo y UUID. Orden por código de foto.
-- Demuestra un JOIN relacional con un filtro de pertenencia JSONB.
SELECT x.codigo_radicado AS radicado,
       e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia,
       f.codigo_foto,
       f.tipo_encuadre,
       f.descripcion_tecnica,
       m.etiquetas,
       f.url_almacenamiento,
       f.fecha_captura
FROM expedientes_judiciales AS x
JOIN evidencias AS e ON e.expediente_id = x.id
JOIN fotografias_evidencia AS f ON f.evidencia_id = e.id
JOIN LATERAL (
    SELECT ei.metadata -> 'etiquetas' AS etiquetas
    FROM embeddings_imagen AS ei
    WHERE ei.fotografia_id = f.id
      AND (ei.metadata -> 'etiquetas') @> jsonb_build_array('macro'::text)
    ORDER BY ei.modelo_vectorizador, ei.id
    LIMIT 1
) AS m ON TRUE
WHERE x.codigo_radicado = 'EXP-001'
ORDER BY f.codigo_foto;

-- @c02
-- Historial del precinto SELLO-98421.
-- Une transferencias, embalajes, evidencias, expedientes y funcionarios en
-- ambos roles. Orden cronológico y UUID para desempatar. Demuestra trazabilidad
-- por embalaje, del cual se deriva la evidencia.
SELECT x.codigo_radicado AS radicado,
       e.codigo_rotulo AS codigo_evidencia,
       b.id AS embalaje_id,
       b.numero_precinto,
       t.fecha_hora,
       entrega.nombre_completo AS funcionario_entrega,
       recibe.nombre_completo AS funcionario_recibe,
       t.motivo_traslado,
       t.condicion_embalaje,
       t.observaciones
FROM transferencias_custodia AS t
JOIN embalajes AS b ON b.id = t.embalaje_id
JOIN evidencias AS e ON e.id = b.evidencia_id
JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
JOIN funcionarios AS entrega ON entrega.id = t.funcionario_entrega_id
JOIN funcionarios AS recibe ON recibe.id = t.funcionario_recibe_id
WHERE b.numero_precinto = 'SELLO-98421'
ORDER BY t.fecha_hora, t.id;

-- @c03
-- Distribución por estado de todas las evidencias.
-- Lee evidencias sin filtros, agrupa y ordena por estado. Demuestra agregación
-- sobre todo el corpus.
SELECT estado, COUNT(*) AS cantidad_evidencias
FROM evidencias
GROUP BY estado
ORDER BY estado;

-- @v01
-- Fragmentos parecidos a la pregunta sobre el sello de la huella de la vitrina.
-- Lee preguntas, embeddings_texto y documentos, con peritajes y expedientes
-- para mostrar el origen. Exige referencia válida, MiniLM compatible y
-- sentence_aware. Orden por distancia coseno y UUID, hasta 5. Muestra el
-- alcance global por similitud textual.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_texto AS embedding,
       CASE
           WHEN p.embedding_texto IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_texto) = 384
                AND abs(vector_norm(p.embedding_texto) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '08efdcfa-13d0-4611-8606-f0eae6187df3'::uuid
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND et.estrategia_chunking = 'sentence_aware'
      AND et.modelo_vectorizador = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'modelo' = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'revision' = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
      AND et.metadata ->> 'checkpoint_sha256' = 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'
      AND et.metadata ->> 'dimension' = 384::text
      AND et.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(et.embedding) = 384
      AND abs(vector_norm(et.embedding) - 1) <= 0.000101
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, c.documento_id,
       d.titulo AS titulo_documento, x.codigo_radicado AS radicado,
       c.estrategia_chunking, c.chunk_index, c.chunk_texto, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
LEFT JOIN documentos_forenses AS d ON d.id = c.documento_id
LEFT JOIN peritajes AS p ON p.id = d.peritaje_id
LEFT JOIN expedientes_judiciales AS x ON x.id = COALESCE(d.expediente_id, p.expediente_id)
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @v02
-- Vecinos visuales de FOTO-002.
-- Lee embeddings_imagen, fotografías, evidencias y expedientes. Exige OpenCLIP
-- compatible y excluye la foto de referencia antes del ranking. Orden por
-- distancia coseno y UUID, hasta 5. Muestra similitud entre imágenes.
WITH referencia AS MATERIALIZED (
SELECT f.id AS fotografia_id, f.codigo_foto AS codigo_foto_referencia, ei.embedding,
       CASE
           WHEN ei.embedding IS NULL THEN 'sin_embedding'
           WHEN ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
                AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
                AND ei.metadata ->> 'dimension' = 512::text
                AND ei.metadata ->> 'normalizacion' = 'L2'
                AND vector_dims(ei.embedding) = 512
                AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
                AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
                AND ei.metadata ->> 'pesos' = 'openai'
                AND ei.metadata ->> 'quick_gelu' = TRUE::text THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM fotografias_evidencia AS f
LEFT JOIN embeddings_imagen AS ei ON ei.id = (
    SELECT candidato.id
    FROM embeddings_imagen AS candidato
    WHERE candidato.fotografia_id = f.id
    ORDER BY (candidato.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878') DESC, candidato.id ASC
    LIMIT 1
)
WHERE f.codigo_foto = 'FOTO-002'
), distancias AS MATERIALIZED (
    SELECT ei.id AS embedding_id, ei.fotografia_id, ei.modelo_vectorizador,
           ei.metadata -> 'etiquetas' AS etiquetas,
           ei.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_imagen AS ei
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND ei.fotografia_id <> r.fotografia_id
      AND ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
      AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
      AND ei.metadata ->> 'dimension' = 512::text
      AND ei.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(ei.embedding) = 512
      AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
      AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
      AND ei.metadata ->> 'pesos' = 'openai'
      AND ei.metadata ->> 'quick_gelu' = TRUE::text
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.codigo_foto_referencia, c.embedding_id, f.codigo_foto,
       x.codigo_radicado AS radicado, e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia, f.tipo_encuadre, f.descripcion_tecnica,
       c.etiquetas, f.url_almacenamiento, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
LEFT JOIN fotografias_evidencia AS f ON f.id = c.fotografia_id
LEFT JOIN evidencias AS e ON e.id = f.evidencia_id
LEFT JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @v03
-- Fotografías parecidas al texto de la pregunta sobre el sello.
-- Usa preguntas.embedding_clip y embeddings_imagen compatibles. Resuelve
-- fotografía, evidencia y expediente. Orden por distancia coseno y UUID,
-- hasta 5. Muestra la búsqueda cruzada sin filtro de expediente.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_clip AS embedding,
       CASE
           WHEN p.embedding_clip IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_clip) = 512
                AND abs(vector_norm(p.embedding_clip) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '08efdcfa-13d0-4611-8606-f0eae6187df3'::uuid
), distancias AS MATERIALIZED (
    SELECT ei.id AS embedding_id, ei.fotografia_id, ei.modelo_vectorizador,
           ei.metadata -> 'etiquetas' AS etiquetas,
           ei.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_imagen AS ei
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
      AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
      AND ei.metadata ->> 'dimension' = 512::text
      AND ei.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(ei.embedding) = 512
      AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
      AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
      AND ei.metadata ->> 'pesos' = 'openai'
      AND ei.metadata ->> 'quick_gelu' = TRUE::text
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, f.codigo_foto,
       x.codigo_radicado AS radicado, e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia, f.tipo_encuadre, f.descripcion_tecnica,
       c.etiquetas, f.url_almacenamiento, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
LEFT JOIN fotografias_evidencia AS f ON f.id = c.fotografia_id
LEFT JOIN evidencias AS e ON e.id = f.evidencia_id
LEFT JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @h01
-- Vecinos textuales dentro de EXP-001 con la misma pregunta de V01.
-- Une embeddings_texto con documentos, peritajes opcionales y expedientes.
-- Exige MiniLM compatible y sentence_aware. Resuelve el radicado por el origen
-- XOR antes del ranking. Orden por distancia coseno y UUID, hasta 5. Muestra
-- cómo el filtro controla el expediente de los resultados.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_texto AS embedding,
       CASE
           WHEN p.embedding_texto IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_texto) = 384
                AND abs(vector_norm(p.embedding_texto) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '08efdcfa-13d0-4611-8606-f0eae6187df3'::uuid
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, d.titulo AS titulo_documento,
           x.codigo_radicado AS radicado, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    JOIN documentos_forenses AS d ON d.id = et.documento_id
    LEFT JOIN peritajes AS p ON p.id = d.peritaje_id
    JOIN expedientes_judiciales AS x ON x.id = COALESCE(d.expediente_id, p.expediente_id)
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND x.codigo_radicado = 'EXP-001'
      AND et.estrategia_chunking = 'sentence_aware'
      AND et.modelo_vectorizador = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'modelo' = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'revision' = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
      AND et.metadata ->> 'checkpoint_sha256' = 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'
      AND et.metadata ->> 'dimension' = 384::text
      AND et.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(et.embedding) = 384
      AND abs(vector_norm(et.embedding) - 1) <= 0.000101
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, c.documento_id,
       c.titulo_documento, c.radicado,
       c.estrategia_chunking, c.chunk_index, c.chunk_texto, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @h02
-- Vecinos textuales por disciplina lofoscopia para la pregunta sobre PER-001-A.
-- Une preguntas, embeddings_texto, documentos con peritaje y sus expedientes.
-- Exige MiniLM compatible y sentence_aware. Aplica la disciplina antes del
-- ranking. Orden por distancia coseno y UUID, hasta 5. Demuestra el filtro
-- por disciplina pericial.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_texto AS embedding,
       CASE
           WHEN p.embedding_texto IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_texto) = 384
                AND abs(vector_norm(p.embedding_texto) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '56e8d16d-d227-40cd-84e7-1cb0803afe03'::uuid
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, d.titulo AS titulo_documento,
           x.codigo_radicado AS radicado, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,
           p.id AS peritaje_id, p.disciplina AS tipo_peritaje,
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    JOIN documentos_forenses AS d ON d.id = et.documento_id
    JOIN peritajes AS p ON p.id = d.peritaje_id
    JOIN expedientes_judiciales AS x ON x.id = p.expediente_id
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND p.disciplina = 'lofoscopia'
      AND et.estrategia_chunking = 'sentence_aware'
      AND et.modelo_vectorizador = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'modelo' = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'revision' = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
      AND et.metadata ->> 'checkpoint_sha256' = 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'
      AND et.metadata ->> 'dimension' = 384::text
      AND et.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(et.embedding) = 384
      AND abs(vector_norm(et.embedding) - 1) <= 0.000101
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, c.documento_id,
       c.titulo_documento, c.radicado,
       c.peritaje_id, c.tipo_peritaje,
       c.estrategia_chunking, c.chunk_index, c.chunk_texto, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @h03
-- Otras fotos parecidas a FOTO-002 etiquetadas macro.
-- Usa embeddings_imagen, fotografías, evidencias y expedientes. Exige OpenCLIP
-- compatible y aplica pertenencia JSONB exacta y exclusión de la referencia.
-- Orden por distancia coseno y UUID, hasta 5. Demuestra la restricción por
-- etiqueta en cualquier expediente.
WITH referencia AS MATERIALIZED (
SELECT f.id AS fotografia_id, f.codigo_foto AS codigo_foto_referencia, ei.embedding,
       CASE
           WHEN ei.embedding IS NULL THEN 'sin_embedding'
           WHEN ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
                AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
                AND ei.metadata ->> 'dimension' = 512::text
                AND ei.metadata ->> 'normalizacion' = 'L2'
                AND vector_dims(ei.embedding) = 512
                AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
                AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
                AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
                AND ei.metadata ->> 'pesos' = 'openai'
                AND ei.metadata ->> 'quick_gelu' = TRUE::text THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM fotografias_evidencia AS f
LEFT JOIN embeddings_imagen AS ei ON ei.id = (
    SELECT candidato.id
    FROM embeddings_imagen AS candidato
    WHERE candidato.fotografia_id = f.id
    ORDER BY (candidato.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878') DESC, candidato.id ASC
    LIMIT 1
)
WHERE f.codigo_foto = 'FOTO-002'
), distancias AS MATERIALIZED (
    SELECT ei.id AS embedding_id, ei.fotografia_id, ei.modelo_vectorizador,
           ei.metadata -> 'etiquetas' AS etiquetas,
           ei.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_imagen AS ei
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND ei.fotografia_id <> r.fotografia_id
      AND (ei.metadata -> 'etiquetas') @> jsonb_build_array('macro'::text)
      AND ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
      AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
      AND ei.metadata ->> 'dimension' = 512::text
      AND ei.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(ei.embedding) = 512
      AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
      AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
      AND ei.metadata ->> 'pesos' = 'openai'
      AND ei.metadata ->> 'quick_gelu' = TRUE::text
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.codigo_foto_referencia, c.embedding_id, f.codigo_foto,
       x.codigo_radicado AS radicado, e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia, f.tipo_encuadre, f.descripcion_tecnica,
       c.etiquetas, f.url_almacenamiento, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
LEFT JOIN fotografias_evidencia AS f ON f.id = c.fotografia_id
LEFT JOIN evidencias AS e ON e.id = f.evidencia_id
LEFT JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @h04
-- Fotografías de EXP-001 a partir del texto de la misma pregunta de V03.
-- Usa preguntas.embedding_clip y embeddings_imagen compatibles. Restringe por
-- el radicado vía fotografía → evidencia → expediente antes del ranking.
-- Orden por distancia coseno y UUID, hasta 5. Demuestra el filtro de expediente
-- dentro del espacio compartido de OpenCLIP.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_clip AS embedding,
       CASE
           WHEN p.embedding_clip IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_clip) = 512
                AND abs(vector_norm(p.embedding_clip) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '08efdcfa-13d0-4611-8606-f0eae6187df3'::uuid
), distancias AS MATERIALIZED (
    SELECT ei.id AS embedding_id, ei.fotografia_id, ei.modelo_vectorizador,
           ei.metadata -> 'etiquetas' AS etiquetas,
           ei.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_imagen AS ei
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND EXISTS (
          SELECT 1
          FROM fotografias_evidencia AS f
          JOIN evidencias AS e ON e.id = f.evidencia_id
          JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
          WHERE f.id = ei.fotografia_id AND x.codigo_radicado = 'EXP-001'
      )
      AND ei.modelo_vectorizador = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'modelo' = 'open_clip:ViT-B-32:openai:quickgelu'
      AND ei.metadata ->> 'revision' = 'a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'checkpoint_sha256' = 'e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31'
      AND ei.metadata ->> 'dimension' = 512::text
      AND ei.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(ei.embedding) = 512
      AND abs(vector_norm(ei.embedding) - 1) <= 0.000101
      AND ei.metadata ->> 'modelo_completo' = 'open_clip:ViT-B-32:openai:quickgelu@a6f597a30f7b82c51704746581f9a4e41421e878'
      AND ei.metadata ->> 'arquitectura' = 'ViT-B-32'
      AND ei.metadata ->> 'pesos' = 'openai'
      AND ei.metadata ->> 'quick_gelu' = TRUE::text
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT 5
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, f.codigo_foto,
       x.codigo_radicado AS radicado, e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia, f.tipo_encuadre, f.descripcion_tecnica,
       c.etiquetas, f.url_almacenamiento, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
LEFT JOIN fotografias_evidencia AS f ON f.id = c.fotografia_id
LEFT JOIN evidencias AS e ON e.id = f.evidencia_id
LEFT JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;

-- @comparar_v01_h01
-- Compara pertenencia a EXP-001 en V01 y H01 con la misma referencia MiniLM.
-- Usa los candidatos de V01 y resuelve el radicado por documento o peritaje.
-- H01 filtra ese conjunto antes de ordenar. Ambos top 5 se desempatan por
-- UUID a igual distancia. Muestra candidatos, retornados y pertenencia por
-- consulta. La pertenencia no mide relevancia semántica ni precisión forense.
WITH referencia AS MATERIALIZED (
SELECT p.id AS pregunta_id,
       p.embedding_texto AS embedding,
       CASE
           WHEN p.embedding_texto IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.embedding_texto) = 384
                AND abs(vector_norm(p.embedding_texto) - 1) <= 0.000101 THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = '08efdcfa-13d0-4611-8606-f0eae6187df3'::uuid
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND et.estrategia_chunking = 'sentence_aware'
      AND et.modelo_vectorizador = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'modelo' = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
      AND et.metadata ->> 'revision' = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
      AND et.metadata ->> 'checkpoint_sha256' = 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'
      AND et.metadata ->> 'dimension' = 384::text
      AND et.metadata ->> 'normalizacion' = 'L2'
      AND vector_dims(et.embedding) = 384
      AND abs(vector_norm(et.embedding) - 1) <= 0.000101
), con_radicado AS MATERIALIZED (
    SELECT c.embedding_id, c.distancia_coseno, x.codigo_radicado AS radicado
    FROM distancias AS c
    JOIN documentos_forenses AS d ON d.id = c.documento_id
    LEFT JOIN peritajes AS p ON p.id = d.peritaje_id
    LEFT JOIN expedientes_judiciales AS x ON x.id = COALESCE(d.expediente_id, p.expediente_id)
), v01 AS (
    SELECT * FROM con_radicado
    ORDER BY distancia_coseno, embedding_id
    LIMIT 5
), h01 AS (
    SELECT * FROM con_radicado
    WHERE radicado = 'EXP-001'
    ORDER BY distancia_coseno, embedding_id
    LIMIT 5
)
SELECT comparacion.*, COALESCE((SELECT estado_referencia FROM referencia), 'no_existe')
       AS estado_referencia
FROM (
    SELECT 'V01' AS consulta, (SELECT COUNT(*) FROM con_radicado) AS candidatos,
           COUNT(*) AS retornados, COUNT(*) FILTER (WHERE radicado = 'EXP-001') AS en_exp_001
    FROM v01
    UNION ALL
    SELECT 'H01', (SELECT COUNT(*) FROM con_radicado WHERE radicado = 'EXP-001'),
           COUNT(*), COUNT(*) FILTER (WHERE radicado = 'EXP-001')
    FROM h01
) AS comparacion
ORDER BY consulta DESC;

-- @respuesta_rag
-- Lee una consulta persistida con respuesta y fuentes, junto con pregunta,
-- expediente y evaluación cuando existe. Elige la más reciente por fecha y UUID
-- y ordena sus fuentes por posición. Une resultados con fragmentos y documentos
-- o con embeddings visuales y fotografías. Demuestra trazabilidad del RAG.
WITH ejemplo AS (
    SELECT c.*
    FROM consultas AS c
    WHERE NULLIF(btrim(c.respuesta_generada), '') IS NOT NULL
      AND EXISTS (SELECT 1 FROM resultados_recuperacion AS rr WHERE rr.consulta_id = c.id)
    ORDER BY c.fecha_hora DESC, c.id DESC
    LIMIT 1
)
SELECT c.id AS consulta_id, c.fecha_hora, p.texto_pregunta, x.codigo_radicado AS radicado,
       c.estrategia_chunking, c.modelo_llm, c.respuesta_generada,
       ev.fecha_evaluacion, ev.modelo_evaluador, ev.faithfulness, ev.answer_relevancy,
       ev.context_recall, rr.posicion, rr.score_similitud,
       CASE WHEN et.id IS NOT NULL THEN 'texto' ELSE 'imagen' END AS modalidad,
       COALESCE(et.id, ei.id) AS embedding_id, d.titulo, d.ruta_archivo,
       et.chunk_index, et.chunk_texto, f.codigo_foto, f.descripcion_tecnica, f.url_almacenamiento
FROM ejemplo AS c
JOIN preguntas AS p ON p.id = c.pregunta_id
LEFT JOIN expedientes_judiciales AS x ON x.id = c.expediente_id
LEFT JOIN evaluaciones AS ev ON ev.consulta_id = c.id
JOIN resultados_recuperacion AS rr ON rr.consulta_id = c.id
LEFT JOIN embeddings_texto AS et ON et.id = rr.embedding_texto_id
LEFT JOIN documentos_forenses AS d ON d.id = et.documento_id
LEFT JOIN embeddings_imagen AS ei ON ei.id = rr.embedding_imagen_id
LEFT JOIN fotografias_evidencia AS f ON f.id = ei.fotografia_id
ORDER BY rr.posicion;

-- @progreso_rag
-- Relaciona cada pregunta con las tres estrategias y enlaza consultas y
-- evaluaciones. Cuenta filas y pares por separado. Una evaluación completa
-- requiere respuesta y tres métricas válidas. Orden por estrategia. Demuestra
-- qué queda por generar o por evaluar aunque alguna estrategia aún esté vacía.
WITH estrategias(estrategia) AS (
    VALUES ('fixed_size'), ('sentence_aware'), ('semantic')
), por_par AS (
    SELECT s.estrategia, p.id AS pregunta_id, COUNT(c.id) AS consultas,
           COUNT(ev.id) AS evaluaciones,
           COUNT(c.id) FILTER (WHERE NULLIF(btrim(c.respuesta_generada), '') IS NOT NULL)
               AS respuestas,
           COUNT(ev.id) FILTER (
               WHERE NULLIF(btrim(c.respuesta_generada), '') IS NOT NULL
                 AND ev.faithfulness BETWEEN 0 AND 1
                 AND ev.answer_relevancy BETWEEN 0 AND 1
                 AND ev.context_recall BETWEEN 0 AND 1
           ) AS completas
    FROM estrategias AS s
    CROSS JOIN preguntas AS p
    LEFT JOIN consultas AS c
        ON c.pregunta_id = p.id AND c.estrategia_chunking = s.estrategia
    LEFT JOIN evaluaciones AS ev ON ev.consulta_id = c.id
    GROUP BY s.estrategia, p.id
)
SELECT s.estrategia, COUNT(p.pregunta_id) AS pares_objetivo,
       COALESCE(SUM(p.consultas), 0)::bigint AS consultas_persistidas,
       COALESCE(SUM(p.evaluaciones), 0)::bigint AS evaluaciones_registradas,
       COALESCE(SUM(p.completas), 0)::bigint AS evaluaciones_completas,
       COALESCE(SUM(p.evaluaciones - p.completas), 0)::bigint AS evaluaciones_incompletas,
       COUNT(*) FILTER (WHERE p.respuestas = 0) AS pares_pendientes_generacion,
       COUNT(*) FILTER (WHERE p.respuestas > 0 AND p.completas = 0) AS pares_pendientes_evaluacion,
       COUNT(*) FILTER (WHERE p.consultas > 1) AS pares_duplicados
FROM estrategias AS s
LEFT JOIN por_par AS p USING (estrategia)
GROUP BY s.estrategia
ORDER BY s.estrategia;

-- @metricas_ragas
-- Resume evaluaciones registradas por estrategia y métrica, incluidas las
-- de pares incompletos. Usa consultas y evaluaciones. Cuenta valores válidos,
-- nulos y fuera de rango por separado. AVG y STDDEV_SAMP usan solo valores
-- válidos. La desviación es NULL con n < 2. Orden por estrategia y métrica.
-- Demuestra el tamaño efectivo de cada muestra incluso con avances parciales.
WITH estrategias(estrategia) AS (
    VALUES ('fixed_size'), ('sentence_aware'), ('semantic')
), metricas(metrica) AS (
    VALUES ('faithfulness'), ('answer_relevancy'), ('context_recall')
), valores AS (
    SELECT c.estrategia_chunking AS estrategia, ev.id AS evaluacion_id, v.metrica, v.valor
    FROM evaluaciones AS ev
    JOIN consultas AS c ON c.id = ev.consulta_id
    CROSS JOIN LATERAL (
        VALUES ('faithfulness', ev.faithfulness), ('answer_relevancy', ev.answer_relevancy),
               ('context_recall', ev.context_recall)
    ) AS v(metrica, valor)
)
SELECT s.estrategia, m.metrica, COUNT(v.evaluacion_id) AS evaluaciones_registradas,
       COUNT(*) FILTER (WHERE v.valor BETWEEN 0 AND 1) AS n_validos,
       COUNT(v.evaluacion_id) FILTER (WHERE v.valor IS NULL) AS n_nulos,
       COUNT(*) FILTER (WHERE v.valor NOT BETWEEN 0 AND 1) AS n_invalidos,
       AVG(v.valor) FILTER (WHERE v.valor BETWEEN 0 AND 1) AS media,
       STDDEV_SAMP(v.valor) FILTER (WHERE v.valor BETWEEN 0 AND 1) AS desviacion_muestral
FROM estrategias AS s
CROSS JOIN metricas AS m
LEFT JOIN valores AS v ON v.estrategia = s.estrategia AND v.metrica = m.metrica
GROUP BY s.estrategia, m.metrica
ORDER BY s.estrategia, m.metrica;

-- @evaluaciones_incompletas
-- Encuentra consultas sin evaluación, con métricas ausentes o inválidas, o
-- sin respuesta utilizable. Une consultas y evaluaciones. Orden por estrategia,
-- pregunta y UUID de consulta. La columna estado distingue tipos de pendientes
-- que se deben revisar por separado.
SELECT c.estrategia_chunking, c.pregunta_id, c.id AS consulta_id, ev.id AS evaluacion_id,
       CASE WHEN NULLIF(btrim(c.respuesta_generada), '') IS NULL THEN 'sin_respuesta'
            WHEN ev.id IS NULL THEN 'sin_evaluacion'
            ELSE 'evaluacion_incompleta' END AS estado,
       ev.faithfulness, ev.answer_relevancy, ev.context_recall
FROM consultas AS c
LEFT JOIN evaluaciones AS ev ON ev.consulta_id = c.id
WHERE NULLIF(btrim(c.respuesta_generada), '') IS NULL OR ev.id IS NULL
   OR (ev.faithfulness BETWEEN 0 AND 1 AND ev.answer_relevancy BETWEEN 0 AND 1
       AND ev.context_recall BETWEEN 0 AND 1) IS NOT TRUE
ORDER BY c.estrategia_chunking, c.pregunta_id, c.id;

-- @pares_duplicados
-- Detecta múltiples consultas para el mismo par pregunta/estrategia.
-- Agrupa todas las consultas, filtra grupos de más de una fila y ordena por
-- estrategia y pregunta. Los UUID permiten localizar el conflicto que verifica
-- el orquestador al reanudar.
SELECT estrategia_chunking, pregunta_id, COUNT(*) AS consultas,
       ARRAY_AGG(id ORDER BY fecha_hora, id) AS consultas_ids
FROM consultas
GROUP BY estrategia_chunking, pregunta_id
HAVING COUNT(*) > 1
ORDER BY estrategia_chunking, pregunta_id;

-- @fin
ROLLBACK;
