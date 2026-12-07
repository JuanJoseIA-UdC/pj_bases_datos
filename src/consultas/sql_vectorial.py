"""SELECT parametrizados de las consultas vectoriales de demostración."""

# Los metadatos obligatorios corresponden al formato que escribe T05.
_COMPATIBILIDAD = """
{alias}.modelo_vectorizador = %(modelo)s
AND {alias}.metadata ->> 'modelo' = %(modelo_metadata)s
AND {alias}.metadata ->> 'revision' = %(revision)s
AND {alias}.metadata ->> 'checkpoint_sha256' = %(checkpoint_sha256)s
AND {alias}.metadata ->> 'dimension' = %(dimension)s::text
AND {alias}.metadata ->> 'normalizacion' = %(normalizacion)s
AND vector_dims({alias}.embedding) = %(dimension)s
AND abs(vector_norm({alias}.embedding) - 1) <= %(tolerancia_norma)s
""".strip()

_COMPATIBILIDAD_TEXTO = _COMPATIBILIDAD.format(alias="et").replace("\n", "\n      ")
_COMPATIBILIDAD_IMAGEN = _COMPATIBILIDAD.format(alias="ei") + """
AND ei.metadata ->> 'modelo_completo' = %(modelo)s
AND ei.metadata ->> 'arquitectura' = %(arquitectura)s
AND ei.metadata ->> 'pesos' = %(pesos)s
AND ei.metadata ->> 'quick_gelu' = %(quick_gelu)s::text"""
_COMPATIBILIDAD_FOTO_REFERENCIA = _COMPATIBILIDAD_IMAGEN.replace("\n", "\n                ")
_EXCLUSION_FOTO_REFERENCIA = "\n      AND ei.fotografia_id <> r.fotografia_id"

_REFERENCIA_PREGUNTA = """
SELECT p.id AS pregunta_id,
       p.{columna} AS embedding,
       CASE
           WHEN p.{columna} IS NULL THEN 'sin_embedding'
           WHEN vector_dims(p.{columna}) = %(dimension)s
                AND abs(vector_norm(p.{columna}) - 1) <= %(tolerancia_norma)s THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM preguntas AS p
WHERE p.id = %(pregunta_id)s::uuid
""".strip()

SQL_V01 = f"""
WITH referencia AS MATERIALIZED (
{_REFERENCIA_PREGUNTA.format(columna="embedding_texto")}
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND et.estrategia_chunking = %(estrategia_chunking)s
      AND {_COMPATIBILIDAD_TEXTO}
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT %(top_k)s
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
""".strip()

_REFERENCIA_FOTO = f"""
SELECT f.id AS fotografia_id, f.codigo_foto AS codigo_foto_referencia, ei.embedding,
       CASE
           WHEN ei.embedding IS NULL THEN 'sin_embedding'
           WHEN {_COMPATIBILIDAD_FOTO_REFERENCIA} THEN 'compatible'
           ELSE 'incompatible'
       END AS estado_referencia
FROM fotografias_evidencia AS f
LEFT JOIN embeddings_imagen AS ei ON ei.id = (
    SELECT candidato.id
    FROM embeddings_imagen AS candidato
    WHERE candidato.fotografia_id = f.id
    ORDER BY (candidato.modelo_vectorizador = %(modelo)s) DESC, candidato.id ASC
    LIMIT 1
)
WHERE f.codigo_foto = %(codigo_foto)s
""".strip()

_BUSQUEDA_IMAGEN = """
WITH referencia AS MATERIALIZED (
{referencia}
), distancias AS MATERIALIZED (
    SELECT ei.id AS embedding_id, ei.fotografia_id, ei.modelo_vectorizador,
           ei.metadata -> 'etiquetas' AS etiquetas,
           ei.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_imagen AS ei
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'{filtros}
      AND {compatibilidad}
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT %(top_k)s
)
SELECT r.estado_referencia, r.{origen}, c.embedding_id, f.codigo_foto,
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
""".strip()

# El UNIQUE (fotografia_id, modelo_vectorizador) garantiza una fila por foto
# al fijar una identidad de OpenCLIP. V02 excluye la foto antes de aplicar LIMIT.
SQL_V02 = _BUSQUEDA_IMAGEN.format(
    referencia=_REFERENCIA_FOTO,
    origen="codigo_foto_referencia",
    filtros=_EXCLUSION_FOTO_REFERENCIA,
    compatibilidad=_COMPATIBILIDAD_IMAGEN.replace("\n", "\n      "),
)
SQL_V03 = _BUSQUEDA_IMAGEN.format(
    referencia=_REFERENCIA_PREGUNTA.format(columna="embedding_clip"),
    origen="pregunta_id",
    filtros="",
    compatibilidad=_COMPATIBILIDAD_IMAGEN.replace("\n", "\n      "),
)
