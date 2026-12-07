"""SELECT parametrizados para las búsquedas híbridas de demostración."""

from src.consultas.sql_vectorial import (
    _BUSQUEDA_IMAGEN,
    _COMPATIBILIDAD_IMAGEN,
    _COMPATIBILIDAD_TEXTO,
    _EXCLUSION_FOTO_REFERENCIA,
    _REFERENCIA_FOTO,
    _REFERENCIA_PREGUNTA,
)


_BUSQUEDA_TEXTO = f"""
WITH referencia AS MATERIALIZED (
{_REFERENCIA_PREGUNTA.format(columna="embedding_texto")}
), distancias AS MATERIALIZED (
    SELECT et.id AS embedding_id, et.documento_id, d.titulo AS titulo_documento,
           x.codigo_radicado AS radicado, et.estrategia_chunking,
           et.chunk_index, et.chunk_texto, et.modelo_vectorizador,{{datos_peritaje}}
           et.embedding <=> r.embedding AS distancia_coseno
    FROM embeddings_texto AS et
    JOIN documentos_forenses AS d ON d.id = et.documento_id
    {{origen}}
    CROSS JOIN referencia AS r
    WHERE r.estado_referencia = 'compatible'
      AND {{filtro}}
      AND et.estrategia_chunking = %(estrategia_chunking)s
      AND {_COMPATIBILIDAD_TEXTO}
), cercanos AS (
    SELECT * FROM distancias
    ORDER BY distancia_coseno ASC, embedding_id ASC
    LIMIT %(top_k)s
)
SELECT r.estado_referencia, r.pregunta_id, c.embedding_id, c.documento_id,
       c.titulo_documento, c.radicado,{{campos_peritaje}}
       c.estrategia_chunking, c.chunk_index, c.chunk_texto, c.modelo_vectorizador,
       c.distancia_coseno, 1 - c.distancia_coseno AS score_similitud,
       row_number() OVER (ORDER BY c.distancia_coseno ASC, c.embedding_id ASC) AS posicion
FROM referencia AS r
LEFT JOIN cercanos AS c ON TRUE
ORDER BY c.distancia_coseno ASC, c.embedding_id ASC;
""".strip()

# El XOR del documento permite resolver un único expediente por fragmento.
SQL_H01 = _BUSQUEDA_TEXTO.format(
    origen="""LEFT JOIN peritajes AS p ON p.id = d.peritaje_id
    JOIN expedientes_judiciales AS x ON x.id = COALESCE(d.expediente_id, p.expediente_id)""",
    filtro="x.codigo_radicado = %(radicado)s",
    datos_peritaje="",
    campos_peritaje="",
)
SQL_H02 = _BUSQUEDA_TEXTO.format(
    origen="""JOIN peritajes AS p ON p.id = d.peritaje_id
    JOIN expedientes_judiciales AS x ON x.id = p.expediente_id""",
    filtro="p.disciplina = %(tipo_peritaje)s",
    datos_peritaje="\n           p.id AS peritaje_id, p.disciplina AS tipo_peritaje,",
    campos_peritaje="\n       c.peritaje_id, c.tipo_peritaje,",
)

SQL_H03 = _BUSQUEDA_IMAGEN.format(
    referencia=_REFERENCIA_FOTO,
    origen="codigo_foto_referencia",
    filtros=_EXCLUSION_FOTO_REFERENCIA + """
      AND (ei.metadata -> 'etiquetas') @> jsonb_build_array(%(etiqueta)s::text)""",
    compatibilidad=_COMPATIBILIDAD_IMAGEN.replace("\n", "\n      "),
)
SQL_H04 = _BUSQUEDA_IMAGEN.format(
    referencia=_REFERENCIA_PREGUNTA.format(columna="embedding_clip"),
    origen="pregunta_id",
    filtros="""
      AND EXISTS (
          SELECT 1
          FROM fotografias_evidencia AS f
          JOIN evidencias AS e ON e.id = f.evidencia_id
          JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
          WHERE f.id = ei.fotografia_id AND x.codigo_radicado = %(radicado)s
      )""",
    compatibilidad=_COMPATIBILIDAD_IMAGEN.replace("\n", "\n      "),
)
