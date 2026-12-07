"""Audita H01–H04 en Colab con SQL independiente y una conexión de solo lectura."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from math import isclose
from uuid import uuid4

from src import modelos
from src.consultas.pruebas_consultas import (
    CONSULTAS_HIBRIDAS,
    PROJECT_ROOT,
    ErrorReferenciaVectorial,
    exportar_resultado,
)


_CONTRATO_SQL = """
{alias}.modelo_vectorizador = %(identidad)s
AND vector_dims({alias}.embedding) = %(dimension)s
AND abs(1 - vector_norm({alias}.embedding)) <= %(tolerancia_norma)s
AND NOT EXISTS (
    SELECT 1 FROM jsonb_each_text(%(metadata_esperada)s::jsonb) AS esperado
    WHERE {alias}.metadata ->> esperado.key IS DISTINCT FROM esperado.value
)
"""

_PREGUNTA_SQL = """
SELECT {columna} AS embedding
FROM preguntas
WHERE id = %(pregunta_id)s::uuid
  AND vector_dims({columna}) = %(dimension)s
  AND abs(1 - vector_norm({columna})) <= %(tolerancia_norma)s
"""
_FOTO_SQL = f"""
SELECT ref.embedding, f.id AS fotografia_id
FROM fotografias_evidencia AS f
JOIN embeddings_imagen AS ref ON ref.fotografia_id = f.id
WHERE f.codigo_foto = %(codigo_foto)s AND {_CONTRATO_SQL.format(alias="ref")}
"""

_FUENTE_Y_FILTROS = {
    "H01": ("""
        FROM embeddings_texto AS v
        JOIN (
            SELECT d.id FROM expedientes_judiciales AS x
            JOIN documentos_forenses AS d ON d.expediente_id = x.id
            WHERE x.codigo_radicado = %(radicado)s
            UNION ALL
            SELECT d.id FROM expedientes_judiciales AS x
            JOIN peritajes AS p ON p.expediente_id = x.id
            JOIN documentos_forenses AS d ON d.peritaje_id = p.id
            WHERE x.codigo_radicado = %(radicado)s
        ) AS documentos ON documentos.id = v.documento_id
        """, "v.estrategia_chunking = %(estrategia_chunking)s"),
    "H02": ("""
        FROM peritajes AS p
        JOIN expedientes_judiciales AS x ON x.id = p.expediente_id
        JOIN documentos_forenses AS d ON d.peritaje_id = p.id
        JOIN embeddings_texto AS v ON v.documento_id = d.id
        """, "p.disciplina = %(tipo_peritaje)s AND v.estrategia_chunking = %(estrategia_chunking)s"),
    "H03": ("FROM embeddings_imagen AS v", """
        v.fotografia_id <> r.fotografia_id
        AND EXISTS (
            SELECT 1 FROM jsonb_array_elements(
                CASE WHEN jsonb_typeof(v.metadata -> 'etiquetas') = 'array'
                     THEN v.metadata -> 'etiquetas' ELSE '[]'::jsonb END
            ) AS etiqueta(valor)
            WHERE etiqueta.valor = to_jsonb(%(etiqueta)s::text)
        )
        """),
    "H04": ("""
        FROM expedientes_judiciales AS x
        JOIN evidencias AS e ON e.expediente_id = x.id
        JOIN fotografias_evidencia AS f ON f.evidencia_id = e.id
        JOIN embeddings_imagen AS v ON v.fotografia_id = f.id
        """, "x.codigo_radicado = %(radicado)s"),
}

_RANKING_SQL = """
WITH referencia AS MATERIALIZED ({referencia}),
     candidatos AS MATERIALIZED (
         SELECT v.id AS embedding_id, v.embedding <=> r.embedding AS distancia_coseno
         {fuente}
         CROSS JOIN referencia AS r
         WHERE ({filtros}) AND {contrato}
     ), ranking AS (
         SELECT embedding_id, distancia_coseno, 1 - distancia_coseno AS score_similitud,
                row_number() OVER (ORDER BY distancia_coseno, embedding_id) AS posicion
         FROM candidatos
     )
SELECT EXISTS (SELECT 1 FROM referencia) AS referencia_valida, ranking.*
FROM (SELECT 1) AS ancla
LEFT JOIN ranking ON TRUE
ORDER BY ranking.posicion;
"""


def _ranking_independiente(conn, identificador, parametros):
    from psycopg.rows import dict_row

    texto = identificador in ("H01", "H02")
    dimension = modelos.DIM_EMBEDDING_TEXTO if texto else modelos.DIM_EMBEDDING_CLIP
    identidad = modelos.MODELO_EMBEDDING_TEXTO if texto else modelos.IDENTIDAD_CLIP
    metadata = {
        "modelo": modelos.MODELO_EMBEDDING_TEXTO if texto else modelos.MODELO_CLIP_NOMBRE,
        "dimension": dimension,
        "normalizacion": "L2",
        "revision": modelos.REVISION_TEXTO if texto else modelos.REVISION_CLIP,
        "checkpoint_sha256": modelos.SHA256_TEXTO if texto else modelos.SHA256_CLIP,
    }
    if not texto:
        metadata.update(
            modelo_completo=identidad, arquitectura=modelos.MODELO_CLIP_ARCH,
            pesos=modelos.MODELO_CLIP_PRETRAINED, quick_gelu=modelos.CLIP_QUICK_GELU,
        )
    referencia = _FOTO_SQL if identificador == "H03" else _PREGUNTA_SQL.format(
        columna="embedding_texto" if texto else "embedding_clip",
    )
    fuente, filtros = _FUENTE_Y_FILTROS[identificador]
    sql = _RANKING_SQL.format(
        referencia=referencia, fuente=fuente, filtros=filtros, contrato=_CONTRATO_SQL.format(alias="v"),
    )
    enlaces = {
        **parametros, "identidad": identidad, "dimension": dimension, "metadata_esperada": json.dumps(metadata),
        "tolerancia_norma": modelos.NORMA_RTOL + modelos.NORMA_ATOL,
    }
    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, enlaces)
        filas = cur.fetchall()
    return filas[0]["referencia_valida"], [fila for fila in filas if fila["embedding_id"] is not None]


def _cumple_filtro(identificador, fila, parametros):
    if identificador in ("H01", "H04"):
        return fila["radicado"] == parametros["radicado"]
    if identificador == "H02":
        return fila["peritaje_id"] is not None and fila["tipo_peritaje"] == parametros["tipo_peritaje"]
    return (
        fila["codigo_foto"] != parametros["codigo_foto"]
        and isinstance(fila["etiquetas"], list)
        and parametros["etiqueta"] in fila["etiquetas"]
    )


def _comparar(identificador, parametros, filas, ranking):
    esperadas = ranking[:parametros["top_k"]]
    ids = [fila["embedding_id"] for fila in filas]
    comparaciones = []
    for obtenida, esperada in zip(filas, esperadas):
        comprobaciones = {
            "uuid": obtenida["embedding_id"] == esperada["embedding_id"],
            "posicion": obtenida["posicion"] == esperada["posicion"],
            "distancia_coseno": isclose(obtenida["distancia_coseno"], esperada["distancia_coseno"],
                                       rel_tol=0, abs_tol=1e-9),
            "score_similitud": isclose(obtenida["score_similitud"], esperada["score_similitud"],
                                       rel_tol=0, abs_tol=1e-9),
        }
        comparaciones.append({
            "embedding_id": str(obtenida["embedding_id"]), "embedding_id_esperado": str(esperada["embedding_id"]),
            "posicion": obtenida["posicion"], "coincide": comprobaciones,
        })
    conteo_correcto = len(filas) == len(esperadas)
    sin_duplicados = len(ids) == len(set(ids))
    filtro_correcto = all(_cumple_filtro(identificador, fila, parametros) for fila in filas)
    if "estrategia_chunking" in parametros:
        filtro_correcto &= all(fila["estrategia_chunking"] == parametros["estrategia_chunking"] for fila in filas)
    return {
        "candidatos_elegibles": len(ranking), "resultados_esperados": len(esperadas), "resultados_recuperados": len(filas),
        "conteo_correcto": conteo_correcto, "sin_duplicados": sin_duplicados, "cumple_filtro": filtro_correcto,
        "comparaciones": comparaciones,
        "correcto": conteo_correcto and sin_duplicados and filtro_correcto
        and all(all(c["coincide"].values()) for c in comparaciones),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    import psycopg

    from src.rag.db import get_database_url

    fecha = datetime.now(timezone.utc)
    destino = PROJECT_ROOT / "outputs" / "consultas_hibridas" / f"validacion-{fecha:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    comprobaciones = {}
    with psycopg.connect(get_database_url(), autocommit=True) as conn:
        conn.read_only = True
        destino.mkdir(parents=True)
        for identificador, (consultar, parametros) in CONSULTAS_HIBRIDAS.items():
            referencia_valida, ranking = _ranking_independiente(conn, identificador, parametros)
            try:
                resultado = consultar(conn, **parametros)
            except ErrorReferenciaVectorial as error:
                comprobaciones[identificador] = {
                    "parametros": parametros, "referencia_valida": referencia_valida, "candidatos_elegibles": len(ranking),
                    "resultados_recuperados": 0, "error": str(error), "correcto": False,
                }
                continue
            exportar_resultado(resultado, destino)
            comparacion = _comparar(identificador, parametros, resultado.resultados, ranking)
            comparacion["correcto"] &= referencia_valida
            comprobaciones[identificador] = {"parametros": parametros, "referencia_valida": referencia_valida, **comparacion}

    correcto = all(informe["correcto"] for informe in comprobaciones.values())
    resumen = {"fecha_utc": fecha.isoformat(), "correcto": correcto, "consultas": comprobaciones}
    ruta = destino / "resumen.json"
    contenido = json.dumps(resumen, indent=2, ensure_ascii=False)
    ruta.write_text(contenido + "\n", encoding="utf-8")
    print(contenido)
    print(f"Resumen guardado en {ruta}")
    return 0 if correcto else 1


if __name__ == "__main__":
    raise SystemExit(main())
